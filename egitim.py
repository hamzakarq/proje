import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from ozellik_cikarici import GIRDILER, KATEGORI_SUTUNU, METIN_SUTUNU, SAYISAL_17_OZELLIK, ozellikleri_hesapla

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 1. Dosya Yolları (Tüm dosyalar aynı klasörde)
proje_dizini = Path(__file__).resolve().parent
havuz_yolu = proje_dizini / "tam_urun_oneri_havuzu.csv"
risk_model_yolu = proje_dizini / "risk_modeli.joblib"
aciklayici_model_yolu = proje_dizini / "aciklayici_model.joblib"
kategori_model_yolu = proje_dizini / "kategori_modeli.joblib"

if not havuz_yolu.exists():
    raise FileNotFoundError(f"Veri dosyası bulunamadı: {havuz_yolu}")

print("Veri seti yükleniyor ve öznitelikler doğrulanıyor...")
df_havuz = pd.read_csv(havuz_yolu, dtype={"barkod": str})
df_havuz = ozellikleri_hesapla(df_havuz)

# 2. Kategorisi bilinen ürünlerle Otomatik Kategori Tahmincisi eğit
bilinen_kategori_df = df_havuz[
    df_havuz["kategori"].notna() &
    (~df_havuz["kategori"].isin(["", "Kategorisiz", "nan"]))
].copy()

kategori_modeli = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=800, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
kategori_metinleri = (
    bilinen_kategori_df["urun_adi"].fillna("") + " " +
    bilinen_kategori_df["icindekiler"].fillna("")
)
kategori_modeli.fit(kategori_metinleri, bilinen_kategori_df["kategori"])

# Havuzdaki 'Kategorisiz' satırların kategorisini otomatik tamamla
kategorisiz_maske = df_havuz["kategori"].isin(["", "Kategorisiz", "nan"])
if kategorisiz_maske.any():
    df_havuz.loc[kategorisiz_maske, "kategori"] = kategori_modeli.predict(
        df_havuz.loc[kategorisiz_maske, "urun_adi"].fillna("") + " " +
        df_havuz.loc[kategorisiz_maske, "icindekiler"].fillna("")
    )

joblib.dump(kategori_modeli, kategori_model_yolu)
print(f"[1/3] Kategori tahmin modeli kaydedildi -> {kategori_model_yolu.name}")

# 3. Etiketli (1.033 ürün) veriyi ayır ve %80 Eğitim / %20 Test olarak böl
df_etiketli = df_havuz[df_havuz["riskli"].notna()].copy()
X = df_etiketli[GIRDILER].copy()
y = df_etiketli["riskli"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
print(f"\nEğitim Kümesi: {len(X_train)} ürün | Test Kümesi: {len(X_test)} ürün")

# Ortak Ön İşleme Hattı
on_isleyici = ColumnTransformer(
    transformers=[
        ("sayisal", Pipeline([
            ("doldur", SimpleImputer(strategy="median")),
            ("olcekle", StandardScaler())
        ]), SAYISAL_17_OZELLIK),
        ("metin", TfidfVectorizer(
            max_features=600,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        ), METIN_SUTUNU),
        ("kategori", OneHotEncoder(handle_unknown="ignore"), [KATEGORI_SUTUNU])
    ]
)

# 4. Ana Karar Modeli (SVM) ve Açıklayıcı Model (Lojistik Regresyon) Eğitimi
modeller = {
    "SVM (Ana Karar Modeli)": SVC(kernel="rbf", C=1.5, probability=True, class_weight="balanced", random_state=42),
    "Lojistik Regresyon (Açıklayıcı)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
egitilmis_modeller = {}

print("\n--- MODEL PERFORMANS ÖZETİ ---")
for ad, siniflandirici in modeller.items():
    boru_hatti = Pipeline([
        ("on_isleme", clone(on_isleyici)),
        ("model", siniflandirici)
    ])
    cv_auc = cross_val_score(boru_hatti, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    boru_hatti.fit(X_train, y_train)

    y_pred = boru_hatti.predict(X_test)
    y_prob = boru_hatti.predict_proba(X_test)[:, 1]

    print(
        f"{ad:33s} | CV ROC-AUC: {cv_auc:.4f} | "
        f"Test ROC-AUC: {roc_auc_score(y_test, y_prob):.4f} | "
        f"Test F1: {f1_score(y_test, y_pred):.4f} | "
        f"Doğruluk: {accuracy_score(y_test, y_pred):.4f}"
    )
    egitilmis_modeller[ad] = boru_hatti

ana_svm_modeli = egitilmis_modeller["SVM (Ana Karar Modeli)"]
aciklayici_lr_modeli = egitilmis_modeller["Lojistik Regresyon (Açıklayıcı)"]

print("\n--- ANA MODEL (SVM) SINIFLANDIRMA RAPORU ---")
print(classification_report(
    y_test,
    ana_svm_modeli.predict(X_test),
    target_names=["Sağlıklı/Kontrollü (0)", "Riskli (1)"]
))

joblib.dump(ana_svm_modeli, risk_model_yolu)
joblib.dump(aciklayici_lr_modeli, aciklayici_model_yolu)
print(f"[2/3] Ana risk modeli kaydedildi -> {risk_model_yolu.name}")
print(f"[3/3] Açıklayıcı model kaydedildi -> {aciklayici_model_yolu.name}")

# 5. Tüm 1.332 ürünlük öneri havuzunu güncel modelle puanlayıp kaydet
df_havuz["tahmini_risk_yuzde"] = np.round(
    ana_svm_modeli.predict_proba(df_havuz[GIRDILER])[:, 1] * 100, 1
)
df_havuz.to_csv(havuz_yolu, index=False, encoding="utf-8-sig")
print(f"\nTamamlandı! '{havuz_yolu.name}' ({len(df_havuz)} ürün) güncel tahminlerle kaydedildi.")
