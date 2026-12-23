import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from ozellik_cikarici import BESIN_8_SUTUN, GIRDILER, KATEGORI_SUTUNU, METIN_SUTUNU, SAYISAL_17_OZELLIK, ozellikleri_hesapla

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

proje_dizini = Path(__file__).resolve().parent
havuz_yolu = proje_dizini / "tam_urun_oneri_havuzu.csv"
risk_model_yolu = proje_dizini / "risk_modeli.joblib"
aciklayici_model_yolu = proje_dizini / "aciklayici_model.joblib"
kategori_model_yolu = proje_dizini / "kategori_modeli.joblib"

df_havuz = pd.read_csv(havuz_yolu, dtype={"barkod": str})
df_havuz = ozellikleri_hesapla(df_havuz)

# 1. Kategori Tahmincisi
bilinen_kategori_df = df_havuz[
    df_havuz["kategori"].notna() & (~df_havuz["kategori"].isin(["", "Kategorisiz", "nan"]))
].copy()

kategori_modeli = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=1000, ngram_range=(1, 2), sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
kategori_modeli.fit(
    bilinen_kategori_df["urun_adi"].fillna("") + " " + bilinen_kategori_df["icindekiler"].fillna(""),
    bilinen_kategori_df["kategori"]
)

kategorisiz_maske = df_havuz["kategori"].isin(["", "Kategorisiz", "nan"])
if kategorisiz_maske.any():
    df_havuz.loc[kategorisiz_maske, "kategori"] = kategori_modeli.predict(
        df_havuz.loc[kategorisiz_maske, "urun_adi"].fillna("") + " " +
        df_havuz.loc[kategorisiz_maske, "icindekiler"].fillna("")
    )

joblib.dump(kategori_modeli, kategori_model_yolu)

# 2. Etiketli Veriyi Böl (%80 Eğitim / %20 Test — sızıntı olmaması için bölme ÖNCE yapılır)
df_etiketli = df_havuz[df_havuz["riskli"].notna()].copy()
train_df, test_df = train_test_split(
    df_etiketli, test_size=0.20, stratify=df_etiketli["riskli"].astype(int), random_state=42
)

# 3. Tek-Görsel Dayanıklılık Artırımı (Sadece eğitim setinde besinleri maskelenmiş kopya ekle)
train_tek_gorsel = train_df.copy()
for sutun in BESIN_8_SUTUN:
    train_tek_gorsel[sutun] = np.nan
train_tek_gorsel = ozellikleri_hesapla(train_tek_gorsel)

train_birlesik = pd.concat([train_df, train_tek_gorsel], ignore_index=True)
X_train = train_birlesik[GIRDILER].copy()
y_train = train_birlesik["riskli"].astype(int)

X_test_cift = test_df[GIRDILER].copy()
y_test = test_df["riskli"].astype(int)

test_tek_df = test_df.copy()
for sutun in BESIN_8_SUTUN:
    test_tek_df[sutun] = np.nan
X_test_tek = ozellikleri_hesapla(test_tek_df)[GIRDILER].copy()

on_isleyici = ColumnTransformer(
    transformers=[
        ("sayisal", Pipeline([
            ("doldur", SimpleImputer(strategy="median")),
            ("olcekle", StandardScaler())
        ]), SAYISAL_17_OZELLIK),
        ("metin", TfidfVectorizer(
            max_features=900,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        ), METIN_SUTUNU),
        ("kategori", OneHotEncoder(handle_unknown="ignore"), [KATEGORI_SUTUNU])
    ]
)

ana_svm_modeli = Pipeline([
    ("on_isleme", clone(on_isleyici)),
    ("model", CalibratedClassifierCV(
        SVC(kernel="rbf", C=1.2, class_weight="balanced", random_state=42),
        cv=5,
        method="sigmoid"
    ))
])

aciklayici_lr_modeli = Pipeline([
    ("on_isleme", clone(on_isleyici)),
    ("model", LogisticRegression(max_iter=1000, C=0.8, class_weight="balanced", random_state=42))
])

ana_svm_modeli.fit(X_train, y_train)
aciklayici_lr_modeli.fit(X_train, y_train)

prob_cift = ana_svm_modeli.predict_proba(X_test_cift)[:, 1]
prob_tek = ana_svm_modeli.predict_proba(X_test_tek)[:, 1]

print(f"Cift Girdi (Icindekiler+Besin) | Test ROC-AUC: {roc_auc_score(y_test, prob_cift):.4f} | Dogruluk: {accuracy_score(y_test, prob_cift >= 0.5):.4f}")
print(f"Tek Girdi  (Sadece Icindekiler)| Test ROC-AUC: {roc_auc_score(y_test, prob_tek):.4f} | Dogruluk: {accuracy_score(y_test, prob_tek >= 0.5):.4f}")

joblib.dump(ana_svm_modeli, risk_model_yolu)
joblib.dump(aciklayici_lr_modeli, aciklayici_model_yolu)

df_havuz["tahmini_risk_yuzde"] = np.round(
    ana_svm_modeli.predict_proba(df_havuz[GIRDILER])[:, 1] * 100, 1
)
df_havuz.to_csv(havuz_yolu, index=False, encoding="utf-8-sig")
print("Yeni modeller kaydedildi ve havuz guncellendi.")
