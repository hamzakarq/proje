import re
import numpy as np
import pandas as pd

# Sabit sütun tanımları (Eğitim ve canlı tahmin arasında %100 uyum sağlar)
BESIN_8_SUTUN = [
    "seker_100g", "doymus_yag_100g", "toplam_yag_100g", "karbonhidrat_100g",
    "tuz_100g", "sodyum_100g", "protein_100g", "lif_100g"
]

SAYISAL_17_OZELLIK = [
    "seker_100g", "doymus_yag_100g", "toplam_yag_100g", "karbonhidrat_100g",
    "tuz_100g", "sodyum_100g", "protein_100g", "lif_100g",
    "seker_karbonhidrat_orani", "doymus_toplam_yag_orani",
    "yararli_zararli_farki", "eksik_besin_sayisi",
    "bilesen_sayisi", "e_kodu_sayisi", "parantez_sayisi",
    "yuzde_beyan_sayisi", "metin_uzunlugu"
]

METIN_SUTUNU = "icindekiler"
KATEGORI_SUTUNU = "kategori"
GIRDILER = SAYISAL_17_OZELLIK + [METIN_SUTUNU, KATEGORI_SUTUNU]
BESIN_KARSILASTIRMA = ["seker_100g", "doymus_yag_100g", "tuz_100g", "protein_100g", "lif_100g"]


def ozellikleri_hesapla(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hem toplu CSV tablosu hem de OCR'dan gelen tekil ürün satırı için
    17 sayısal özniteliği standart kurallarla hesaplar.
    """
    sonuc = df.copy()

    if "icindekiler" not in sonuc.columns:
        sonuc["icindekiler"] = ""
    sonuc["icindekiler"] = sonuc["icindekiler"].fillna("").astype(str).str.strip()

    if "kategori" not in sonuc.columns:
        sonuc["kategori"] = "Kategorisiz"
    sonuc["kategori"] = sonuc["kategori"].fillna("Kategorisiz").astype(str).str.strip()

    # 8 temel besin değerini sayısal tipe çevir ve fiziksel sınır (0-100g) dışındakileri NaN yap
    for sutun in BESIN_8_SUTUN:
        if sutun not in sonuc.columns:
            sonuc[sutun] = np.nan
        sonuc[sutun] = pd.to_numeric(sonuc[sutun], errors="coerce")
        sonuc.loc[(sonuc[sutun] < 0) | (sonuc[sutun] > 100), sutun] = np.nan

    # Tuz girilmiş ama sodyum boşsa (veya tam tersi) otomatik dönüşüm yap (Tuz ≈ Sodyum x 2.5)
    tuz_bos = sonuc["tuz_100g"].isna() & sonuc["sodyum_100g"].notna()
    sonuc.loc[tuz_bos, "tuz_100g"] = (sonuc.loc[tuz_bos, "sodyum_100g"] * 2.5).clip(0, 100).round(3)

    sodyum_bos = sonuc["sodyum_100g"].isna() & sonuc["tuz_100g"].notna()
    sonuc.loc[sodyum_bos, "sodyum_100g"] = (sonuc.loc[sodyum_bos, "tuz_100g"] / 2.5).clip(0, 100).round(3)

    # 4 Besin Etkileşim Oranı
    sonuc["seker_karbonhidrat_orani"] = (
        sonuc["seker_100g"] / (sonuc["karbonhidrat_100g"] + 0.1)
    ).clip(0, 1).round(3)

    sonuc["doymus_toplam_yag_orani"] = (
        sonuc["doymus_yag_100g"] / (sonuc["toplam_yag_100g"] + 0.1)
    ).clip(0, 1).round(3)

    sonuc["yararli_zararli_farki"] = (
        (sonuc["protein_100g"].fillna(0) + sonuc["lif_100g"].fillna(0)) -
        (sonuc["seker_100g"].fillna(0) + sonuc["doymus_yag_100g"].fillna(0))
    ).round(2)

    sonuc["eksik_besin_sayisi"] = sonuc[BESIN_8_SUTUN].isna().sum(axis=1)

    # 5 Yapısal Etiket Özelliği
    sonuc["bilesen_sayisi"] = sonuc["icindekiler"].apply(
        lambda m: len([p for p in re.split(r"[,;]", m) if p.strip()])
    )
    sonuc["e_kodu_sayisi"] = sonuc["icindekiler"].apply(
        lambda m: len(re.findall(r"\be\s*\d{3,4}[a-z]?\b", m.lower()))
    )
    sonuc["parantez_sayisi"] = sonuc["icindekiler"].apply(lambda m: m.count("("))
    sonuc["yuzde_beyan_sayisi"] = sonuc["icindekiler"].apply(
        lambda m: len(re.findall(r"%\s*\d+|\d+\s*%", m))
    )
    sonuc["metin_uzunlugu"] = sonuc["icindekiler"].str.len()

    return sonuc


def tek_urun_hazirla(
    urun_adi: str,
    icindekiler: str,
    seker_100g=np.nan,
    doymus_yag_100g=np.nan,
    toplam_yag_100g=np.nan,
    karbonhidrat_100g=np.nan,
    tuz_100g=np.nan,
    sodyum_100g=np.nan,
    protein_100g=np.nan,
    lif_100g=np.nan,
    kategori: str = "Kategorisiz",
    barkod: str = ""
) -> pd.DataFrame:
    """OCR veya manuel formdan gelen tek bir ürünü model girdisine dönüştürür."""
    ham_df = pd.DataFrame([{
        "barkod": str(barkod).strip(),
        "urun_adi": str(urun_adi).strip() or "Taranan Ürün",
        "kategori": kategori,
        "icindekiler": icindekiler,
        "seker_100g": seker_100g,
        "doymus_yag_100g": doymus_yag_100g,
        "toplam_yag_100g": toplam_yag_100g,
        "karbonhidrat_100g": karbonhidrat_100g,
        "tuz_100g": tuz_100g,
        "sodyum_100g": sodyum_100g,
        "protein_100g": protein_100g,
        "lif_100g": lif_100g
    }])
    return ozellikleri_hesapla(ham_df)


def risk_nedenlerini_acikla(urun_df: pd.DataFrame, aciklayici_pipeline) -> dict:
    """
    Kullanıcıyı bilinçlendirmek için:
    1) Besin tablosu eşik uyarılarını,
    2) Yapısal katkı/işlenmişlik göstergelerini,
    3) Lojistik Regresyon katsayılarına göre riski artıran Türkçe içerik kelimelerini çıkarır.
    """
    satir = urun_df.iloc[0]
    besin_uyarilari = []
    yapısal_bilgiler = []

    # 1. Besin Değeri Eşik Kontrolleri (100g referans)
    seker = satir.get("seker_100g", np.nan)
    doymus_yag = satir.get("doymus_yag_100g", np.nan)
    tuz = satir.get("tuz_100g", np.nan)
    lif = satir.get("lif_100g", np.nan)
    protein = satir.get("protein_100g", np.nan)

    if pd.notna(seker):
        if seker >= 15.0:
            besin_uyarilari.append(f"Yüksek şeker içeriği: 100g'da {seker:.1f}g (15g üzeri yüksek risk kabul edilir).")
        elif seker >= 5.0:
            besin_uyarilari.append(f"Orta düzey şeker içeriği: 100g'da {seker:.1f}g.")

    if pd.notna(doymus_yag):
        if doymus_yag >= 5.0:
            besin_uyarilari.append(f"Yüksek doymuş yağ: 100g'da {doymus_yag:.1f}g (5g üzeri kalp-damar sağlığı açısından sınırlanmalıdır).")
        elif doymus_yag >= 1.5:
            besin_uyarilari.append(f"Orta düzey doymuş yağ: 100g'da {doymus_yag:.1f}g.")

    if pd.notna(tuz):
        if tuz >= 1.5:
            besin_uyarilari.append(f"Yüksek tuz oranı: 100g'da {tuz:.2f}g (1.5g üzeri yüksek tuz sınıfındadır).")

    if pd.notna(lif) and lif >= 3.0:
        yapısal_bilgiler.append(f"Olumlu özellik: 100g'da {lif:.1f}g lif içeriyor.")
    if pd.notna(protein) and protein >= 8.0:
        yapısal_bilgiler.append(f"Olumlu özellik: 100g'da {protein:.1f}g protein içeriyor.")

    # 2. İşlenmişlik ve Katkı Özeti
    bilesen_sayisi = int(satir.get("bilesen_sayisi", 0))
    e_kodu_sayisi = int(satir.get("e_kodu_sayisi", 0))

    if e_kodu_sayisi > 0:
        yapısal_bilgiler.append(f"Etikette açıkça {e_kodu_sayisi} adet E-kodlu katkı maddesi tespit edildi.")
    if bilesen_sayisi >= 12:
        yapısal_bilgiler.append(f"İçindekiler listesi {bilesen_sayisi} farklı bileşenden oluşuyor (yüksek endüstriyel işlenmişlik göstergesi).")

    # 3. Lojistik Regresyon Ağırlıklarından Riski Artıran Kelimeleri Bulma
    riskli_kelimeler = []
    try:
        on_isleyici = aciklayici_pipeline.named_steps["on_isleme"]
        model = aciklayici_pipeline.named_steps["model"]

        X_donusmus = on_isleyici.transform(urun_df[GIRDILER])
        ozellik_adlari = on_isleyici.get_feature_names_out()
        katsayilar = model.coef_[0]

        vektor = X_donusmus.toarray()[0] if hasattr(X_donusmus, "toarray") else np.asarray(X_donusmus)[0]
        katkilar = vektor * katsayilar

        kelime_katkilari = []
        for ad, katki in zip(ozellik_adlari, katkilar):
            if ad.startswith("metin__") and katki > 0.05:
                terim = ad.replace("metin__", "")
                kelime_katkilari.append((terim, float(katki)))

        kelime_katkilari.sort(key=lambda x: x[1], reverse=True)
        riskli_kelimeler = [terim for terim, _ in kelime_katkilari[:6]]
    except Exception:
        riskli_kelimeler = []

    return {
        "besin_uyarilari": besin_uyarilari,
        "yapisal_bilgiler": yapısal_bilgiler,
        "riskli_kelimeler": riskli_kelimeler
    }
