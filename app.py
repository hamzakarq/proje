import os
from pathlib import Path
import easyocr
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ocr_okuyucu import (
    GidaKelimeOnarici,
    besin_tutarlilik_kontrolu,
    gorselden_analiz_et,
)
try:
    from claude_okuyucu import gorselden_analiz_et_claude
except Exception:
    gorselden_analiz_et_claude = None
from ozellik_cikarici import (
    BESIN_KARSILASTIRMA,
    GIRDILER,
    risk_nedenlerini_acikla,
    tek_urun_hazirla,
)

st.set_page_config(
    page_title="Akıllı Gıda Etiket Analizi",
    page_icon="🔍",
    layout="wide"
)

PROJE_DIZINI = Path(__file__).resolve().parent


@st.cache_resource
def modelleri_yukle():
    risk_modeli = joblib.load(PROJE_DIZINI / "risk_modeli.joblib")
    aciklayici_model = joblib.load(PROJE_DIZINI / "aciklayici_model.joblib")
    kategori_modeli = joblib.load(PROJE_DIZINI / "kategori_modeli.joblib")
    return risk_modeli, aciklayici_model, kategori_modeli


@st.cache_resource
def ocr_ve_sozluk_yukle():
    okuyucu = easyocr.Reader(["tr", "en"], gpu=False)
    onarici = GidaKelimeOnarici(PROJE_DIZINI / "tam_urun_oneri_havuzu.csv", min_frekans=3)
    return okuyucu, onarici


@st.cache_data
def havuzu_yukle():
    return pd.read_csv(PROJE_DIZINI / "tam_urun_oneri_havuzu.csv", dtype={"barkod": str})


def etiketi_analiz_et(kaynak, motor: str, api_anahtari: str) -> dict:
    """Seçilen OCR motoruyla etiketi okur; hata olursa arayüzde gösterip durur."""
    try:
        if motor.startswith("Claude"):
            if gorselden_analiz_et_claude is None:
                raise RuntimeError("claude_okuyucu modülü bulunamadı")
            return gorselden_analiz_et_claude(kaynak, api_anahtari)
        okuyucu, onarici = ocr_ve_sozluk_yukle()
        return gorselden_analiz_et(kaynak, okuyucu, onarici)
    except Exception as hata:
        st.error(f"Etiket okunamadı: {hata}")
        st.stop()


def benzer_saglikli_oneriler_bul(
    urun_df: pd.DataFrame,
    havuz_df: pd.DataFrame,
    risk_esigi: float = 60.0,
    saglikli_ust_sinir: float = 40.0,
    adet: int = 3
) -> pd.DataFrame:
    hedef = urun_df.iloc[0]
    kategori = hedef["kategori"]
    barkod = str(hedef.get("barkod", "")).strip()

    adaylar = havuz_df[
        (havuz_df["kategori"] == kategori) &
        (havuz_df["barkod"].astype(str).str.strip() != barkod) &
        (havuz_df["tahmini_risk_yuzde"] < saglikli_ust_sinir) &
        (havuz_df[["seker_100g", "doymus_yag_100g"]].notna().all(axis=1))
    ].copy()

    if adaylar.empty:
        adaylar = havuz_df[
            (havuz_df["kategori"] == kategori) &
            (havuz_df["barkod"].astype(str).str.strip() != barkod) &
            (havuz_df["tahmini_risk_yuzde"] < risk_esigi) &
            (havuz_df[["seker_100g", "doymus_yag_100g"]].notna().all(axis=1))
        ].copy()

    if adaylar.empty:
        return pd.DataFrame()

    komsu_sutunlar = BESIN_KARSILASTIRMA + ["tahmini_risk_yuzde"]
    doldurucu = SimpleImputer(strategy="median")
    olcekleyici = StandardScaler()

    aday_X = olcekleyici.fit_transform(doldurucu.fit_transform(adaylar[komsu_sutunlar]))
    hedef_ek = urun_df[BESIN_KARSILASTIRMA].copy()
    hedef_ek["tahmini_risk_yuzde"] = 20.0
    hedef_X = olcekleyici.transform(doldurucu.transform(hedef_ek[komsu_sutunlar]))

    k = min(adet, len(adaylar))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(aday_X)
    _, indeksler = nn.kneighbors(hedef_X)

    return adaylar.iloc[indeksler[0]].sort_values(by="tahmini_risk_yuzde").reset_index(drop=True)


risk_modeli, aciklayici_model, kategori_modeli = modelleri_yukle()
df_havuz = havuzu_yukle()
tum_kategoriler = ["Otomatik Tahmin Et"] + sorted(df_havuz["kategori"].dropna().unique().tolist())

varsayilanlar = {
    "form_barkod": "",
    "form_urun_adi": "",
    "form_kategori": "Otomatik Tahmin Et",
    "form_icindekiler": "",
    "besin_tablosu_var": False,
    "form_seker": 0.0,
    "form_doymus_yag": 0.0,
    "form_toplam_yag": 0.0,
    "form_karbonhidrat": 0.0,
    "form_tuz": 0.0,
    "form_sodyum": 0.0,
    "form_protein": 0.0,
    "form_lif": 0.0,
    "ocr_ham_metin": "",
    "ocr_secilen_asama": "",
    "ocr_islenmis_gorseller": {},
    "ocr_duzeltmeler": [],
    "ocr_tutarlilik_uyarilari": [],
    "ocr_barkod_bilgisi": ""
}
for anahtar, deger in varsayilanlar.items():
    if anahtar not in st.session_state:
        st.session_state[anahtar] = deger


def besin_formunu_guncelle(besinler: dict):
    okunan_var = any(v is not None for v in besinler.values())
    st.session_state["besin_tablosu_var"] = okunan_var
    st.session_state["form_seker"] = float(besinler["seker_100g"] or 0.0)
    st.session_state["form_doymus_yag"] = float(besinler["doymus_yag_100g"] or 0.0)
    st.session_state["form_toplam_yag"] = float(besinler["toplam_yag_100g"] or 0.0)
    st.session_state["form_karbonhidrat"] = float(besinler["karbonhidrat_100g"] or 0.0)
    st.session_state["form_tuz"] = float(besinler["tuz_100g"] or 0.0)
    st.session_state["form_sodyum"] = float(besinler["sodyum_100g"] or 0.0)
    st.session_state["form_protein"] = float(besinler["protein_100g"] or 0.0)
    st.session_state["form_lif"] = float(besinler["lif_100g"] or 0.0)


def havuzdan_satir_yukle(satir: pd.Series):
    st.session_state["form_barkod"] = str(satir["barkod"])
    st.session_state["form_urun_adi"] = str(satir["urun_adi"])
    st.session_state["form_kategori"] = (
        str(satir["kategori"]) if satir["kategori"] in tum_kategoriler else "Otomatik Tahmin Et"
    )
    st.session_state["form_icindekiler"] = str(satir["icindekiler"])
    besin_sozlugu = {
        k: (float(satir[k]) if pd.notna(satir[k]) else None)
        for k in [
            "seker_100g", "doymus_yag_100g", "toplam_yag_100g", "karbonhidrat_100g",
            "tuz_100g", "sodyum_100g", "protein_100g", "lif_100g"
        ]
    }
    besin_formunu_guncelle(besin_sozlugu)


st.title("Paketli Gıda Etiket Analizi ve Sağlıklı Alternatif Öneri Sistemi")
st.caption(
    "Paketin arkasındaki fotoğrafı yükleyin veya kayıtlı ürünlerden seçin; görüntü işleme ve makine öğrenmesi "
    "etiketi okusun, sağlık riskini hesaplasın ve %60 üzeri riskte sağlıklı alternatif önersin."
)

# --- SOL PANEL: VERİ GİRİŞİ ---
with st.sidebar:
    st.header("1. Veri Giriş Yöntemi")
    giris_modu = st.radio(
        "Nasıl veri girmek istersiniz?",
        ["Fotoğraftan Etiket Oku (Görüntü İşleme + OCR)", "Kayıtlı Ürün / Barkod Ara"]
    )

    if giris_modu == "Fotoğraftan Etiket Oku (Görüntü İşleme + OCR)":
        foto_modu = st.radio(
            "Fotoğraf Yükleme Seçeneği",
            ["Tek Fotoğraf (Hepsi Birlikte)", "İki Ayrı Fotoğraf (İçindekiler + Besin Tablosu)"]
        )

        ocr_motoru = st.radio(
            "OCR Motoru",
            ["Claude Vision (önerilen, API anahtarı gerekir)", "Yerel EasyOCR (çevrimdışı)"]
        )
        api_anahtari = ""
        if ocr_motoru.startswith("Claude"):
            api_anahtari = st.text_input(
                "Anthropic API Anahtarı",
                value=os.environ.get("ANTHROPIC_API_KEY", ""),
                type="password"
            )

        if foto_modu == "Tek Fotoğraf (Hepsi Birlikte)":
            tek_foto = st.file_uploader("Etiket Fotoğrafı Seçin", type=["jpg", "jpeg", "png", "webp"])
            if tek_foto and st.button("Fotoğrafı İşle ve Tara", type="primary", use_container_width=True):
                with st.spinner("Etiket okunuyor (motor: " + ocr_motoru.split(" (")[0] + ")..."):
                    sonuc = etiketi_analiz_et(tek_foto, ocr_motoru, api_anahtari)

                    st.session_state["ocr_secilen_asama"] = sonuc["secilen_asama"]
                    st.session_state["ocr_islenmis_gorseller"] = sonuc["islenmis_gorseller"]
                    st.session_state["ocr_ham_metin"] = "\n".join(sonuc["satirlar"])
                    st.session_state["ocr_duzeltmeler"] = sonuc["duzeltmeler"]
                    st.session_state["ocr_tutarlilik_uyarilari"] = sonuc["tutarlilik_uyarilari"]
                    st.session_state["ocr_barkod_bilgisi"] = ""

                    # Fotoğrafta barkod yakalandıysa önce veritabanında ara
                    eslesen_satir = None
                    if sonuc["barkod"]:
                        temiz_seri = df_havuz["barkod"].astype(str).str.strip()
                        eslesme = df_havuz[
                            (temiz_seri == sonuc["barkod"]) |
                            (temiz_seri.str.zfill(13) == sonuc["barkod"].zfill(13))
                        ]
                        if not eslesme.empty:
                            eslesen_satir = eslesme.iloc[0]

                    if eslesen_satir is not None:
                        havuzdan_satir_yukle(eslesen_satir)
                        st.session_state["ocr_barkod_bilgisi"] = (
                            f"Fotoğraftan barkod okundu ({sonuc['barkod']}) ve ürün veritabanından %100 doğrulukla getirildi!"
                        )
                    else:
                        st.session_state["form_barkod"] = sonuc["barkod"] or ""
                        st.session_state["form_urun_adi"] = sonuc.get("urun_adi") or Path(tek_foto.name).stem
                        st.session_state["form_kategori"] = "Otomatik Tahmin Et"
                        st.session_state["form_icindekiler"] = sonuc["icindekiler"]
                        besin_formunu_guncelle(sonuc["besinler"])

                st.success("Tarama tamamlandı! Sağdaki bölümden sonuçları ve işlenmiş görüntüleri inceleyebilirsiniz.")

        else:
            icindekiler_foto = st.file_uploader("1. Fotoğraf: İçindekiler Kısmı", type=["jpg", "jpeg", "png", "webp"], key="f_ic")
            besin_foto = st.file_uploader("2. Fotoğraf: Besin Değerleri Tablosu", type=["jpg", "jpeg", "png", "webp"], key="f_besin")

            if (icindekiler_foto or besin_foto) and st.button("Fotoğrafları İşle ve Tara", type="primary", use_container_width=True):
                with st.spinner("İki fotoğraf ayrı ayrı işleniyor..."):
                    sonuc_ic = etiketi_analiz_et(icindekiler_foto, ocr_motoru, api_anahtari) if icindekiler_foto else None
                    sonuc_besin = etiketi_analiz_et(besin_foto, ocr_motoru, api_anahtari) if besin_foto else None

                    birlesik_gorseller = {}
                    if sonuc_ic:
                        for k, v in sonuc_ic["islenmis_gorseller"].items():
                            birlesik_gorseller[f"[İçindekiler] {k}"] = v
                    if sonuc_besin:
                        for k, v in sonuc_besin["islenmis_gorseller"].items():
                            birlesik_gorseller[f"[Besin Tablosu] {k}"] = v

                    st.session_state["ocr_islenmis_gorseller"] = birlesik_gorseller
                    st.session_state["ocr_secilen_asama"] = (
                        f"İçindekiler: {sonuc_ic['secilen_asama']}" if sonuc_ic else ""
                    ) + (
                        f" | Besin: {sonuc_besin['secilen_asama']}" if sonuc_besin else ""
                    )
                    st.session_state["ocr_duzeltmeler"] = sonuc_ic["duzeltmeler"] if sonuc_ic else []
                    st.session_state["ocr_barkod_bilgisi"] = ""

                    ham_satirlar = []
                    if sonuc_ic:
                        ham_satirlar.extend(sonuc_ic["satirlar"])
                    if sonuc_besin:
                        ham_satirlar.append("--- BESİN TABLOSU ---")
                        ham_satirlar.extend(sonuc_besin["satirlar"])
                    st.session_state["ocr_ham_metin"] = "\n".join(ham_satirlar)

                    st.session_state["form_barkod"] = ""
                    st.session_state["form_urun_adi"] = Path(icindekiler_foto.name).stem if icindekiler_foto else "Taranan Ürün"
                    st.session_state["form_kategori"] = "Otomatik Tahmin Et"
                    st.session_state["form_icindekiler"] = sonuc_ic["icindekiler"] if sonuc_ic else ""

                    aktif_besin_sonucu = sonuc_besin if sonuc_besin else sonuc_ic
                    if aktif_besin_sonucu:
                        besin_formunu_guncelle(aktif_besin_sonucu["besinler"])
                        st.session_state["ocr_tutarlilik_uyarilari"] = aktif_besin_sonucu["tutarlilik_uyarilari"]
                    else:
                        st.session_state["ocr_tutarlilik_uyarilari"] = []

                st.success("İki fotoğraf da işlendi! Sağdaki tablodan doğruluğunu kontrol edin.")

    else:
        arama_metni = st.text_input("Barkod veya Ürün Adı Yazın", placeholder="Örn: Toblerone veya 869...")
        filtreli_havuz = df_havuz.copy()
        if arama_metni.strip():
            maske = (
                filtreli_havuz["urun_adi"].astype(str).str.contains(arama_metni, case=False, na=False) |
                filtreli_havuz["barkod"].astype(str).str.contains(arama_metni, case=False, na=False)
            )
            filtreli_havuz = filtreli_havuz[maske]

        if not filtreli_havuz.empty:
            secenekler = filtreli_havuz.head(50).apply(
                lambda r: f"{r['urun_adi']} ({r['marka']}) - [{r['barkod']}]", axis=1
            ).tolist()
            secilen_etiket = st.selectbox("Ürün Seçin", secenekler)
            if st.button("Seçilen Ürünü Getir", type="primary", use_container_width=True):
                secilen_barkod = secilen_etiket.split("[")[-1].replace("]", "").strip()
                satir = df_havuz[df_havuz["barkod"] == secilen_barkod].iloc[0]
                havuzdan_satir_yukle(satir)
                st.session_state["ocr_ham_metin"] = ""
                st.session_state["ocr_islenmis_gorseller"] = {}
                st.session_state["ocr_duzeltmeler"] = []
                st.session_state["ocr_tutarlilik_uyarilari"] = []
                st.session_state["ocr_barkod_bilgisi"] = ""

# --- GÖRÜNTÜ İŞLEME ÖNİZLEME VE ONARIM RAPORU ---
if st.session_state["ocr_barkod_bilgisi"]:
    st.success(st.session_state["ocr_barkod_bilgisi"])

if st.session_state["ocr_islenmis_gorseller"]:
    with st.expander("Görüntü İşleme Aşamalarını İncele (OCR Ne Gördü?)", expanded=True):
        st.caption(f"Otomatik Seçilen En Net Aşama: **{st.session_state['ocr_secilen_asama']}**")
        gorseller = st.session_state["ocr_islenmis_gorseller"]
        sutunlar = st.columns(min(3, len(gorseller)))
        for idx, (baslik, img_arr) in enumerate(gorseller.items()):
            with sutunlar[idx % len(sutunlar)]:
                st.image(img_arr, caption=baslik, use_container_width=True)

if st.session_state["ocr_duzeltmeler"] or st.session_state["ocr_ham_metin"]:
    with st.expander("Akıllı Kelime Onarımı ve Ham OCR Detayı", expanded=True):
        if st.session_state["ocr_duzeltmeler"]:
            duzeltme_metni = ", ".join([f"`{eski}` → **{yeni}**" for eski, yeni in st.session_state["ocr_duzeltmeler"]])
            st.markdown(f"**Gıda Sözlüğü ile Onarılan Kelimeler:** {duzeltme_metni}")
        else:
            st.caption("Kelime düzeyinde ek düzeltme gerekmedi.")
        if st.session_state["ocr_ham_metin"]:
            st.text_area("Ham OCR Satırları", value=st.session_state["ocr_ham_metin"], height=120, disabled=True)

if st.session_state["ocr_tutarlilik_uyarilari"]:
    for uyari in st.session_state["ocr_tutarlilik_uyarilari"]:
        st.warning(f"Besin Tablosu Uyarısı: {uyari}")

# --- ANA ALAN: ETİKET DOĞRULAMA FORMU ---
st.subheader("2. Etiket Bilgilerini Doğrulayın ve Analiz Edin")

with st.form("analiz_formu"):
    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        urun_adi = st.text_input("Ürün Adı", key="form_urun_adi")
    with col_u2:
        secilen_kategori = st.selectbox("Gıda Kategorisi", tum_kategoriler, key="form_kategori")

    icindekiler = st.text_area(
        "İçindekiler Metni (Gerekirse buradan düzenleyebilirsiniz)",
        height=115,
        key="form_icindekiler"
    )

    besin_dahil_et = st.checkbox(
        "100g Besin Değerleri Tablosunu Analize Dahil Et (Fotoğrafta tablo yoksa kapalı bırakın)",
        key="besin_tablosu_var"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        seker = st.number_input("Şeker (g)", min_value=0.0, max_value=100.0, step=0.1, key="form_seker")
        tuz = st.number_input("Tuz (g)", min_value=0.0, max_value=100.0, step=0.01, key="form_tuz")
    with c2:
        doymus_yag = st.number_input("Doymuş Yağ (g)", min_value=0.0, max_value=100.0, step=0.1, key="form_doymus_yag")
        sodyum = st.number_input("Sodyum (g)", min_value=0.0, max_value=100.0, step=0.01, key="form_sodyum")
    with c3:
        toplam_yag = st.number_input("Toplam Yağ (g)", min_value=0.0, max_value=100.0, step=0.1, key="form_toplam_yag")
        protein = st.number_input("Protein (g)", min_value=0.0, max_value=100.0, step=0.1, key="form_protein")
    with c4:
        karbonhidrat = st.number_input("Karbonhidrat (g)", min_value=0.0, max_value=100.0, step=0.1, key="form_karbonhidrat")
        lif = st.number_input("Lif (g)", min_value=0.0, max_value=100.0, step=0.1, key="form_lif")

    analiz_butonu = st.form_submit_button("Sağlık Riskini Analiz Et", type="primary", use_container_width=True)

# --- ANALİZ VE BİLİNÇLENDİRME SONUÇLARI ---
if analiz_butonu:
    if not icindekiler.strip():
        st.warning("Lütfen analiz için en azından İçindekiler metnini girin veya fotoğraf yükleyin.")
    else:
        if besin_dahil_et:
            form_besinler = {
                "seker_100g": seker,
                "doymus_yag_100g": doymus_yag,
                "toplam_yag_100g": toplam_yag,
                "karbonhidrat_100g": karbonhidrat,
                "tuz_100g": tuz,
                "sodyum_100g": sodyum,
                "protein_100g": protein,
                "lif_100g": lif
            }
            for u in besin_tutarlilik_kontrolu(form_besinler):
                st.warning(f"Besin Tablosu Kontrolü: {u}")

        if secilen_kategori == "Otomatik Tahmin Et":
            tahmini_kat = kategori_modeli.predict([f"{urun_adi} {icindekiler}"])[0]
        else:
            tahmini_kat = secilen_kategori

        urun_df = tek_urun_hazirla(
            urun_adi=urun_adi,
            icindekiler=icindekiler,
            seker_100g=seker if besin_dahil_et else np.nan,
            doymus_yag_100g=doymus_yag if besin_dahil_et else np.nan,
            toplam_yag_100g=toplam_yag if besin_dahil_et else np.nan,
            karbonhidrat_100g=karbonhidrat if besin_dahil_et else np.nan,
            tuz_100g=tuz if besin_dahil_et else np.nan,
            sodyum_100g=sodyum if besin_dahil_et else np.nan,
            protein_100g=protein if besin_dahil_et else np.nan,
            lif_100g=lif if besin_dahil_et else np.nan,
            kategori=tahmini_kat,
            barkod=st.session_state["form_barkod"]
        )

        risk_yuzde = float(risk_modeli.predict_proba(urun_df[GIRDILER])[0, 1] * 100)
        aciklama = risk_nedenlerini_acikla(urun_df, aciklayici_model)

        st.divider()
        st.subheader("3. Sağlık Risk Analizi ve Bilinçlendirme Raporu")

        sol_kart, sag_kart = st.columns([1, 2])
        with sol_kart:
            st.metric(label="Tahmini Sağlık Risk Skoru", value=f"%{risk_yuzde:.1f}")
            st.progress(min(int(risk_yuzde), 100))
            st.caption(f"Belirlenen Kategori: **{tahmini_kat}**")
            if not besin_dahil_et:
                st.caption("ℹ️ Besin tablosu girilmediği için değerlendirme içerik bileşenleri üzerinden yapıldı.")

            if risk_yuzde < 35.0:
                st.success("DÜŞÜK RİSK: Temiz içerikli / dengeli besin profili.")
            elif risk_yuzde < 60.0:
                st.warning("ORTA RİSK: Porsiyon kontrolü ile tüketilmesi önerilir.")
            else:
                st.error("YÜKSEK RİSK (%60+): Düzenli tüketimi önerilmez.")

        with sag_kart:
            st.markdown("#### Bu Ürün Neden Bu Skoru Aldı?")

            if aciklama["besin_uyarilari"]:
                for uyari in aciklama["besin_uyarilari"]:
                    st.markdown(f"- 🔴 {uyari}")

            if aciklama["riskli_kelimeler"]:
                kelime_etiketleri = ", ".join([f"**{k}**" for k in aciklama["riskli_kelimeler"]])
                st.markdown(f"- ⚠️ **Risk puanını yükselten içerik bileşenleri:** {kelime_etiketleri}")

            if aciklama["yapisal_bilgiler"]:
                for bilgi in aciklama["yapisal_bilgiler"]:
                    ikon = "🟢" if bilgi.startswith("Olumlu") else "🟠"
                    st.markdown(f"- {ikon} {bilgi}")

            if not (aciklama["besin_uyarilari"] or aciklama["riskli_kelimeler"] or aciklama["yapisal_bilgiler"]):
                st.markdown("- 🟢 Belirgin bir yüksek şeker, doymuş yağ veya yoğun katkı maddesi bulgusuna rastlanmadı.")

        if risk_yuzde >= 60.0:
            st.divider()
            st.subheader(f"'{tahmini_kat}' Kategorisinden Daha Sağlıklı Alternatifler")
            oneriler = benzer_saglikli_oneriler_bul(urun_df, df_havuz, risk_esigi=60.0, saglikli_ust_sinir=40.0, adet=3)

            if oneriler.empty:
                st.info("Bu kategoride besin değerleri eksiksiz ve düşük riskli kayıtlı alternatif bulunamadı.")
            else:
                kartlar = st.columns(len(oneriler))
                for idx, (_, alt) in enumerate(oneriler.iterrows()):
                    with kartlar[idx]:
                        marka = alt["marka"] if pd.notna(alt["marka"]) and str(alt["marka"]).strip() else "Markasız"
                        st.markdown(f"**{idx + 1}. {alt['urun_adi']}**")
                        st.caption(f"Marka: {marka}")
                        st.metric("Risk Skoru", f"%{alt['tahmini_risk_yuzde']}")
                        st.write(
                            f"- Şeker: **{alt['seker_100g']}g**\n"
                            f"- Doymuş Yağ: **{alt['doymus_yag_100g']}g**\n"
                            f"- Protein: **{alt['protein_100g']}g** | Lif: **{alt['lif_100g']}g**"
                        )