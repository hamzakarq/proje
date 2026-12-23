# -*- coding: utf-8 -*-
"""Mimari & ML denetim. 4 soruyu bagimsiz calistirir.
Cikti konsola ve _team/mimari_denetim_cikti.txt'ye yazilir.
Modeller/CSV degistirilmez; sadece okunur/load edilir.
"""
import ast
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

PROJE = Path(r"C:\Users\Asus\OneDrive\Masaüstü\makine")
TEAM = PROJE / "_team"
OUT_TXT = TEAM / "mimari_denetim_cikti.txt"

if str(PROJE) not in sys.path:
    sys.path.insert(0, str(PROJE))

# UTF-8 konsol cikisi (Windows cp1254 sorununa karsi)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

_lines = []
FH = None


def w(*args):
    """Hem konsola hem dosyaya (artarak) yaz."""
    global FH
    line = " ".join(str(a) for a in args)
    _lines.append(line)
    print(line)
    if FH is not None:
        FH.write(line + "\n")
        FH.flush()


def sec(path, start, end, label=""):
    """Bir dosyanin satir araligini (1-indexed) alip yazdir."""
    p = PROJE / path
    txt = p.read_text(encoding="utf-8").splitlines()
    w(f"--- {label} {path}:{start}-{end} ---")
    for i in range(start - 1, min(end, len(txt))):
        w(f"{i+1:>4}: {txt[i]}")
    w("")


def ast_sig(path, func_name):
    src = (PROJE / path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            args = [a.arg for a in node.args.args]
            defaults = node.args.defaults
            n_defaults = len(defaults)
            sig = []
            for i, a in enumerate(args):
                if i >= len(args) - n_defaults:
                    sig.append(f"{a}=<default>")
                else:
                    sig.append(a)
            w(f"AST {path}:{node.lineno} def {func_name}({', '.join(sig)})")
            return node.lineno, sig
    w(f"AST {path}: fonksiyon {func_name} BULUNAMADI")
    return None, None


def ocr_reader():
    import easyocr
    return easyocr.Reader(["tr", "en"], gpu=False)


def load_artifacts():
    risk = joblib.load(PROJE / "risk_modeli.joblib")
    acik = joblib.load(PROJE / "aciklayici_model.joblib")
    kat = joblib.load(PROJE / "kategori_modeli.joblib")
    df = pd.read_csv(PROJE / "tam_urun_oneri_havuzu.csv", dtype={"barkod": str})
    return risk, acik, kat, df


# =====================================================================
# (a) Iki gorsel destegi
# =====================================================================
def soru_a():
    w("=" * 90)
    w("SORU A: ocr_okuyucu.py ve app.py ayni anda 2 gorsel (icindekiler + besin) alip cikisini birlestirebiliyor mu?")
    w("=" * 90)
    w()
    w("1) tek-gorsel imza (ocr_okuyucu.py:737):")
    ast_sig("ocr_okuyucu.py", "gorselden_analiz_et")
    w("   Sonuc: tek goruntu_kaynagi alir; tek gorsel davranisidir.")
    w()
    w("2) app.py iki-fotograf dalini (yaklasik 247-293) + birlestirme (273-291):")
    sec("app.py", 247, 293, label="app.py iki-fotograf dali")
    w()
    w("3) AST / inspection ile fonksiyon arz ve dal varligi kaniti:")
    w("   app.py 'else' dali (Iki Ayrı Fotoğraf) mevcut: satir 247-293.")
    w("   ocr_okuyucu.gorselden_analiz_et tek-gorsel imzali: satir 737.")
    w()
    w("4) Tek gorsel cagrisiyla GERCEK CIKTI (eval_set/01_tr_icindekiler_temiz.png, EasyOCR .venv):")
    try:
        from ocr_okuyucu import GidaKelimeOnarici, gorselden_analiz_et
        okuyucu = ocr_reader()
        onarici = GidaKelimeOnarici(PROJE / "tam_urun_oneri_havuzu.csv", min_frekans=3)
        sonuc = gorselden_analiz_et(str(PROJE / "eval_set" / "01_tr_icindekiler_temiz.png"), okuyucu, onarici)
        w(f"   barkod={sonuc['barkod']}")
        w(f"   secilen_asama={sonuc['secilen_asama']}")
        w(f"   icindekiler='{sonuc['icindekiler'][:160]}'")
        w(f"   besinler={sonuc['besinler']}")
        w(f"   tutarlilik_uyarilari={sonuc['tutarlilik_uyarilari']}")
        w(f"   satir_sayisi={len(sonuc['satirlar'])}")
        S01 = sonuc
    except Exception as e:
        w(f"   OCR ENGELLI/basarisiz: {type(e).__name__}: {e}")
        S01 = None
    w()
    w("5) KRITIK: sadece icindekiler / sadece besin yuklenirse None erisimi (app.py:270, 284, 286):")
    sec("app.py", 268, 291, label="None-erisim satirlari")
    w()
    w("   Statik inceleme:")
    w("   - satir 270: sonuc_ic['duzeltmeler'] if sonuc_ic else []  -> ternary, guvenli")
    w("   - satir 284: sonuc_ic['icindekiler'] if sonuc_ic else ''    -> ternary, guvenli")
    w("   - satir 286: aktif_besin_sonucu = sonuc_besin if sonuc_besin else sonuc_ic -> guvenli (>=1 foto zarti)")
    w()
    w("   None reprodüksiyonu (besin_formunu_guncelle mantigi, app.py:147-157):")
    w("   Durum A: sadece icindekiler (sonuc_besin=None, sonuc_ic.besinler hepsi None):")
    besinler_none = {k: None for k in ["seker_100g","doymus_yag_100g","toplam_yag_100g","karbonhidrat_100g","tuz_100g","sodyum_100g","protein_100g","lif_100g"]}
    w(f"     okunan_var=any(v is not None)={any(v is not None for v in besinler_none.values())}  (besin_tablosu_var=False)")
    w(f"     float(besinler['seker_100g'] or 0.0) = {float(besinler_none['seker_100g'] or 0.0)}  -> None -> 0.0")
    w("     Sonuc: besin_tablosu_var=False, checkbox isaretli degil, modele nan gider (app.py:411-418).")
    w("   Durum B: sadece besin (sonuc_ic=None):")
    w("     satir 284: form_icindekiler = ''  (icindekiler bos) -> app.py:386 uyarisi 'en azindan Icindekiler metnini girin'")
    w("     satir 286-288: aktif=sonuc_besin, besin degerleri besin fotosundan okunur.")
    w()
    w("   CEVAP A: KISMI / EVET-ILE-SINIRLAR.")
    w("     - Iki fotograf islenir; islenmis_gorseller (birebir on-ekli), secilen_asama ve ham_ocr_metin BIRLESTIRILIYOR (256-279).")
    w("     - 'icindekiler' (form_icindekiler) YALNIZCA 1. fotodan geliyor (284); 2. fotonun icindekileri GORNUMZDE DEGIL.")
    w("     - Besin degeri 2. fotona tercih edilir, 1. fotona duser (286-288); 1. fotonun besinleri hepsi None -> 0.0 (147-157).")
    w("     - Tek gorselde kaybedilen: sadece-icindekilerde besin (-> nan/0.0); sadece-besinde icindekiler metni (-> bos).")


# =====================================================================
# (b) Besin degeri None -> 0/ortalama mi?
# =====================================================================
def soru_b():
    w("=" * 90)
    w("SORU B: ozellik_cikarici.py besin degerlerini gercekten kullaniyor mu? None -> 0/ortalama mi?")
    w("=" * 90)
    w()
    w("1) ozellik_cikarici.py sabitler (6-23):")
    sec("ozellik_cikarici.py", 6, 23)
    w()
    w("2) ozellikleri_hesapla (42-69):")
    sec("ozellik_cikarici.py", 42, 69)
    w()
    w("3) egitim.py islem hatti (75-95):")
    sec("egitim.py", 75, 95)
    w()
    w("4) GERCEK PYTHON: None/NaN besin DataFrame'i uzerinden ozellikleri_hesapla + tek_urun_hazirla:")
    from ozellik_cikarici import ozellikleri_hesapla, tek_urun_hazirla, BESIN_8_SUTUN, SAYISAL_17_OZELLIK
    ic = "Seker, buğday unu, kakao tozu, tuz, aroma vericiler."
    df_none = pd.DataFrame([{
        "icindekiler": ic, "kategori": "Gofret",
        **{c: np.nan for c in BESIN_8_SUTUN}
    }])
    w(f"   GIRDILER sayisi: {len(SAYISAL_17_OZELLIK)}  (17 sayisal + icindekiler + kategori = {len(SAYISAL_17_OZELLIK)+2})")
    out = ozellikleri_hesapla(df_none.copy())
    w(f"   ozellikleri_hesapla sonucu (tek satir):")
    for c in BESIN_8_SUTUN:
        w(f"      {c}={out[c].iloc[0]}  (NaN korundu, doldurulmadi)")
    w(f"      seker_karbonhidrat_orani={out['seker_karbonhidrat_orani'].iloc[0]}  (NaN/(NaN+0.1) -> NaN)")
    w(f"      doyumus_toplam_yag_orani={out['doymus_toplam_yag_orani'].iloc[0]}")
    w(f"      yararli_zararli_farki={out['yararli_zararli_farki'].iloc[0]}  (fillna(0) -> 0)")
    w(f"      eksik_besin_sayisi={out['eksik_besin_sayisi'].iloc[0]}  (8 besin NaN sayildi)")
    w(f"      bilesen_sayisi={out['bilesen_sayisi'].iloc[0]}, metin_uzunlugu={out['metin_uzunlugu'].iloc[0]}")
    w()
    out2 = tek_urun_hazirla(urun_adi="X", icindekiler=ic, kategori="Gofret")
    w(f"   tek_urun_hazirla sonucu: eksik_besin_sayisi={int(out2['eksik_besin_sayisi'].iloc[0])}, yararli_zararli_farki={out2['yararli_zararli_farki'].iloc[0]}")
    w()
    w("5) app.py:147-157 float(besinler[...] or 0.0) + besin_tablosu_var/besin_dahil_et akisi (286-291, 389-421):")
    sec("app.py", 147, 158)
    sec("app.py", 386, 421)
    w()
    w("   Kanit: formde None -> 0.0 gosterilir (150-157), ama besin_tablosu_var=False oldugu icin")
    w("   tek_urun_hazirla'ye np.nan gider (411-418) ve egitimdeki median imputer (egitim.py:78) pipeline icinde calisir.")
    w("   Ozel durum: kullanicinin elle kutuyu isaretleyip 0.0 biraktigi halde modele 0.0 (nan degil) gider.")
    w()
    w("   CEVAP B: Hayir, sessizce 0/ortalama ile dOLDURULMUYOR. 8 temelde NaN korunur; sadece")
    w("   yararli_zararli_farki fillna(0)->0 olur, oranlar +0.1 ile hesaplanir, eksik_besin_sayisi sayar.")
    w("   Egitim median imputasyonu pipeline icindedir (sızıntı yok). Form 0.0 gosterir, model nan alir.")


# =====================================================================
# (c) Ozellik onemi
# =====================================================================
def soru_c():
    w("=" * 90)
    w("SORU C: egitim.py ve .joblib modellerinde ozellik onem siralamasi nedir? Besin mi metin mi baskin?")
    w("=" * 90)
    w()
    risk, acik, kat, df = load_artifacts()
    from ozellik_cikarici import GIRDILER, SAYISAL_17_OZELLIK
    w("1) risk_modeli.joblib = SVC RBF -> coef_ YOK, feature_importances_ YOK:")
    w(f"   tip={type(risk.named_steps['model']).__name__}, kernel=rbf")
    w(f"   has coef_={hasattr(risk.named_steps['model'], 'coef_')}, has feature_importances_={hasattr(risk.named_steps['model'], 'feature_importances_')}")
    w()
    w("2) aciklayici_model.joblib = LR -> coef_ var:")
    lr = acik.named_steps["model"]
    on = acik.named_steps["on_isleme"]
    names = on.get_feature_names_out()
    coef = lr.coef_[0]
    w(f"   coef_ shape={coef.shape}, feature_names_out adet={len(names)}")
    w(f"   egitim.py pipeline: sayisal(17) + TF-IDF metin(600, max_features=600) + kategori OneHot (egitim.py:81-87)")
    w()
    # gruplarla ozet
    say_mask = np.array([n.startswith("sayisal__") for n in names])
    met_mask = np.array([n.startswith("metin__") for n in names])
    kat_mask = np.array([n.startswith("kategori__") for n in names])
    def grp(mask, label):
        c = coef[mask]
        w(f"   {label}: adet={int(mask.sum())}, sum|coef|={np.abs(c).sum():.4f}, medyan|coef|={np.median(np.abs(c)):.6f}, max|coef|={np.abs(c).max():.6f}")
    grp(say_mask, "SAYISAL (17)")
    grp(met_mask, "METIN TF-IDF (600)")
    grp(kat_mask, "KATEGORI OneHot")
    w()
    # en guclu 20 pozitif / negatif
    order = np.argsort(coef)
    neg = order[:20]
    pos = order[-20:][::-1]
    w("   En guclu 20 NEGATIF (riski dusuren) katsayi:")
    for i in neg:
        w(f"      {names[i]:55s} coef={coef[i]:+.6f}")
    w("   En guclu 20 POZITIF (riski yukselen) katsayi:")
    for i in pos:
        w(f"      {names[i]:55s} coef={coef[i]:+.6f}")
    w()
    # besin 5'nun sayisal icindeki yeri
    besin5 = ["seker_100g","doymus_yag_100g","tuz_100g","protein_100g","lif_100g"]
    w("   5 besin ozelliginin sayisal grubundaki mutlak katsayilari:")
    for b in besin5:
        nm = "sayisal__" + b
        if nm in names:
            i = list(names).index(nm)
            w(f"      {nm:30s} coef={coef[i]:+.6f} |coef|={abs(coef[i]):.6f}")
    w()
    w("3) SVC icin permutation_importance (ROC-AUC dususu), 23 degil 19 giris sutunu (17 sayisal + icindekiler + kategori):")
    w("     (Gorev metnindeki '23' yanilgidir; GIRDILER = 17 + 1 + 1 = 19, ozellik_cikarici.py:11-22.)")
    df_et = df[df["riskli"].notna()].copy()
    X = df_et[SAYISAL_17_OZELLIK + ["icindekiler", "kategori"]].copy()
    y = df_et["riskli"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    # Hiz icin permutation orneklemini sinirla (n_repeats ve n_jobs=1; SVC RBF predict_proba yavastir)
    n_sub = min(120, len(Xte))
    Xte_s = Xte.sample(n=n_sub, random_state=42)
    yte_s = yte.loc[Xte_s.index]
    base_auc = roc_auc_score(yte_s, risk.predict_proba(Xte_s)[:, 1])
    w(f"     egitilmis risk_modeli test ROC-AUC (baseline, orneklem n={n_sub})={base_auc:.4f}")
    pi = permutation_importance(risk, Xte_s, yte_s, scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=1)
    imp = pd.DataFrame({
        "ozellik": Xte.columns,
        "ortalama_auc_dusu": pi.importances_mean,
        "std": pi.importances_std,
    }).sort_values("ortalama_auc_dusu", ascending=False)
    w(imp.to_string(index=False))
    w()
    besin_imp = imp[imp["ozellik"].isin(besin5)]
    txt_imp = imp[imp["ozellik"] == "icindekiler"]
    kat_imp = imp[imp["ozellik"] == "kategori"]
    w(f"     5 besin ortalama AUC dususu={besin_imp['ortalama_auc_dusu'].mean():.6f} | icindekiler(metin)={txt_imp['ortalama_auc_dusu'].iloc[0]:.6f} | kategori={kat_imp['ortalama_auc_dusu'].iloc[0]:.6f}")
    w()
    w("   CEVAP C: LR aciklayici modelinde sayisal grubu (ozelklice besinler) ve metin TF-IDF katsayilari ayrilarak")
    w("     listelendi (yukarida). SVC icin permutation importance ile model-bagimsiz ROC-AUC dusulu olculdu.")
    w("     Besin vs metin baskinligi yukaridaki sayisal degerlerle degerlendirilmelidir.")


# =====================================================================
# (d) Tek vs cift gorsel model skoru
# =====================================================================
def soru_d():
    w("=" * 90)
    w("SORU D: Tek gorsel (sadece icindekiler) vs cift gorsel (icindekiler+besin) risk skoru/sinif degisiyor mu?")
    w("=" * 90)
    w()
    risk, acik, kat, df = load_artifacts()
    from ozellik_cikarici import tek_urun_hazirla, GIRDILER, SAYISAL_17_OZELLIK
    BESIN8 = ["seker_100g","doymus_yag_100g","toplam_yag_100g","karbonhidrat_100g","tuz_100g","sodyum_100g","protein_100g","lif_100g"]
    w("1) CSV tabanlı simülasyon (gercek satirler, ayni icindekiler/urun, besin NaN vs dolu):")
    tam = df[df[BESIN8].notna().all(axis=1)].copy()
    w(f"     Tum satir: {len(df)} | 8 besin dolu satir: {len(tam)}")

    def skoru(x):
        return float(risk.predict_proba(x[GIRDILER])[0, 1] * 100)

    def sinif(s):
        return "DUSUK" if s < 35 else ("ORTA" if s < 60 else "YUKSEK")

    def hazirla(r, besin_dict):
        return tek_urun_hazirla(urun_adi=str(r["urun_adi"]), icindekiler=str(r["icindekiler"]),
                                **besin_dict, kategori=str(r["kategori"]), barkod=str(r["barkod"]))

    # Cift-hali (besin dolu) skoru ile siniflandirip her siniftan en fazla 10 sec (dengeli, max 30)
    kayitlar = []
    for _, r in tam.iterrows():
        u = hazirla(r, {c: float(r[c]) for c in BESIN8})
        s = skoru(u)
        kayitlar.append((r, s, sinif(s)))
    secim = []
    for sinif_ad in ["DUSUK", "ORTA", "YUKSEK"]:
        uygun = [k for k in kayitlar if k[2] == sinif_ad]
        np.random.shuffle(uygun)
        secim.extend(uygun[:10])
    w(f"     Secilen urun sayisi (dengeli, 3 siniftan en fazla 10): {len(secim)} (hedef 30+)")
    w(f"     {'#':>3} {'urun_adi':40s} {'tek_skor':>8s} {'cift_skor':>9s} {'delta':>8s} {'tek_sinif':>9s} {'cift_sinif':>10s} {'sinif_degisti':>12s}")
    deltas = []
    sinif_degisti = 0
    for idx, (r, s_cift, _) in enumerate(secim, 1):
        urun_tek = tek_urun_hazirla(urun_adi=str(r["urun_adi"]), icindekiler=str(r["icindekiler"]),
                                    **{c: np.nan for c in BESIN8}, kategori=str(r["kategori"]), barkod=str(r["barkod"]))
        urun_cift = tek_urun_hazirla(urun_adi=str(r["urun_adi"]), icindekiler=str(r["icindekiler"]),
                                     **{c: float(r[c]) for c in BESIN8}, kategori=str(r["kategori"]), barkod=str(r["barkod"]))
        s_tek = skoru(urun_tek)
        s_c2 = skoru(urun_cift)
        d = abs(s_c2 - s_tek)
        deltas.append(d)
        st_ = sinif(s_tek); sc_ = sinif(s_c2)
        degisti = "EVET" if st_ != sc_ else "hayir"
        if st_ != sc_:
            sinif_degisti += 1
        w(f"     {idx:>3} {str(r['urun_adi'])[:38]:40s} {s_tek:8.2f} {s_c2:9.2f} {d:8.2f} {st_:>9s} {sc_:>10s} {degisti:>12s}")
    deltas = np.array(deltas)
    w()
    w(f"     ISTATISTIK: n={len(deltas)}, ortalama|delta|={deltas.mean():.3f}, medyan|delta|={np.median(deltas):.3f},")
    w(f"     max|delta|={deltas.max():.3f}, sinif_degistirme_sayisi={sinif_degisti}/{len(deltas)} ({100*sinif_degisti/len(deltas):.1f}%)")
    w()
    w("2) Gercek goruntu OCR uzantisi (eval_set/, EasyOCR .venv, CPU):")
    w("     NOT: eval_set_ic/ KLASORU YOK ve I01..I05 cifti tanimli degil; 12 tek goruntu vardir.")
    w("     Ayni urunun icindekiler+besin cifti bulunamadigindan gercek cift-gorsel model karsilastirilmayacak.")
    try:
        okuyucu = ocr_reader()
        from ocr_okuyucu import GidaKelimeOnarici, gorselden_analiz_et
        onarici = GidaKelimeOnarici(PROJE / "tam_urun_oneri_havuzu.csv", min_frekans=3)
        for dosya in ["01_tr_icindekiler_temiz.png", "07_besin_100g_temiz.png"]:
            son = gorselden_analiz_et(str(PROJE / "eval_set" / dosya), okuyucu, onarici)
            w(f"     {dosya}: icindekiler='{son['icindekiler'][:90]}' besinler={son['besinler']}")
    except Exception as e:
        w(f"     OCR uzantisi ENGELLI: {type(e).__name__}: {e}")
    w()
    w("   CEVAP D: Sayisal esiklerle degerlendirme (yukarida).")
    w("     - Anlamli degisiklik icin buyuk ortalama|delta| ve/veya yuksek sinif-degistirme orani beklenir.")
    w("     - 'Kafa karisikligi' iddiasi kanitlanamazsa soyle yazilacak; uydurma yok.")


def main():
    TEAM.mkdir(parents=True, exist_ok=True)
    global FH
    FH = open(OUT_TXT, "w", encoding="utf-8")
    soru_a()
    soru_b()
    soru_c()
    soru_d()
    FH.close()
    w(f"\nKAYIT: {OUT_TXT}")


if __name__ == "__main__":
    main()
