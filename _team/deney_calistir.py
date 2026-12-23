# -*- coding: utf-8 -*-
"""Deney calistir: IC_SET + DIS_SET (tek vs cift gorsel). Uygulama kodlarini degistirmez, sadece import eder."""
import sys, json, time, re
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import easyocr

ROOT = Path(r"C:\Users\Asus\OneDrive\Masaüstü\makine")
TEAM = ROOT / "_team"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from ocr_okuyucu import GidaKelimeOnarici, gorselden_analiz_et
from ozellik_cikarici import tek_urun_hazirla, GIRDILER, BESIN_8_SUTUN

RISK = joblib.load(ROOT / "risk_modeli.joblib")
KAT = joblib.load(ROOT / "kategori_modeli.joblib")

IC_SET = json.loads((TEAM / "ic_set.json").read_text(encoding="utf-8"))
DIS_SET = json.loads((ROOT / "eval_set_dis" / "ground_truth_dis.json").read_text(encoding="utf-8"))

OKUYUCU = easyocr.Reader(["tr", "en"], gpu=False)
ONARICI = GidaKelimeOnarici(ROOT / "tam_urun_oneri_havuzu.csv", min_frekans=3)

BESIN8 = ["seker_100g","doymus_yag_100g","toplam_yag_100g","karbonhidrat_100g","tuz_100g","sodyum_100g","protein_100g","lif_100g"]

def sinif_skor(s):
    return "DUSUK" if s < 35 else ("ORTA" if s < 60 else "YUKSEK")

def skoru(df):
    return float(RISK.predict_proba(df[GIRDILER])[0, 1] * 100)

def hazirla(urun_adi, icindekiler, besin, kategori, barkod=""):
    bd = {c: (float(besin[c]) if besin and besin.get(c) is not None else np.nan) for c in BESIN8}
    return tek_urun_hazirla(urun_adi=urun_adi, icindekiler=icindekiler, kategori=kategori, barkod=barkod, **bd)

def benzerlik(a, b):
    from difflib import SequenceMatcher
    return SequenceMatcher(None, str(a or "").lower(), str(b or "").lower()).ratio()

# ---------- Deney 1 ----------
print("=" * 90)
print("DENEY 1: IC_SET (15 CSV urun) - sadece icindekiler vs icindekiler+besin")
print("=" * 90)
d1 = []
for p in IC_SET:
    u_tek = hazirla(p["urun_adi"], p["icindekiler"], None, p["kategori"], p["barkod"])
    u_cift = hazirla(p["urun_adi"], p["icindekiler"], p["besin_100g"], p["kategori"], p["barkod"])
    s_tek, s_cift = skoru(u_tek), skoru(u_cift)
    d1.append({
        "id": p["id"], "urun_adi": p["urun_adi"], "marka": p["marka"], "kategori": p["kategori"],
        "sinif": p["sinif"], "tahmini_risk_yuzde": p.get("tahmini_risk_yuzde"),
        "tek_skor": round(s_tek, 2), "cift_skor": round(s_cift, 2), "delta": round(abs(s_cift - s_tek), 2),
        "tek_sinif": sinif_skor(s_tek), "cift_sinif": sinif_skor(s_cift),
        "sinif_degisti": sinif_skor(s_tek) != sinif_skor(s_cift)
    })
    print(f"{p['id']} | {p['urun_adi'][:38]:40s} tek={s_tek:6.2f} cift={s_cift:6.2f} d={abs(s_cift-s_tek):5.2f} {sinif_skor(s_tek)}->{sinif_skor(s_cift)} degisti={sinif_skor(s_tek)!=sinif_skor(s_cift)}")

d1_df = pd.DataFrame(d1)
n = len(d1)
print(f"\nISTATISTIK: n={n}, ortalama|delta|={d1_df['delta'].mean():.3f}, medyan={d1_df['delta'].median():.3f}, max={d1_df['delta'].max():.3f}")
print(f"sinif_degistirme={int(d1_df['sinif_degisti'].sum())}/{n} (%{100*d1_df['sinif_degisti'].mean():.1f})")

# ---------- Deney 2 ----------
print("\n" + "=" * 90)
print("DENEY 2: DIS_SET (15 urun x 2 gorsel) - OCR + model tek vs cift gorsel")
print("=" * 90)
ESLE = {"yag_100g": "toplam_yag_100g"}
def besin_karsilastir(ocr_besin, expected):
    """MAE + eslesme sayisi (kesisen alanlar, expected non-null)."""
    mapping = {"seker_100g":"seker_100g","doymus_yag_100g":"doymus_yag_100g","toplam_yag_100g":"yag_100g",
               "karbonhidrat_100g":"karbonhidrat_100g","lif_100g":"lif_100g","protein_100g":"protein_100g","tuz_100g":"tuz_100g"}
    degerler, maeler = [], []
    for ocr_k, exp_k in mapping.items():
        ev = expected.get(exp_k)
        if ev is None:
            continue
        ov = ocr_besin.get(ocr_k)
        if ov is None:
            continue
        degerler.append((ocr_k, ev, ov))
        maeler.append(abs(ov - ev))
    eslesme = sum(1 for _, ev, ov in degerler if abs(ov - ev) <= max(0.5, 0.1 * abs(ev)))
    return {"mae": round(float(np.mean(maeler)), 3) if maeler else None,
            "eslesme": eslesme, "toplam": len(degerler), "detay": degerler}

d2 = []
for g in DIS_SET:
    did = g["id"]
    ic_path = str(ROOT / "eval_set_dis" / g["icindekiler_gorsel"])
    bs_path = str(ROOT / "eval_set_dis" / g["besin_gorsel"])
    try:
        s_ic = gorselden_analiz_et(ic_path, OKUYUCU, ONARICI)
    except Exception as e:
        s_ic = {"barkod": None, "icindekiler": "", "satirlar": [], "besinler": {c: None for c in BESIN8}, "tutarlilik_uyarilari": [], "secilen_asama": "HATA: " + str(e)}
    try:
        s_bs = gorselden_analiz_et(bs_path, OKUYUCU, ONARICI)
    except Exception as e:
        s_bs = {"barkod": None, "icindekiler": "", "satirlar": [], "besinler": {c: None for c in BESIN8}, "tutarlilik_uyarilari": [], "secilen_asama": "HATA: " + str(e)}

    barkod_ocr = s_ic.get("barkod") or s_bs.get("barkod")
    barkod_gt = g["barkod"]
    barkod_dogru = (str(barkod_ocr).strip() == str(barkod_gt).strip()) if barkod_ocr else False

    ic_ocr = s_ic.get("icindekiler") or ""
    ic_gt = g.get("expected_icindekiler") or ""
    ic_benzerlik = round(benzerlik(ic_ocr, ic_gt), 3)
    anahtar_var = sum(1 for k in (g.get("anahtar_bilesenler") or []) if k.lower() in ic_ocr.lower())
    anahtar_top = len(g.get("anahtar_bilesenler") or [])

    besin_ocr = s_bs.get("besinler") or {c: None for c in BESIN8}
    besin_cmp = besin_karsilastir(besin_ocr, g.get("expected_nutrition_100g") or {})

    # Tek gorsel: sadece icindekiler (besin NaN)
    u_tek = hazirla(g["urun_adi"], ic_ocr, None, "Otomatik Tahmin Et", barkod_ocr or "")
    s_tek = skoru(u_tek)
    # Cift gorsel: icindekiler + besin
    u_cift = hazirla(g["urun_adi"], ic_ocr, besin_ocr, "Otomatik Tahmin Et", barkod_ocr or "")
    s_cift = skoru(u_cift)

    d2.append({
        "id": did, "urun_adi": g["urun_adi"], "sinif_gt": g["sinif"], "barkod_gt": barkod_gt,
        "barkod_ocr": barkod_ocr, "barkod_dogru": barkod_dogru,
        "ic_benzerlik": ic_benzerlik, "anahtar_var": anahtar_var, "anahtar_top": anahtar_top,
        "besin_mae": besin_cmp["mae"], "besin_eslesme": besin_cmp["eslesme"], "besin_toplam": besin_cmp["toplam"],
        "tek_skor": round(s_tek, 2), "cift_skor": round(s_cift, 2), "delta": round(abs(s_cift - s_tek), 2),
        "tek_sinif": sinif_skor(s_tek), "cift_sinif": sinif_skor(s_cift),
        "sinif_degisti": sinif_skor(s_tek) != sinif_skor(s_cift),
        "ic_ocr_on": ic_ocr[:200]
    })
    print(f"{did} | {g['urun_adi'][:36]:38s} barkod={'DOGRU' if barkod_dogru else 'YANLIS/OKUNAMADI'} ic_sim={ic_benzerlik} anahtar={anahtar_var}/{anahtar_top} besin_mae={besin_cmp['mae']} tek={s_tek:6.2f} cift={s_cift:6.2f} d={abs(s_cift-s_tek):5.2f} {sinif_skor(s_tek)}->{sinif_skor(s_cift)}")

d2_df = pd.DataFrame(d2)
print(f"\nDENEY 2 OZET: n={len(d2)}")
print(f"  barkod_dogru={int(d2_df['barkod_dogru'].sum())}/{len(d2)} (%{100*d2_df['barkod_dogru'].mean():.1f})")
print(f"  ic_benzerlik_ort={d2_df['ic_benzerlik'].mean():.3f} | anahtar_eslesme={int(d2_df['anahtar_var'].sum())}/{int(d2_df['anahtar_top'].sum())}")
print(f"  besin_mae_ort={d2_df['besin_mae'].mean():.3f} | besin_eslesme={int(d2_df['besin_eslesme'].sum())}/{int(d2_df['besin_toplam'].sum())}")
print(f"  ortalama|delta|={d2_df['delta'].mean():.3f}, medyan={d2_df['delta'].median():.3f}, max={d2_df['delta'].max():.3f}")
print(f"  sinif_degistirme={int(d2_df['sinif_degisti'].sum())}/{len(d2)} (%{100*d2_df['sinif_degisti'].mean():.1f})")

cikti = {"deney1": d1, "deney2": d2,
         "deney1_ozet": {"n": int(n), "ortalama_delta": float(d1_df['delta'].mean()),
                         "medyan_delta": float(d1_df['delta'].median()), "max_delta": float(d1_df['delta'].max()),
                         "sinif_degisti": int(d1_df['sinif_degisti'].sum()), "sinif_degisti_yuzde": float(100*d1_df['sinif_degisti'].mean())},
         "deney2_ozet": {"n": int(len(d2)), "barkod_dogru": int(d2_df['barkod_dogru'].sum()),
                         "barkod_dogru_yuzde": float(100*d2_df['barkod_dogru'].mean()),
                         "ic_benzerlik_ort": float(d2_df['ic_benzerlik'].mean()),
                         "anahtar_var": int(d2_df['anahtar_var'].sum()), "anahtar_top": int(d2_df['anahtar_top'].sum()),
                         "besin_mae_ort": float(d2_df['besin_mae'].mean()),
                         "besin_eslesme": int(d2_df['besin_eslesme'].sum()), "besin_toplam": int(d2_df['besin_toplam'].sum()),
                         "ortalama_delta": float(d2_df['delta'].mean()), "medyan_delta": float(d2_df['delta'].median()),
                         "max_delta": float(d2_df['delta'].max()),
                         "sinif_degisti": int(d2_df['sinif_degisti'].sum()), "sinif_degisti_yuzde": float(100*d2_df['sinif_degisti'].mean())}}
(TEAM / "deney_sonuclari.json").write_text(json.dumps(cikti, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nKayit: _team/deney_sonuclari.json")
