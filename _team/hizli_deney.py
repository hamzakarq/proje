import sys, os
sys.path.insert(0, os.getcwd())

import json, time, inspect, warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import torch
import ocr_okuyucu
import ozellik_cikarici

t0 = time.time()
use_gpu = torch.cuda.is_available()
print(f"GPU Durumu: {use_gpu} | Kart: {torch.cuda.get_device_name(0) if use_gpu else 'CPU'}")

risk_model = joblib.load("risk_modeli.joblib")
kat_model = joblib.load("kategori_modeli.joblib")

import easyocr
reader = easyocr.Reader(["tr", "en"], gpu=use_gpu)
for name in ("_READER", "READER", "reader"):
    if hasattr(ocr_okuyucu, name):
        setattr(ocr_okuyucu, name, reader)

sig_hazirla = inspect.signature(ozellik_cikarici.tek_urun_hazirla)
print("tek_urun_hazirla parametreleri:", list(sig_hazirla.parameters.keys()))

def build_X(urun_adi, marka, kategori, icindekiler_txt, besin_dict=None):
    besin = besin_dict or {}
    nutr = {
        "seker_100g": besin.get("seker_100g", np.nan),
        "doymus_yag_100g": besin.get("doymus_yag_100g", np.nan),
        "toplam_yag_100g": besin.get("toplam_yag_100g", besin.get("yag_100g", np.nan)),
        "karbonhidrat_100g": besin.get("karbonhidrat_100g", np.nan),
        "tuz_100g": besin.get("tuz_100g", np.nan),
        "sodyum_100g": besin.get("sodyum_100g", np.nan),
        "protein_100g": besin.get("protein_100g", np.nan),
        "lif_100g": besin.get("lif_100g", np.nan),
    }
    kwargs = {}
    for pname, param in sig_hazirla.parameters.items():
        if pname in ("urun_adi", "ad", "isim"):
            kwargs[pname] = urun_adi or ""
        elif pname == "marka":
            kwargs[pname] = marka or ""
        elif pname == "kategori":
            kwargs[pname] = kategori or "Bilinmiyor"
        elif pname == "icindekiler":
            kwargs[pname] = icindekiler_txt or ""
        elif pname in ("besin", "besin_dict", "besin_degerleri", "nutr"):
            kwargs[pname] = nutr
        elif pname in nutr:
            kwargs[pname] = nutr[pname]
        elif param.default is inspect._empty:
            kwargs[pname] = ""
    X = ozellik_cikarici.tek_urun_hazirla(**kwargs)
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame([X])
    return X

def predict_risk(icindekiler_txt, besin_dict=None, urun_adi="", marka="", kategori="Bilinmiyor"):
    X = build_X(urun_adi, marka, kategori, icindekiler_txt, besin_dict)
    if kategori == "Bilinmiyor":
        try:
            tahmini_kat = kat_model.predict(X)[0]
            X = build_X(urun_adi, marka, tahmini_kat, icindekiler_txt, besin_dict)
        except Exception:
            pass
    prob = float(risk_model.predict_proba(X)[0][1]) * 100.0
    return round(prob, 1)

def ocr_image(img_path):
    sig = inspect.signature(ocr_okuyucu.gorselden_analiz_et)
    kwargs = {"reader": reader} if "reader" in sig.parameters else {}
    res = ocr_okuyucu.gorselden_analiz_et(img_path, **kwargs)
    return res if isinstance(res, dict) else {"raw": str(res)}

# DENEY 1: IC_SET (15 CSV urunu)
with open("_team/ic_set.json", "r", encoding="utf-8") as f:
    ic_set = json.load(f)

ic_rows = []
for u in ic_set:
    p_tek = predict_risk(u["icindekiler"], None, u["urun_adi"], u.get("marka",""), u.get("kategori","Bilinmiyor"))
    p_cift = predict_risk(u["icindekiler"], u["besin_100g"], u["urun_adi"], u.get("marka",""), u.get("kategori","Bilinmiyor"))
    ic_rows.append((u["urun_adi"][:28], u["sinif"], u.get("tahmini_risk_yuzde"), p_tek, p_cift, round(p_cift - p_tek, 1)))

# DENEY 2: DIS_SET (15 dis Turk urunu x 2 gorsel = 30 PNG)
with open("eval_set_dis/ground_truth_dis.json", "r", encoding="utf-8") as f:
    dis_set = json.load(f)

dis_rows = []
ocr_cache = {}
barkod_ok = 0
for idx, u in enumerate(dis_set, 1):
    r1 = ocr_image(os.path.join("eval_set_dis", u["icindekiler_gorsel"]))
    r2 = ocr_image(os.path.join("eval_set_dis", u["besin_gorsel"]))
    ocr_cache[u["id"]] = {"icindekiler_ocr": r1, "besin_ocr": r2}

    ic_txt = r1.get("icindekiler") or r1.get("duzeltilmis_metin") or r1.get("ham_metin") or ""
    bc_ocr = str(r1.get("barkod") or r2.get("barkod") or "").strip()
    eslesti = (bc_ocr == str(u["barkod"]))
    if eslesti:
        barkod_ok += 1

    besin_ocr = {}
    for src in (r1, r2):
        b = src.get("besin_degerleri") or src.get("besin") or src
        if isinstance(b, dict):
            for k in ("seker_100g","doymus_yag_100g","yag_100g","toplam_yag_100g","karbonhidrat_100g","tuz_100g","protein_100g","lif_100g"):
                if b.get(k) is not None and besin_ocr.get(k) is None:
                    besin_ocr[k] = b[k]

    p_tek = predict_risk(ic_txt, None, u["urun_adi"])
    p_cift_ocr = predict_risk(ic_txt, besin_ocr, u["urun_adi"])
    p_temiz = predict_risk(u["expected_icindekiler"], u["expected_nutrition_100g"], u["urun_adi"])
    dis_rows.append((u["id"], u["urun_adi"][:26], u["sinif"], "EVET" if eslesti else f"HAYIR({bc_ocr or '-'})", len(besin_ocr), p_tek, p_cift_ocr, p_temiz))
    print(f"[{idx}/15] {u['id']} tamam ({round(time.time()-t0,1)} sn)")

with open("_team/dis_ocr_cache.json", "w", encoding="utf-8") as f:
    json.dump(ocr_cache, f, ensure_ascii=False, indent=2, default=str)

sure = round(time.time() - t0, 1)
out = [
    f"# SON DURUM RAPORU (Sure: {sure} sn | GPU: {use_gpu})",
    "",
    f"- **Dis Set Barkod Okuma:** {barkod_ok} / {len(dis_set)}",
    f"- **IC_SET Ortalama |Fark| (Besin Eklenince):** {np.mean([abs(x[5]) for x in ic_rows]):.1f} puan",
    f"- **DIS_SET Ortalama |Fark| (Tek vs Cift Gorsel OCR):** {np.mean([abs(x[6]-x[5]) for x in dis_rows]):.1f} puan",
    "",
    "## DENEY 1: IC_SET (CSV'den 15 Urun)",
    "| Urun | Gercek Sinif | CSV % | Sadece Icindekiler % | Icindekiler+Besin % | Fark |",
    "|---|---|---:|---:|---:|---:|",
] + [f"| {a} | {b} | {c} | {d} | {e} | {f:+.1f} |" for a,b,c,d,e,f in ic_rows] + [
    "",
    "## DENEY 2: DIS_SET (15 Gercek Turk Urunu x 2 Gorsel)",
    "| ID | Urun | Sinif | Barkod | Besin | Tek Gorsel % | Cift Gorsel OCR % | Temiz Veri % |",
    "|---|---|---|---|---:|---:|---:|---:|",
] + [f"| {a} | {b} | {c} | {d} | {e}/8 | {f} | {g} | {h} |" for a,b,c,d,e,f,g,h in dis_rows]

rapor = "\n".join(out)
with open("_team/SON_DURUM_RAPORU.md", "w", encoding="utf-8") as f:
    f.write(rapor)
print("\n" + rapor)
