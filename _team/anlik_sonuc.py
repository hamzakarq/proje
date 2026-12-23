import sys, os, json, time, inspect, warnings
sys.path.insert(0, os.getcwd())
warnings.filterwarnings("ignore")

import joblib, numpy as np, pandas as pd
import ozellik_cikarici

t0 = time.time()
risk_model = joblib.load("risk_modeli.joblib")
kat_model = joblib.load("kategori_modeli.joblib")
sig_hazirla = inspect.signature(ozellik_cikarici.tek_urun_hazirla)

def build_X(urun_adi, barkod, kategori, icindekiler_txt, besin_dict=None):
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
        if pname == "urun_adi": kwargs[pname] = urun_adi or ""
        elif pname == "icindekiler": kwargs[pname] = icindekiler_txt or ""
        elif pname == "kategori": kwargs[pname] = kategori or "Bilinmiyor"
        elif pname == "barkod": kwargs[pname] = str(barkod or "")
        elif pname in nutr: kwargs[pname] = nutr[pname]
        elif param.default is inspect._empty: kwargs[pname] = ""
    X = ozellik_cikarici.tek_urun_hazirla(**kwargs)
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame([X])

def predict_risk(icindekiler_txt, besin_dict=None, urun_adi="", barkod="", kategori="Bilinmiyor"):
    X = build_X(urun_adi, barkod, kategori, icindekiler_txt, besin_dict)
    if kategori == "Bilinmiyor":
        try:
            X = build_X(urun_adi, barkod, kat_model.predict(X)[0], icindekiler_txt, besin_dict)
        except Exception:
            pass
    return round(float(risk_model.predict_proba(X)[0][1]) * 100.0, 1)

with open("_team/ic_set.json", "r", encoding="utf-8") as f: ic_set = json.load(f)
with open("eval_set_dis/ground_truth_dis.json", "r", encoding="utf-8") as f: dis_set = json.load(f)

lines = [f"# HIZLI MODEL SONUCLARI ({round(time.time()-t0,2)} sn)", "",
         "## 1. IC_SET (CSV'den 15 Urun — Besin Yok vs Var)",
         "| Urun | Sinif | CSV % | Sadece Icindekiler % | Icindekiler+Besin % | Fark |",
         "|---|---|---:|---:|---:|---:|"]
for u in ic_set:
    p1 = predict_risk(u["icindekiler"], None, u["urun_adi"], u.get("barkod",""), u.get("kategori","Bilinmiyor"))
    p2 = predict_risk(u["icindekiler"], u["besin_100g"], u["urun_adi"], u.get("barkod",""), u.get("kategori","Bilinmiyor"))
    lines.append(f"| {u['urun_adi'][:28]} | {u['sinif']} | {u.get('tahmini_risk_yuzde')} | {p1} | {p2} | {p2-p1:+.1f} |")

lines += ["", "## 2. DIS_SET (15 Hic Gorulmemis Turk Urunu — Besin Yok vs Var)",
          "| ID | Urun | Gercek Sinif | Sadece Icindekiler % | Icindekiler+Besin % | Fark |",
          "|---|---|---|---:|---:|---:|"]
for u in dis_set:
    p1 = predict_risk(u["expected_icindekiler"], None, u["urun_adi"], u["barkod"])
    p2 = predict_risk(u["expected_icindekiler"], u["expected_nutrition_100g"], u["urun_adi"], u["barkod"])
    lines.append(f"| {u['id']} | {u['urun_adi'][:28]} | {u['sinif']} | {p1} | {p2} | {p2-p1:+.1f} |")

rapor = "\n".join(lines)
with open("_team/SON_DURUM_RAPORU.md", "w", encoding="utf-8") as f: f.write(rapor)
print(rapor)
