import os
import sys
import time
import traceback
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
TEAM = Path(__file__).resolve().parent
DIDO = ROOT / "dido.png"
DEBUG = ROOT / "debug_outputs"
OUT = TEAM / "ham_cikti.txt"

sys.path.insert(0, str(ROOT))

import cv2
import easyocr
import numpy as np

REPORT = []


def sec(baslik):
    REPORT.append(f"\n{'='*90}\n{baslik}\n{'='*90}\n")


def paragraf(icerik):
    REPORT.append(icerik + "\n")


def komut_calistir(args):
    p = subprocess.run(args, capture_output=True, text=True)
    out = []
    out.append(f"Komut: {' '.join(args)}")
    out.append(f"Cikti kodu: {p.returncode}")
    if p.stdout:
        out.append("STDOUT:\n" + p.stdout)
    if p.stderr:
        out.append("STDERR:\n" + p.stderr)
    return "\n".join(out)


# ---------- 1. Ortam / import ----------
sec("1. ORTAM VE IMPORT KONTROLU")
paragraf("Calisma dizini: " + str(ROOT))
paragraf("Python: " + sys.executable)
for mod in ["cv2", "easyocr", "paddleocr"]:
    try:
        m = __import__(mod)
        paragraf(f"{mod}: IMPORT OK - {getattr(m, '__version__', 'versiyon yok')}")
    except Exception as e:
        paragraf(f"{mod}: IMPORT BASARISIZ")
        paragraf(traceback.format_exc())

# ---------- 2. EasyOCR (mevcut ocr_okuyucu.py) ----------
sec("2. EASYOCR (MEVCUT ocr_okuyucu.py) - dido.png")
try:
    from ocr_okuyucu import GidaKelimeOnarici, gorselden_analiz_et

    csv_yolu = ROOT / "tam_urun_oneri_havuzu.csv"
    onarici = GidaKelimeOnarici(csv_yolu, min_frekans=3)

    okuyucu = easyocr.Reader(["tr", "en"], gpu=False)

    t0 = time.perf_counter()
    sonuc = gorselden_analiz_et(str(DIDO), okuyucu, onarici)
    sure = time.perf_counter() - t0

    paragraf(f"Sure: {sure:.3f} sn")
    paragraf(f"Secilen asama: {sonuc.get('secilen_asama')}")
    paragraf(f"Barkod: {sonuc.get('barkod')}")
    paragraf(f"Besinler: {sonuc.get('besinler')}")
    paragraf(f"Tutarlilik uyarilari: {sonuc.get('tutarlilik_uyarilari')}")

    paragraf("\n--- HAM OKUMA (satirlar) ---")
    for s in sonuc.get("satirlar", []):
        paragraf(s)

    paragraf("\n--- SOZLUK SONRASI METIN (icindekiler) ---")
    paragraf(sonuc.get("icindekiler") or "(bos)")

    paragraf("\n--- DUZELTMELER ---")
    for eski, yeni in sonuc.get("duzeltmeler", []):
        paragraf(f"{eski} -> {yeni}")
    if not sonuc.get("duzeltmeler"):
        paragraf("(yok)")
except Exception as e:
    paragraf("EASYOCR PIPELINE HATASI:")
    paragraf(traceback.format_exc())

# ---------- 3. PaddleOCR (paddle_env) ----------
sec("3. PADDLEOCR (paddle_env) - dido.png (2 deneme)")
paddle_sonuc = None
for deneme in (1, 2):
    try:
        import paddleocr  # noqa: F401
        paragraf(f"Deneme {deneme}: paddleocr import OK")
        break
    except Exception as e:
        paragraf(f"Deneme {deneme}: paddleocr import BASARISIZ")
        paragraf(traceback.format_exc())
        paddle_sonuc = e

if paddle_sonuc is not None:
    paragraf("\nPaddleOCR calistirilmadi; tum denemeler basarisiz (traceback yukarida).")

# ---------- 4. Alternatif: ham / gri + buyutme ----------
sec("4. ALTERNATIF: HAM dido.png + GRI / BUYUTME (EasyOCR readtext direk)")
try:
    okuyucu = easyocr.Reader(["tr", "en"], gpu=False)
    from PIL import Image, ImageOps
    pil = Image.open(str(DIDO))
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    paragraf(f"Orijinal boyut: {img.shape}")
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    buyuk = cv2.resize(gri, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    for isim, g in [("ham (renk)", img), ("gri", gri), ("gri+2x buyuk", buyuk)]:
        t0 = time.perf_counter()
        sonuc_direk = okuyucu.readtext(g, detail=1)
        sure = time.perf_counter() - t0
        paragraf(f"\n--- {isim} (sure: {sure:.3f} sn) ---")
        for bbox, metin, guven in sonuc_direk:
            paragraf(f"[{guven:.2f}] {metin}")
except Exception as e:
    paragraf("ALTERNATIF OCR HATASI:")
    paragraf(traceback.format_exc())

# ---------- 5. debug_outputs liste ----------
sec("5. debug_outputs DOSYA LISTESI VE BOYUTLARI")
if DEBUG.exists():
    for f in sorted(DEBUG.iterdir()):
        try:
            paragraf(f"{f.name}  {f.stat().st_size} bayt")
        except Exception as e:
            paragraf(f"{f.name}  (boyut okunamadi: {e})")
else:
    paragraf("(klasor yok)")

OUT.write_text("".join(REPORT), encoding="utf-8")
print("Yazildi:", OUT)
