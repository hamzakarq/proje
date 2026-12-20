import os
import subprocess
import sys
import time
from pathlib import Path

PROJE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJE))

import cv2
import easyocr

import ocr_okuyucu as o
from ocr_okuyucu import GidaKelimeOnarici, gorselden_analiz_et, goruntuyu_isle_ve_adaylari_uret

IMAGE = PROJE / "dido.png"
CSV = PROJE / "tam_urun_oneri_havuzu.csv"
OUT = PROJE / "_team" / "ham_cikti_v2.txt"
DEBUG = PROJE / "debug_outputs"
VENV_PY = PROJE / ".." / ".venv" / "Scripts" / "python.exe"

OCR_AYARLARI = {
    "detail": 1,
    "paragraph": False,
    "mag_ratio": 1.5,
    "text_threshold": 0.45,
    "low_text": 0.25,
    "contrast_ths": 0.1,
    "adjust_contrast": 0.5,
}

rapor = []

def baslik(metin):
    rapor.append("\n" + "=" * 22 + " " + metin + " " + "=" * 22)

def blok(ad, deger):
    rapor.append(f"\n--- {ad} ---")
    rapor.append(str(deger))

# ---------------------------------------------------------------------------
# 1. paddle_env kontrolu
# ---------------------------------------------------------------------------
baslik("PADDLE_ENV KONTROLU")
pe_py = PROJE / "paddle_env" / "Scripts" / "python.exe"
rapor.append(f"paddle_env\\Scripts\\python.exe var mi: {pe_py.exists()}")
if pe_py.exists():
    p = subprocess.run([str(pe_py), "paddle_test.py", str(IMAGE)], capture_output=True, text=True, cwd=str(PROJE), timeout=300)
    rapor.append(f"paddle_test.py islem kodu: {p.returncode}")
    rapor.append("paddle_test.py stdout (ilk satir): " + ((p.stdout or "").strip().splitlines()[0] if p.stdout else "(bos)"))
    rapor.append("paddle_test.py stderr (ilk satir): " + ((p.stderr.splitlines()[0] if p.stderr else "(bos)")))
    # Tam, kisaltilmamis traceback icin paddle mantigini ayni executable ile try/except + format_exc olarak calistir.
    inline = (
        "import traceback, sys\n"
        "try:\n"
        "    from paddleocr import PaddleOCR\n"
        "    print('paddleocr import: OK')\n"
        "    try:\n"
        "        ocr = PaddleOCR(lang='tr', use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)\n"
        "        print('PaddleOCR(lang=tr): OK')\n"
        "    except Exception:\n"
        "        print('PaddleOCR(lang=tr) BASARISIZ (tam traceback asagiada):')\n"
        "        print(traceback.format_exc())\n"
        "except Exception:\n"
        "    print('paddleocr import BASARISIZ (tam traceback asagiada):')\n"
        "    print(traceback.format_exc())\n"
    )
    p3 = subprocess.run([str(pe_py), "-c", inline], capture_output=True, text=True, cwd=str(PROJE), timeout=180)
    rapor.append("paddle_env python -c (tam traceback, format_exc):")
    rapor.append((p3.stdout + p3.stderr).strip())
else:
    icerik = []
    for klasor in [PROJE / "paddle_env", PROJE / "paddle_env" / "Scripts"]:
        if klasor.exists():
            icerik.extend(sorted(p.name for p in klasor.iterdir()))
    rapor.append("paddle_env klasor icerigi: " + ", ".join(icerik))

# ---------------------------------------------------------------------------
# 2. app.py:17 kontrolu
# ---------------------------------------------------------------------------
baslik("APP.PY:17 (claude_okuyucu) KONTROLU")
kod = (
    "import app\n"
    "print('app_import: OK')\n"
    "print('claude_okuyucu_gorselden_analiz_et_claude: None' if app.gorselden_analiz_et_claude is None else 'yuklendi')\n"
)
p = subprocess.run([str(VENV_PY), "-c", kod], capture_output=True, text=True, cwd=str(PROJE), timeout=120)
rapor.append(f"app.py import islem kodu: {p.returncode}")
rapor.append((p.stdout + p.stderr).strip())

# ---------------------------------------------------------------------------
# 3. EasyOCR diller
# ---------------------------------------------------------------------------
baslik("EASYOCR DIL LISTESI")
okuyucu = easyocr.Reader(["tr", "en"], gpu=False)
rapor.append("Reader(['tr', 'en'], gpu=False)")
rapor.append("okuyucu.lang_list: " + str(getattr(okuyucu, "lang_list", None)))

# ---------------------------------------------------------------------------
# 4. Ana pipeline (guncellenen ocr_okuyucu + yeni GidaKelimeOnarici)
# ---------------------------------------------------------------------------
baslik("ANA PIPELINE - dido.png")
onarici = GidaKelimeOnarici(CSV, min_frekans=3)
t0 = time.perf_counter()
sonuc = gorselden_analiz_et(str(IMAGE), okuyucu, onarici)
sure = time.perf_counter() - t0
rapor.append(f"calisma_suresi_sn: {sure:.4f}")
rapor.append(f"secilen_asama: {sonuc['secilen_asama']}")
rapor.append(f"barkod: {sonuc['barkod']}")
blok("HAM SATIRLAR (birebir)", "\n".join(sonuc["satirlar"]))
blok("SOZLUK SONRASI ICINDEKILER", sonuc["icindekiler"])
blok("TUM DUZELTME CIFTLERI", str(sonuc["duzeltmeler"]))
blok("BESIN DEGERLERI", str(sonuc["besinler"]))
blok("TUTARLIK UYARILARI", str(sonuc["tutarlilik_uyarilari"]))

# ---------------------------------------------------------------------------
# 5. Karşılaştırma: gri + yeni GidaKelimeOnarici (tam genislik, bolsuz)
# ---------------------------------------------------------------------------
baslik("KARSILASTIRMA - GRI + YENI GidaKelimeOnarici")
rgb, adaylar = goruntuyu_isle_ve_adaylari_uret(str(IMAGE), debug_dizin=DEBUG)
gri = adaylar["0. Tam-Genlik-Gri"]
t0 = time.perf_counter()
sonuc_gri = okuyucu.readtext(gri, **OCR_AYARLARI)
sonuc_gri = o._kopyalari_ele(sonuc_gri)
sure_gri = time.perf_counter() - t0
satirlar_gri = o._kutulardan_satir_olustur(sonuc_gri)
icindekiler_gri_ham = o.icindekiler_ayikla(satirlar_gri, tam_metin_yedegi=True)
icindekiler_gri, duzeltmeler_gri = onarici.metni_onar(icindekiler_gri_ham)
besinler_gri = o.besin_degerlerini_ayikla(satirlar_gri)
uyarilar_gri = o.besin_tutarlilik_kontrolu(besinler_gri)
rapor.append(f"gri_calisma_suresi_sn (okuma+onarim): {sure_gri:.4f}")
blok("GRI HAM SATIRLAR", "\n".join(satirlar_gri))
blok("GRI SOZLUK SONRASI ICINDEKILER", icindekiler_gri)
blok("GRI DUZELTME CIFTLERI", str(duzeltmeler_gri))
blok("GRI BESIN DEGERLERI", str(besinler_gri))
blok("GRI TUTARLIK UYARILARI", str(uyarilar_gri))

# ---------------------------------------------------------------------------
# 6. debug_outputs dosya boyutlari
# ---------------------------------------------------------------------------
baslik("DEBUG_OUTPUTS DOSYA BOYUTLARI")
if DEBUG.exists():
    dosyalar = sorted(DEBUG.iterdir())
    if not dosyalar:
        rapor.append("(bos)")
    for dosya in dosyalar:
        rapor.append(f"{dosya.name}\t{dosya.stat().st_size} bytes")
else:
    rapor.append("(klasor yok)")

# ---------------------------------------------------------------------------
# 7. Sonraya git diff --stat
# ---------------------------------------------------------------------------
baslik("GIT DIFF --STAT")
p = subprocess.run(["git", "diff", "--stat"], capture_output=True, text=True, cwd=str(PROJE))
rapor.append(f"islem kodu: {p.returncode}")
rapor.append(p.stdout)
if p.stderr:
    rapor.append("stderr: " + p.stderr)

ICERIK = "\n".join(rapor) + "\n"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(ICERIK, encoding="utf-8")
print(f"Yazildi: {OUT} ({len(ICERIK)} karakter)")
