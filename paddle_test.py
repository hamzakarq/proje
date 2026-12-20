"""
PaddleOCR hızlı test betiği (Adım 1).
Kullanım:  python paddle_test.py dido.png
Çıktı: okunan satırlar + güven skorları, ayrıca kutuların çizildiği görsel 'paddle_cikti' klasörüne kaydedilir.
"""
import sys
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit("Kullanım: python paddle_test.py <fotograf_yolu>")

foto = Path(sys.argv[1])
if not foto.exists():
    sys.exit(f"Dosya bulunamadı: {foto}")

from paddleocr import PaddleOCR

ortak_ayarlar = dict(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

try:
    ocr = PaddleOCR(lang="tr", **ortak_ayarlar)
    print("Motor: PaddleOCR (lang=tr)")
except Exception as hata:
    print(f"lang='tr' kabul edilmedi ({hata}); dil belirtmeden deneniyor...")
    ocr = PaddleOCR(**ortak_ayarlar)
    print("Motor: PaddleOCR (varsayılan dil)")

sonuclar = ocr.predict(str(foto))

for sonuc in sonuclar:
    metinler = sonuc["rec_texts"]
    skorlar = sonuc["rec_scores"]
    print(f"\nToplam {len(metinler)} metin parçası okundu:\n")
    for metin, skor in zip(metinler, skorlar):
        print(f"[{skor:.2f}] {metin}")
    try:
        sonuc.save_to_img("paddle_cikti")
        print("\nKutuların çizildiği görsel 'paddle_cikti' klasörüne kaydedildi.")
    except Exception as hata:
        print(f"\n(Görsel kaydedilemedi: {hata})")