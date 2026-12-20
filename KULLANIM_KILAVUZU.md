# Sentetik Değerlendirme Seti & Ölçüm Aracı (`eval_set_paketi`)

Bu paket **göz kararı yerine sayısal metriklerle** OCR ve besin tablosu ayrıştırma hattını test etmek için hazırlandı.

> **Önemli not:** Bu 12 görsel sentetiktir (`synthetic: true`). Kod hatalarını, hız/çiftleme regresyonlarını, `100 g` vs `porsiyon (30 g)` tuzağını, `Sodyum (mg)` vs `Tuz (g)` birim ayrımını, `None` yerine `0` uydurma hatasını ve geçerli EAN-13 barkod okumasını yakalar. **Nihai saha doğrulaması için** mutfaktaki paketlerden 8–10 gerçek telefon fotoğrafı çekip `eval_set/` içine atmanız ve `ground_truth.json` dosyasına `"synthetic": false` olarak eklemeniz gerekir.

## 1. Kurulum
Bu zip içeriğini doğrudan `C:\Users\Asus\OneDrive\Masaüstü\makine\` klasörüne çıkarın:
- `makine\eval_set\` (12 test görseli + `ground_truth.json`)
- `makine\eval_ocr.py` (sayısal ölçüm scripti)

## 2. Çalıştırma
PowerShell'de `makine` klasöründeyken:
```powershell
# Sadece mevcut ocr_okuyucu.py boru hattını ölçer:
C:\Users\Asus\OneDrive\Masaüstü\.venv\Scripts\python.exe eval_ocr.py

# Mevcut boru hattını ham gri EasyOCR ile yan yana kıyaslar:
C:\Users\Asus\OneDrive\Masaüstü\.venv\Scripts\python.exe eval_ocr.py --compare-raw-gray
```
Çıktılar `_team/` içine kaydedilir:
- `eval_ocr_okuyucu.csv` / `.json` / `_rapor.md`
- `eval_ham_gri.csv` / `.json` / `_rapor.md` (`--compare-raw-gray` verilirse)

## 3. Gerçek Fotoğraf Ekleme (Sonraki Adım)
Gerçek paket fotoğraflarını `eval_set/` içine atıp `ground_truth.json` içindeki `samples` listesine `"synthetic": false` olarak ekleyin. `eval_ocr.py`, raporda **Sentetik** ve **Gerçek Fotoğraflar** skorlarını otomatik olarak ayrı satırlarda raporlar (`--only-real` bayrağıyla sadece gerçekleri de koşturabilirsiniz).

## 4. Görsel Envanteri (12 adet)
- **S01** `01_tr_icindekiler_temiz.png` — Temiz Türkçe içindekiler taban çizgisi
- **S02** `02_tr_en_ikidil_yatay.png` — Geniş TR+EN iki dilli etiket (Dido benzeri oran, uzun emülgatör adları)
- **S03** `03_parlak_yansima_golge.png` — Parlak ambalaj yansıması + çapraz gölge
- **S04** `04_perspektif_egik.png` — Perspektif eğim + -4.5° dönüklük
- **S05** `05_bulanik_gurultulu.jpg` — Bulanıklık + gürültü + düşük kaliteli JPEG sıkıştırma
- **S06** `06_koyu_arka_plan_ters.png` — Koyu kahverengi arka planda açık renk yazı (ters polarite)
- **S07** `07_besin_100g_temiz.png` — Temiz 100 g besin tablosu (sodyum yok -> `None` kalmalı)
- **S08** `08_besin_100g_vs_porsiyon.png` — Kritik tuzak: `100 g` + `1 Porsiyon (30 g)` + `%RA*` yan yana
- **S09** `09_besin_sodyum_egik.png` — Eğik tablo, `Tuz (g)` yerine `Sodyum (mg): 480`
- **S10** `10_barkod_ean13_temiz.png` — Matematiksel olarak geçerli GS1 EAN-13 (`8690504012344`)
- **S11** `11_barkod_ean13_acili_parlak.jpg` — Açılı + perspektifli + parlamalı geçerli EAN-13 (`8690632098760`)
- **S12** `12_sadece_icindekiler_ekodlu.png` — Küçük punto E-kodu yoğun (E471, E322, E476, E330, E621, E202, E102, E129), besin tablosu yok (`None` -> `0` uydurma testi)
