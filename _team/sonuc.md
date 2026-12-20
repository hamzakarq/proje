# OCR Karsilastirma Sonucu (dido.png)

## Ortam
- Calisma dizini: C:\Users\Asus\OneDrive\Masaüstü\makine
- Python: C:\Users\Asus\OneDrive\Masaüstü\.venv\Scripts\python.exe
- cv2: 5.1.0 (OK)
- easyocr: 1.7.2 (OK)
- paddleocr: KURULU DEGIL (ModuleNotFoundError, 2 deneme -> traceback ham_cikti.txt'te)
- paddle_env\Scripts\python.exe: yol mevcut degil

## 1. Mevcut ocr_okuyucu.py (EasyOCR) - tam pipeline
- Sure: 96.110 sn
- Secilen asama: 2. LAB-CLAHE Kontrast & Polarite + Satir Bolutlemeli OCR
- Barkod: None
- Besin degerleri: tumu None (besin tablosu basligi bulunamadi / yetersiz)
- Tutarlilik uyarilari: yok

Ham okuma (satirlar):
```
=
T; 5-+
ala (2057) ve Sutlü Çikolata {930) Kaplama; lamah ; Bitter-Cikolata Kakaolu ve Fındık K lar (palm , tam hidrojenize palm) , buğday unu; k unu, kakao kitlesi , fındık püresi (%/3,4), yağı a ),yağı azaltılmış kakao tozu (%02,3) , nişasta; yağ sta, yağsız süttozu , bitter çikobsa ir) (%0,9) emülgatörler (amonyum fosfatitler; asitler, sova lesitini , poligliserol polirisinoleat) noleat) , tuz, aroma vericiler;yumurta akı tozu. & 1 tozu . Eser miktarda yerishgı Vl vveler içerebilir . Domuz kaynaklı hiçbir bilesen iC Jilesen icermezEN White Chocolate (879) and 9) and Milk Chocolate (309| Coated Waler wi Jaler with Dark Chocolate; Coco: eam (28%), Ingredients: Sugar; whole milk pOY nilk powder; cocoa butter; vegetable fats (palm; (palm, fully hydrogenated palm) , wheat flour; Co flour, cocoa mass, hazelnul pure iced cocoa powder (2,396) , starch , skimmed M nmedmilk powder, dark chocolate (contains n ntains milk and sov) (0906)   emulsifiers(amm S (ammonium phosphatides s7 S, egg white powder: May contain   traces ( traces   of peanut and nuts   Does not conta
```

Sozluk sonrasi metin (icindekiler):
```
= T; 5-+ ala (2057) ve Sütlü Çikolata {930) Kaplama; lamah ; Bitter-Cikolata Kakaolu ve Fındık K lar (palm , tam hidrojenize palm) , buğday unu; k unu, kakao kitlesi , fındık püresi (%/3,4), yağı a ),yağı azaltılmış kakao tozu (%02,3) , nişasta; yağ sta, yağsız süttozu , bitter çikobsa ir) (%0,9) emülgatörler (amonyum fosfatitler; asitler, sova lesitini , poligliserol polirisinoleat) noleat) , tuz, aroma vericiler;yumurta akı tozu. & 1 tozu . Eser miktarda yerishgı Vl vveler içerebilir
```

Duzeltmeler (GidaKelimeOnarici): Sutlü->Sütlü, Çikolala->Çikolata, Kaplamah->Kaplama, Cikolatah->Cikolata, Kakaol->Kakaolu, Findıkh->Fındık, vunu->unu, emülgatorler->emülgatörler, fatitler->asitler, icerebilir->içerebilir

## 2. PaddleOCR (paddle_env)
- Sonuc: CALISMADI
- Neden: `paddleocr` modulu yuklenemedi (ModuleNotFoundError). `paddle_env\Scripts\python.exe` yolu da yok.
- 2 deneme yapildi, her iki denemede de ayni import hatasi alindi. Tam traceback `_team/ham_cikti.txt` (bolum 3)'te yazildi.

## 3. Alternatif: ham dido.png + gri / 2x buyutme (EasyOCR readtext direk)
Orijinal boyut: (307, 1317, 3)

| Versiyon | Sure | Onemli gozumler |
|---|---|---|
| ham (renk) | 5.178 sn | Ingredients parca okundu, gozlem seviyesinde karmasa |
| gri | 5.002 sn | Biraz daha net; "lecithin", "flavourings", "salt", "egg white powder" ayrildi |
| gri + 2x buyuk | 10.867 sn | En dusuk guvenli ciktilar, kelime parcalari (R, 49)) cikti; buyutme fayda saglamadi |

Ornek alternatif satir (gri): "Ingredients: Sugar, whole milk powder, cocoa butter; vegetable fats (palm; fully hydrogenated palm), wheat flour; cocoa mass, hazelnut pure (3,49) , fat reduced cocoa' powder (2,306) starch, skimmed milk powder ; dark chocolate (contains milk and soy) ..."

## 4. debug_outputs dosya listesi ve boyutlari
| Dosya | Boyut |
|---|---|
| dido_00_orijinal_rgb.png | 3.86 MB |
| dido_01_1._Orijinal___Keskinle_tirme.png | 4.04 MB |
| dido_02_2._LAB-CLAHE_Kontrast___Polarite.png | 1.55 MB |
| dido_03_3._Adaptif_Siyah-Beyaz_E_ikleme.png | 0.18 MB |
| dido_04_4._En_Kontrastl__Renk_Kanal_.png | 1.39 MB |

## Sonuc / Oneri
- Tek calisma durumu: mevcut EasyOCR (ocr_okuyucu.py) tek calismayan OCR motorudur (~96 sn, sozluk onarimli cikti uretilmis).
- PaddleOCR ortaminda yok; calistirilamadi.
- Alternatif ham/gri/buyukle direk EasyOCR readtext cok daha hizli (5-11 sn) ama sozluk onarimi ve satir-boyunlama yoktur; best-effort kullanilabilir.
- Tum birebir rapor: `_team/ham_cikti.txt`.
