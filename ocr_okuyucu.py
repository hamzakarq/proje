from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import os
import re
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


def _tr_lower(metin: str) -> str:
    """Türkçe uyumlu küçük harf: 'İ'->'i', 'I'->'ı' (Python lower() 'İ'yi bozar)."""
    return str(metin).replace("İ", "i").replace("I", "ı").lower()


def _tr_buyuk_ilk(kelime: str) -> str:
    if not kelime:
        return kelime
    ilk = {"i": "İ", "ı": "I"}.get(kelime[0], kelime[0].upper())
    return ilk + kelime[1:]


class GidaKelimeOnarici:
    """
    1.332 Türk gıda ürününün metinlerinden frekans filtreli gıda terimleri sözlüğü çıkarır.
    Tekil yazım hatalarını eler, yalnızca yüksek benzerlikli bozuk OCR kelimelerini onarır.
    """

    def __init__(self, havuz_csv_yolu: Path, min_frekans: int = 3):
        self.sozluk: Dict[str, int] = {}
        self._sozlugu_olustur(havuz_csv_yolu, min_frekans)

    def _sozlugu_olustur(self, havuz_csv_yolu: Path, min_frekans: int):
        sayac = Counter()
        if havuz_csv_yolu.exists():
            df = pd.read_csv(havuz_csv_yolu, usecols=lambda c: c in ["urun_adi", "icindekiler"])
            for sutun in ["urun_adi", "icindekiler"]:
                if sutun in df.columns:
                    for metin in df[sutun].dropna().astype(str):
                        kelimeler = re.findall(r"[a-zçğıöşü]{3,}", _tr_lower(metin))
                        sayac.update(kelimeler)

        self.sozluk = {k: v for k, v in sayac.items() if v >= min_frekans}

        temel_terimler = [
            "içindekiler", "karbonhidrat", "doymuş", "protein", "sodyum",
            "lif", "enerji", "alerjen", "eser", "miktarda", "içerebilir",
            "süttozu", "emülgatör", "emülgatörler", "lesitini", "poligliserol",
            "polirisinoleat", "fosfatitler", "amonyum", "hidrojenize", "nişasta",
            "glikoz", "glukoz", "fruktoz", "aroma", "vericiler", "çikolata",
            "çikolatalı", "kakaolu", "fındıklı", "kremalı", "gofret", "kaplamalı",
            "püresi", "azaltılmış", "yağsız", "yağlı", "yerfıstığı", "kabuklu", "meyveler"
        ]
        for terim in temel_terimler:
            self.sozluk[terim] = max(self.sozluk.get(terim, 0), 10)

    @staticmethod
    def _ocr_karakter_duzelt(kelime: str) -> str:
        k = _tr_lower(kelime)
        k = k.replace("ii", "ü").replace("rn", "m").replace("vv", "w")
        cevir = str.maketrans({"0": "o", "1": "ı", "5": "s", "6": "ö", "8": "b"})
        return k.translate(cevir)

    @staticmethod
    def _turkce_sadelestir(kelime: str) -> str:
        cevir = str.maketrans("çğıöşü", "cgiosu")
        return _tr_lower(kelime).translate(cevir)

    @staticmethod
    def _yuzde_bozulmasi_temizle(jeton: str) -> str:
        temiz = re.sub(r"%\s*[^\w\s]\s*(\d{1,3})", r"%\1", jeton)
        temiz = re.sub(r"[\(\{\[]\s*(\d{1,6})\s*[\)\}\]]", r"\1", temiz)
        return temiz

    def kelime_tahmin_et(self, ham_kelime: str) -> str:
        temiz = _tr_lower(ham_kelime)
        if len(temiz) < 4 or temiz in self.sozluk:
            return ham_kelime

        aday_norm = self._ocr_karakter_duzelt(temiz)
        if aday_norm in self.sozluk:
            return aday_norm if ham_kelime.islower() else _tr_buyuk_ilk(aday_norm)

        en_iyi_kelime = None
        en_yuksek_skor = 0.0
        temiz_sade = self._turkce_sadelestir(aday_norm)

        for sozluk_kelimesi, frekans in self.sozluk.items():
            if frekans < 4 or abs(len(sozluk_kelimesi) - len(aday_norm)) > 2:
                continue
            if not aday_norm or self._turkce_sadelestir(sozluk_kelimesi)[0] != self._turkce_sadelestir(aday_norm)[0]:
                continue
            ham_benzerlik = SequenceMatcher(None, aday_norm, sozluk_kelimesi).ratio()
            sade_benzerlik = SequenceMatcher(None, temiz_sade, self._turkce_sadelestir(sozluk_kelimesi)).ratio()
            skor = max(ham_benzerlik, sade_benzerlik * 0.96)

            on_ek = os.path.commonprefix([temiz_sade, self._turkce_sadelestir(sozluk_kelimesi)])
            if len(on_ek) >= len(aday_norm) - 1 and len(sozluk_kelimesi) > len(aday_norm):
                skor = max(skor, 0.96)

            fark = abs(len(sozluk_kelimesi) - len(aday_norm))
            esik = {0: 0.74, 1: 0.80, 2: 0.90}.get(fark, 1.0)

            if skor >= esik and skor > en_yuksek_skor:
                en_yuksek_skor = skor
                en_iyi_kelime = sozluk_kelimesi

        if en_iyi_kelime:
            return en_iyi_kelime if ham_kelime.islower() else _tr_buyuk_ilk(en_iyi_kelime)

        return ham_kelime

    def metni_onar(self, metin: str) -> Tuple[str, List[Tuple[str, str]]]:
        duzeltmeler: List[Tuple[str, str]] = []

        def degistir(eslesme):
            orijinal = eslesme.group(0)
            temizlenen = self._yuzde_bozulmasi_temizle(orijinal)
            if temizlenen != orijinal:
                duzeltmeler.append((orijinal, temizlenen))
                return temizlenen
            rakam_sayisi = sum(c.isdigit() for c in orijinal)
            if rakam_sayisi * 2 >= len(orijinal) or re.fullmatch(r"[eE]\d{3,4}[a-zA-Z]?", orijinal):
                return orijinal
            yeni = self.kelime_tahmin_et(orijinal)
            if _tr_lower(yeni) != _tr_lower(orijinal):
                duzeltmeler.append((orijinal, yeni))
            return yeni

        onarilmis_metin = re.sub(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]{4,}", degistir, metin)

        onceki = onarilmis_metin
        onarilmis_metin = re.sub(r"%\s*[^\w\s]\s*(\d{1,3})", r"%\1", onarilmis_metin)
        onarilmis_metin = re.sub(r"[\(\{\[]\s*(\d{1,6})\s*[\)\}\]]", r"\1", onarilmis_metin)
        if onarilmis_metin != onceki:
            duzeltmeler.append((onceki, onarilmis_metin))
        return onarilmis_metin, duzeltmeler


def gorselden_barkod_oku(rgb_img: np.ndarray) -> Optional[str]:
    try:
        dedektor = cv2.barcode.BarcodeDetector()
    except Exception:
        return None

    gri = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    for aday in [rgb_img, gri]:
        try:
            sonuc = dedektor.detectAndDecode(aday)
            if len(sonuc) == 4:
                ok, decoded_info, _, _ = sonuc
            else:
                decoded_info, _, _ = sonuc
                ok = bool(decoded_info)

            if ok and decoded_info:
                for kod in decoded_info:
                    temiz_kod = re.sub(r"\D", "", str(kod))
                    if len(temiz_kod) >= 8:
                        return temiz_kod
        except Exception:
            continue
    return None


def _gorsel_dosya_adi(kaynak) -> str:
    """Kaynaktan (dosya yolu ya da dosya nesnesi) güvenli bir temel dosya adı üretir."""
    ad = None
    try:
        ad = getattr(kaynak, "name", None)
    except Exception:
        ad = None
    if not ad:
        ad = str(kaynak)
    ad = Path(str(ad)).stem
    return re.sub(r"[^A-Za-z0-9._-]", "_", ad) or "goruntu"


def _debug_gorsel_yaz(dizin: Path, dosya_adi: str, img: np.ndarray) -> None:
    """Tek bir işleme aşama görüntüsünü PNG olarak yazar."""
    try:
        hedef = dizin / f"{dosya_adi}.png"
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(hedef), img)
    except Exception:
        pass


def _debug_gorselleri_kaydet(
    dizin: Path, temel_ad: str, rgb: np.ndarray, adaylar: Dict[str, np.ndarray]
) -> None:
    """İşleme aşamalarındaki aday görselleri debug_outputs/ klasörüne yazar."""
    try:
        dizin.mkdir(parents=True, exist_ok=True)
    except Exception:
        return
    _debug_gorsel_yaz(dizin, f"{temel_ad}_00_orijinal_rgb", rgb)
    for sira, (adi, img) in enumerate(adaylar.items(), start=1):
        temiz_adi = re.sub(r"[^A-Za-z0-9._-]", "_", adi)
        _debug_gorsel_yaz(dizin, f"{temel_ad}_{sira:02d}_{temiz_adi}", img)


def goruntuyu_isle_ve_adaylari_uret(
    goruntu_kaynagi, debug_dizin: Optional[Path] = None
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    pil_img = Image.open(goruntu_kaynagi)
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    rgb = np.array(pil_img)

    boy, en = rgb.shape[:2]

    # AŞAMA 1: Keskinleştirilmiş Orijinal
    bulanik_rgb = cv2.GaussianBlur(rgb, (0, 0), 1.5)
    asama1_keskin = cv2.addWeighted(rgb, 1.5, bulanik_rgb, -0.5, 0)

    # AŞAMA 2: LAB Parlaklık Kanalı + Bilateral Filtre + Polarite Düzeltme + CLAHE
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_kanali, _, _ = cv2.split(lab)
    yumusak_l = cv2.bilateralFilter(l_kanali, d=5, sigmaColor=50, sigmaSpace=50)

    koyu_zemin = float(np.mean(yumusak_l)) < 130.0
    polarite_l = cv2.bitwise_not(yumusak_l) if koyu_zemin else yumusak_l

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    clahe_l = clahe.apply(polarite_l)
    bulanik_l = cv2.GaussianBlur(clahe_l, (0, 0), 1.8)
    asama2_clahe = cv2.addWeighted(clahe_l, 1.6, bulanik_l, -0.6, 0)

    # AŞAMA 3: Yumuşatılmış Otsu/Adaptif İkili Görüntü (Gürültü azaltılmış)
    bulanik_ikili = cv2.GaussianBlur(clahe_l, (5, 5), 0)
    asama3_ikili = cv2.adaptiveThreshold(
        bulanik_ikili, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 15
    )

    # AŞAMA 4: En kontrastlı renk kanalı (kırmızı/renkli zemindeki beyaz yazı için G/B kanalı çok netleşir)
    en_iyi_kanal = max(cv2.split(rgb), key=lambda k: float(np.std(k)))
    kanal = cv2.GaussianBlur(en_iyi_kanal, (0, 0), 0.8)
    if float(np.mean(kanal)) < 130.0:
        kanal = cv2.bitwise_not(kanal)
    kanal_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(kanal)
    kanal_bulanik = cv2.GaussianBlur(kanal_clahe, (0, 0), 1.5)
    asama4_kanal = cv2.addWeighted(kanal_clahe, 1.5, kanal_bulanik, -0.5, 0)

    adaylar = {
        "0. Tam-Genlik-Gri": cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
        "1. Orijinal + Keskinleştirme": asama1_keskin,
        "2. LAB-CLAHE Kontrast & Polarite": asama2_clahe,
        "3. Adaptif Siyah-Beyaz Eşikleme": asama3_ikili,
        "4. En Kontrastlı Renk Kanalı": asama4_kanal
    }

    if debug_dizin is not None:
        _debug_gorselleri_kaydet(
            debug_dizin, _gorsel_dosya_adi(goruntu_kaynagi), rgb, adaylar
        )

    return rgb, adaylar


def _kutulardan_satir_olustur(sonuclar) -> List[str]:
    kutular = []
    for bbox, metin, guven in sonuclar:
        if guven < 0.12 or not str(metin).strip():
            continue
        ys = [nokta[1] for nokta in bbox]
        xs = [nokta[0] for nokta in bbox]
        kutular.append({
            "y_merkez": sum(ys) / 4.0,
            "x_sol": min(xs),
            "yukseklik": max(ys) - min(ys),
            "metin": str(metin).strip()
        })

    if not kutular:
        return []

    # Tolerans, görüntüdeki gerçek yazı boyutuna göre ayarlanır (küçük yazıda bitişik satırlar karışmasın)
    medyan_yukseklik = float(np.median([k["yukseklik"] for k in kutular]))
    tolerans = max(4.0, medyan_yukseklik * 0.5)

    kutular.sort(key=lambda k: k["y_merkez"])
    satir_gruplari = []

    for kutu in kutular:
        en_yakin, en_kucuk_fark = None, None
        for grup in satir_gruplari:
            referans_y = float(np.mean([g["y_merkez"] for g in grup]))
            fark = abs(kutu["y_merkez"] - referans_y)
            if fark <= tolerans and (en_kucuk_fark is None or fark < en_kucuk_fark):
                en_yakin, en_kucuk_fark = grup, fark
        if en_yakin is not None:
            en_yakin.append(kutu)
        else:
            satir_gruplari.append([kutu])

    satirlar = []
    for grup in satir_gruplari:
        grup.sort(key=lambda k: k["x_sol"])
        satirlar.append(" ".join(k["metin"] for k in grup))
    return satirlar


def _gecis_puani(sonuclar, kelime_onarici: Optional[GidaKelimeOnarici] = None) -> float:
    """
    Çöp/parlama karakter uzunluğunu değil; Türkçe gıda sözlüğünde eşleşen
    gerçek kelime sayısını ve yüksek güven skorunu ödüllendirir.
    """
    tr_harfler = set("çğıöşüÇĞİÖŞÜ")
    ingilizce_ipucu = {"ingredients", "sugar", "milk", "powder", "cocoa", "butter", "flour", "traces", "contains"}
    toplam = 0.0

    for _, metin, guven in sonuclar:
        if guven < 0.12:
            continue
        temiz = str(metin).strip()
        kelimeler = re.findall(r"[a-zçğıöşü]{3,}", _tr_lower(temiz))
        if not kelimeler:
            continue

        tr_karakter_sayisi = sum(1 for c in temiz if c in tr_harfler)
        sozluk_eslesmesi = 0
        ingilizce_eslesmesi = 0

        for k in kelimeler:
            if kelime_onarici is not None and k in kelime_onarici.sozluk:
                sozluk_eslesmesi += 1
            elif k in ingilizce_ipucu:
                ingilizce_eslesmesi += 1

        # Türkçe sözlük kelimelerine yüksek puan, anlamsız parçalara düşük puan
        toplam += (sozluk_eslesmesi * 12.0 * float(guven)) + (tr_karakter_sayisi * 2.5 * float(guven)) + (ingilizce_eslesmesi * 2.0 * float(guven))

    return toplam


def _satirdan_gramaj_cek(metin: str) -> Optional[float]:
    temiz = metin.replace("100 g", " ").replace("100g", " ").replace("100 ml", " ").replace("100ml", " ")
    temiz = re.sub(r"%\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*%", " ", temiz)

    if re.search(r"<\s*0[.,]\d+", temiz):
        return 0.1

    eslesmeler = re.findall(r"\b(\d{1,2}(?:[.,]\d{1,2})?|100(?:[.,]0+)?)\b", temiz)
    for ham_sayi in eslesmeler:
        try:
            deger = float(ham_sayi.replace(",", "."))
            if 0.0 <= deger <= 100.0:
                return round(deger, 2)
        except ValueError:
            continue
    return None


def besin_degerlerini_ayikla(satirlar: List[str]) -> Dict[str, Optional[float]]:
    """
    Yalnızca görselde gerçek bir Besin Değerleri tablosu varsa sayıları çeker;
    İçindekiler paragrafındaki 'şeker' kelimesinden yanlışlıkla sayı almaz.
    """
    sonuc = {
        "seker_100g": None,
        "doymus_yag_100g": None,
        "toplam_yag_100g": None,
        "karbonhidrat_100g": None,
        "tuz_100g": None,
        "sodyum_100g": None,
        "protein_100g": None,
        "lif_100g": None
    }

    # Tablonun başladığı satırı bul: içindekiler paragrafındaki sayıların yanlış okunmasını önler
    guclu_baslik = re.compile(r"besin\s*(?:değer|deger|öğe|oge)|enerji|energy|\bkj\b|kcal")
    baslangic = next((i for i, s_ in enumerate(satirlar) if guclu_baslik.search(_tr_lower(s_))), None)
    baslik_var = baslangic is not None
    if baslangic is None:
        baslangic = 0

    desenler = [
        ("doymus_yag_100g", r"(?:doymuş\s*yağ|doymus\s*yag|doymuş|doymus)"),
        ("toplam_yag_100g", r"(?:toplam\s*yağ|toplam\s*yag|\byağ\b|\byag\b)"),
        ("karbonhidrat_100g", r"(?:karbonhidrat|karbonhıdrat)"),
        ("seker_100g", r"(?:şekerler|şeker|sekerler|seker)"),
        ("protein_100g", r"(?:protein)"),
        ("lif_100g", r"(?:diyet\s*lifi|besin\s*lifi|\blif\b)"),
        ("tuz_100g", r"(?:\btuz\b)"),
        ("sodyum_100g", r"(?:sodyum|sodium)")
    ]

    # Satırlar tek bloğa birleşmişse etiket bazlı parçalara böl
    parcalar = []
    for s in satirlar[baslangic:]:
        s_alt = _tr_lower(s)
        if "içindekiler" in s_alt or "icindekiler" in s_alt:
            continue
        # Ondalık virgülleri (32,0) temizleyip gerçek liste virgülünü say
        virgul_say = re.sub(r"\d,\d", "", s_alt).count(",")
        if virgul_say >= 3 and not baslik_var:
            continue
        bolunmus = re.split(
            r"(?=(?:doymuş\s*yağ|doymus\s*yag|toplam\s*yağ|toplam\s*yag|\byağ\b|\byag\b|karbonhidrat|şekerler|şeker|sekerler|seker|protein|diyet\s*lifi|besin\s*lifi|\blif\b|\btuz\b|sodyum|sodium))",
            s,
            flags=re.IGNORECASE
        )
        parcalar.extend([b.strip() for b in bolunmus if b.strip()])

    for i, satir in enumerate(parcalar):
        alt_satir = _tr_lower(satir)
        pencere = satir + (" " + parcalar[i + 1] if i + 1 < len(parcalar) else "")

        for alan, desen in desenler:
            if sonuc[alan] is not None:
                continue
            if alan == "toplam_yag_100g" and re.match(r"^\s*(?:doymuş|doymus)", alt_satir):
                continue

            eslesme = re.search(desen, alt_satir)
            if eslesme:
                deger = _satirdan_gramaj_cek(pencere[eslesme.end():])
                if deger is not None:
                    sonuc[alan] = deger

    # Başlık yoksa en az 3 farklı besin öğesi okunmadıysa bu bir besin tablosu değildir
    if not baslik_var and sum(v is not None for v in sonuc.values()) < 3:
        return {k: None for k in sonuc}

    return sonuc


def besin_tutarlilik_kontrolu(besinler: Dict[str, Optional[float]]) -> List[str]:
    uyarilar = []
    seker = besinler.get("seker_100g")
    karb = besinler.get("karbonhidrat_100g")
    doymus = besinler.get("doymus_yag_100g")
    yag = besinler.get("toplam_yag_100g")
    protein = besinler.get("protein_100g")
    lif = besinler.get("lif_100g")
    tuz = besinler.get("tuz_100g")

    if seker is not None and karb is not None and karb > 0 and seker > karb + 0.5:
        uyarilar.append(
            f"Şeker ({seker}g), Toplam Karbonhidrat ({karb}g) değerinden büyük okundu. "
            "OCR virgülü atlamış olabilir, lütfen kontrol edin."
        )

    if doymus is not None and yag is not None and yag > 0 and doymus > yag + 0.5:
        uyarilar.append(
            f"Doymuş Yağ ({doymus}g), Toplam Yağ ({yag}g) değerinden büyük okundu. Lütfen değerleri kontrol edin."
        )

    makro_toplam = sum(v for v in [yag, karb, protein, lif] if v is not None)
    if makro_toplam > 105.0:
        uyarilar.append(
            f"100g üründe besin öğeleri toplamı {makro_toplam:.1f}g çıktı (100g'ı aşamaz). Ondalık hatası olabilir."
        )

    if tuz is not None and tuz > 15.0:
        uyarilar.append(f"Tuz oranı ({tuz}g) olağandışı yüksek okundu, ondalık işaretini doğrulayın.")

    return uyarilar


def icindekiler_ayikla(satirlar: List[str], tam_metin_yedegi: bool = True) -> str:
    if not satirlar:
        return ""

    ham_metin = "\n".join(satirlar)
    birlesik = re.sub(r"-\s*\n\s*", "", ham_metin)
    birlesik = re.sub(r"\s+", " ", birlesik).strip()

    baslangic = re.search(r"(?:içindekiler|icindekiler|İÇİNDEKİLER)\s*:?\s*", birlesik, re.IGNORECASE)
    if baslangic:
        metin = birlesik[baslangic.end():]
    else:
        tr_etiket = re.search(r"\bTR\b\s*", birlesik)
        if tr_etiket:
            metin = birlesik[tr_etiket.end():]
        elif tam_metin_yedegi:
            metin = birlesik
        else:
            return ""

    # 'EN' ikonu OCR tarafından atlanırsa bile İngilizce bölümü yakalayıp kes
    yabanci_duraklar = [
        r"\bEN\b\s+[A-Za-z]",
        r"\bingredients\s*:",
        r"\bcoated\s+wafer\b",
        r"\bcoated\s+water\b",
        r"\bwhite\s+chocolate\b",
        r"\bmilk\s+chocolate\b",
        r"\bwith\s+dark\s+chocolate\b",
        r"\bsugar\s*,\s*whole\s+milk\b",
        r"\bwhole\s+milk\s+powder\b",
        r"\bcocoa\s+butter\b",
        r"\bvegetable\s+fats\b",
        r"\bwheat\s+flour\b",
        r"\bmay\s+contain\s+traces\b",
        r"\bdoes\s+not\s+contain\b"
    ]
    for durak in yabanci_duraklar:
        kesim = re.search(durak, metin, re.IGNORECASE)
        if kesim and kesim.start() > 10:
            metin = metin[:kesim.start()]

    ingilizce_kelimeler = {
        "and", "with", "the", "of", "chocolate", "coated", "wafer", "water", "milk", "white",
        "sugar", "cocoa", "butter", "flour", "contain", "contains", "may", "traces", "powder",
        "fat", "fats", "vegetable", "whole", "skimmed", "hazelnut", "hazelnuts", "salt",
        "flavouring", "emulsifiers", "lecithin", "ingredients", "dark"
    }
    jetonlar = [(m.group(0).lower(), m.start()) for m in re.finditer(r"[A-Za-z]+", metin)]
    for i, (ilk_jeton, ilk_konum) in enumerate(jetonlar):
        pencere = jetonlar[i:i + 3]
        if (ilk_jeton in ingilizce_kelimeler and ilk_konum > 10
                and sum(1 for j, _ in pencere if j in ingilizce_kelimeler) >= 2):
            metin = metin[:ilk_konum]
            break

    bitis_desenleri = [
        r"\bdomuz\s+kaynaklı\b",
        r"\balerjen\s*(?:uyarısı|bilgisi)?\b",
        r"\benerji\s*ve\s*besin\b",
        r"\bbesin\s*(?:değerleri|öğeleri)\b",
        r"\bmuhafaza\s*(?:koşulları|şartları)\b",
        r"\bnet\s*(?:miktar|ağırlık)\b",
        r"\bişletme\s*kayıt\b",
        r"\bmenşei\b",
        r"\btavsiye\s*edilen\b"
    ]
    for durak in bitis_desenleri:
        kesim = re.search(durak, metin, re.IGNORECASE)
        if kesim and kesim.start() > 15:
            metin = metin[:kesim.start()]

    return metin.strip(" .:-")


def _satir_periyodu(profil: np.ndarray, yuk: int) -> Optional[int]:
    """Yatay izdüşüm profilinin özilintisinden satır aralığını (piksel) tahmin eder."""
    x = profil - float(profil.mean())
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    alt, ust = 6, min(max(10, yuk // 3), len(ac) - 1)
    yerel = [l for l in range(alt + 1, ust) if ac[l] > ac[l - 1] and ac[l] >= ac[l + 1]]
    if not yerel:
        return None
    en_yuksek = max(ac[l] for l in yerel)
    if en_yuksek < 0.1:
        return None
    return next(l for l in yerel if ac[l] >= 0.7 * en_yuksek)


def _satir_bantlari(profil: np.ndarray, periyot: int) -> List[Tuple[int, int]]:
    """Profil tepelerini satır merkezi sayıp, tepeler arası en düşük noktalardan satır bantları üretir."""
    sigma = max(1.0, periyot / 5.0)
    r = int(3 * sigma)
    cekirdek = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    cekirdek /= cekirdek.sum()
    p = np.convolve(profil, cekirdek, mode="same")

    yarim = max(1, int(0.5 * periyot))
    tepeler: List[int] = []
    for y in range(len(p)):
        pencere = p[max(0, y - yarim): y + yarim + 1]
        if p[y] > 0 and p[y] >= pencere.max():
            if tepeler and y - tepeler[-1] < yarim:
                if p[y] > p[tepeler[-1]]:
                    tepeler[-1] = y
            else:
                tepeler.append(y)
    if not tepeler:
        return []

    esik = 0.4 * float(np.median([p[t] for t in tepeler]))
    tepeler = [t for t in tepeler if p[t] >= esik]
    if not tepeler:
        return []

    sinirlar = [max(0, tepeler[0] - int(0.6 * periyot))]
    for a, b in zip(tepeler[:-1], tepeler[1:]):
        sinirlar.append(a + int(np.argmin(p[a:b + 1])))
    sinirlar.append(min(len(p), tepeler[-1] + int(0.6 * periyot)))
    return [(a, b) for a, b in zip(sinirlar[:-1], sinirlar[1:]) if b - a >= 4]


def _bolutlemeli_kutular(gri: np.ndarray, azami_oran: float = 22.0):
    """
    Açık zemin üzerine koyu yazılı temiz görüntüde satırları bulur; her satırı kelime
    boşluklarından kesip EasyOCR'ın tanıma (recognize) aşamasına uygun
    [x_min, x_max, y_min, y_max] kutuları üretir. CRAFT tespit aşaması atlandığı için
    sıkışık satırlar birbirine karışmaz. Görüntü dikey şeritlere bölünüp her şerit kendi
    satır bantlarını bulur (hafif eğim/dalgalanmaya dayanıklılık).
    """
    if gri.ndim == 3:
        gri = cv2.cvtColor(gri, cv2.COLOR_RGB2GRAY)
    if float(np.mean(gri)) < 110.0:
        gri = cv2.bitwise_not(gri)

    yuk, gen = gri.shape[:2]
    bulanik = cv2.GaussianBlur(gri, (3, 3), 0)
    _, ikili = cv2.threshold(bulanik, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Yazı değil, dolu leke olan bileşenleri (parlama, kenar kapakları, üst koyu bant) ele.
    # Yazı vuruşları ince olduğu için erozyonda yok olur; dolu lekeler erozyondan sağ çıkar.
    _, etiket, ist, _ = cv2.connectedComponentsWithStats(ikili, connectivity=8)
    k = max(7, int(0.004 * gen)) | 1
    asinmis = cv2.erode(ikili, np.ones((k, k), np.uint8))
    kalin_piksel = np.bincount(etiket[asinmis > 0], minlength=len(ist)).astype(np.float64)
    alan = np.maximum(ist[:, cv2.CC_STAT_AREA].astype(np.float64), 1.0)
    dolu_leke = (kalin_piksel / alan > 0.25) & (ist[:, cv2.CC_STAT_WIDTH] > 0.05 * gen)
    cok_buyuk = ist[:, cv2.CC_STAT_AREA] > 0.08 * yuk * gen
    tut = (~dolu_leke) & (~cok_buyuk) & (ist[:, cv2.CC_STAT_AREA] >= 4)
    tut[0] = False
    temiz = (tut[etiket] * 255).astype(np.uint8)
    kenar = int(0.02 * gen)
    temiz[:, :kenar] = 0
    temiz[:, gen - kenar:] = 0

    blok = max(15, (int(0.012 * gen) // 2) * 2 + 1)
    duyarli = cv2.adaptiveThreshold(
        bulanik, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blok, 8
    )
    duyarli[:, :kenar] = 0
    duyarli[:, gen - kenar:] = 0

    genel_profil = (temiz > 0).sum(axis=1).astype(np.float32)
    if genel_profil.max() <= 0:
        return [], gri
    periyot = _satir_periyodu(genel_profil, yuk)
    if periyot is None:
        return [], gri

    serit_sayisi = int(np.clip(round(gen / 700.0), 1, 6))
    x_sinirlar = np.linspace(0, gen, serit_sayisi + 1).astype(int)
    pay = int(0.1 * gen / serit_sayisi)

    kutular = []
    for xs, xe in zip(x_sinirlar[:-1], x_sinirlar[1:]):
        serit_profil = (temiz[:, xs:xe] > 0).sum(axis=1).astype(np.float32)
        if serit_profil.max() < 5:
            continue

        for y1, y2 in _satir_bantlari(serit_profil, periyot):
            y1p, y2p = max(0, y1 - 1), min(yuk, y2 + 1)
            h = y2p - y1p
            wa, wb = max(0, xs - pay), min(gen, xe + pay)
            sutun = (duyarli[y1p:y2p, wa:wb] > 0).sum(axis=0)
            murekkep = np.where(sutun >= 2)[0]
            if murekkep.size == 0:
                continue

            bosluk_min = max(4, int(0.35 * h))
            kelimeler, bas, onceki = [], int(murekkep[0]), int(murekkep[0])
            for x in murekkep[1:]:
                if x - onceki > bosluk_min:
                    kelimeler.append((bas + wa, onceki + 1 + wa))
                    bas = int(x)
                onceki = int(x)
            kelimeler.append((bas + wa, onceki + 1 + wa))

            # Yalnızca merkezi bu şeride düşen kelimeler bu şeride aittir (sınırda kelime kesilmez)
            kelimeler = [(a, b) for a, b in kelimeler if xs <= (a + b) / 2.0 < xe]
            if not kelimeler:
                continue

            azami = int(azami_oran * h)
            parca_bas, parca_bit = kelimeler[0]
            for a, b in kelimeler[1:]:
                if b - parca_bas > azami:
                    kutular.append([int(parca_bas), int(parca_bit), int(y1p), int(y2p)])
                    parca_bas = a
                parca_bit = b
            kutular.append([int(parca_bas), int(parca_bit), int(y1p), int(y2p)])

    return kutular, gri


def _bolutlemeli_ocr(okuyucu, gri: np.ndarray):
    """Satırları kendimiz bulup yalnızca EasyOCR'ın tanıma (recognize) aşamasını kullanır."""
    try:
        kutular, hazir_gri = _bolutlemeli_kutular(gri)
        if not kutular:
            return []
        return okuyucu.recognize(hazir_gri, horizontal_list=kutular, free_list=[], detail=1)
    except Exception:
        return []


def _kutu_yuksekligi_medyan(sonuclar) -> float:
    yukseklikler = []
    for bbox, _, guven in sonuclar:
        if guven >= 0.2:
            ys = [nokta[1] for nokta in bbox]
            yukseklikler.append(max(ys) - min(ys))
    return float(np.median(yukseklikler)) if yukseklikler else 0.0


def _baslangiclar(uzunluk: int, kare: int, adim: int) -> List[int]:
    if uzunluk <= kare:
        return [0]
    liste = list(range(0, uzunluk - kare + 1, adim))
    if liste[-1] + kare < uzunluk:
        liste.append(uzunluk - kare)
    return liste


def _kopyalari_ele(sonuclar):
    """Karoların bindirme bölgesinde çift okunan kutulardan büyük (tam kelime) olanı tutar."""
    kutular = []
    for bbox, metin, guven in sonuclar:
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        kutular.append((max(1.0, (x2 - x1) * (y2 - y1)), (x1, y1, x2, y2), (bbox, metin, guven)))
    kutular.sort(key=lambda k: -k[0])

    secilen = []
    for alan, (x1, y1, x2, y2), oge in kutular:
        kopya = False
        for salan, (a1, b1, a2, b2), _ in secilen:
            iw = min(x2, a2) - max(x1, a1)
            ih = min(y2, b2) - max(y1, b1)
            if iw > 0 and ih > 0 and (iw * ih) / min(alan, salan) > 0.5:
                kopya = True
                break
        if not kopya:
            secilen.append((alan, (x1, y1, x2, y2), oge))
    return [oge for _, _, oge in secilen]


def _karolu_ocr(okuyucu, gorsel: np.ndarray, ayarlar: dict, kare: int = 1280, bindirme: float = 0.2):
    """Büyük/küçük yazılı geniş görüntüyü bindirmeli karolara bölüp her birini ayrı okur."""
    yuk, gen = gorsel.shape[:2]
    adim = max(1, int(kare * (1.0 - bindirme)))
    tum = []
    for y0 in _baslangiclar(yuk, kare, adim):
        for x0 in _baslangiclar(gen, kare, adim):
            parca = gorsel[y0:y0 + kare, x0:x0 + kare]
            for bbox, metin, guven in okuyucu.readtext(parca, **ayarlar):
                kaydirilmis = [[float(px) + x0, float(py) + y0] for px, py in bbox]
                tum.append((kaydirilmis, metin, guven))
    return _kopyalari_ele(tum)


def gorselden_analiz_et(
    goruntu_kaynagi,
    okuyucu,
    kelime_onarici: Optional[GidaKelimeOnarici] = None
) -> dict:
    rgb, aday_gorseller = goruntuyu_isle_ve_adaylari_uret(
        goruntu_kaynagi, debug_dizin=Path("debug_outputs")
    )
    tespit_barkod = gorselden_barkod_oku(rgb)

    ocr_ayarlari = {
        "detail": 1,
        "paragraph": False,
        "mag_ratio": 1.5,
        "text_threshold": 0.45,
        "low_text": 0.25,
        "contrast_ths": 0.1,
        "adjust_contrast": 0.5
    }

    en_iyi_sonuc = []
    en_yuksek_puan = -1.0
    secilen_asama = ""
    secilen_aday_adi = ""

    for asama_adi, gorsel in aday_gorseller.items():
        sonuc = okuyucu.readtext(gorsel, **ocr_ayarlari)
        puan = _gecis_puani(sonuc, kelime_onarici)
        if puan > en_yuksek_puan:
            en_yuksek_puan = puan
            en_iyi_sonuc = sonuc
            secilen_asama = asama_adi
            secilen_aday_adi = asama_adi

    # İKİNCİ GEÇİŞ: yazı küçükse seçilen aday büyütülüp karolara bölünerek yeniden okunur
    secilen_gorsel = aday_gorseller[secilen_aday_adi]
    medyan_h = _kutu_yuksekligi_medyan(en_iyi_sonuc)
    en_iyi_sonuc = _kopyalari_ele(en_iyi_sonuc)
    faktor = 2.0 if medyan_h <= 0 else float(np.clip(32.0 / medyan_h, 1.0, 3.0))
    faktor = max(1.0, min(faktor, 6000.0 / float(max(secilen_gorsel.shape[:2]))))
    if faktor >= 1.15 or max(secilen_gorsel.shape[:2]) * faktor > 1800:
        buyuk = (
            cv2.resize(secilen_gorsel, None, fx=faktor, fy=faktor, interpolation=cv2.INTER_CUBIC)
            if faktor > 1.02 else secilen_gorsel
        )
        karo_sonuc = _karolu_ocr(okuyucu, buyuk, dict(ocr_ayarlari, mag_ratio=1.0))
        karo_puan = _gecis_puani(karo_sonuc, kelime_onarici)
        if karo_puan > en_yuksek_puan:
            en_iyi_sonuc = karo_sonuc
            secilen_asama = f"{secilen_asama} + Karolu OCR (x{faktor:.1f})"

    satirlar = _kutulardan_satir_olustur(en_iyi_sonuc)
    ham_icindekiler = icindekiler_ayikla(satirlar, tam_metin_yedegi=True)

    duzeltmeler: List[Tuple[str, str]] = []
    if kelime_onarici is not None and ham_icindekiler:
        temiz_icindekiler, duzeltmeler = kelime_onarici.metni_onar(ham_icindekiler)
    else:
        temiz_icindekiler = ham_icindekiler

    besinler = besin_degerlerini_ayikla(satirlar)
    tutarlilik_uyarilari = besin_tutarlilik_kontrolu(besinler)

    return {
        "barkod": tespit_barkod,
        "satirlar": satirlar,
        "secilen_asama": secilen_asama,
        "islenmis_gorseller": aday_gorseller,
        "icindekiler": temiz_icindekiler,
        "duzeltmeler": duzeltmeler,
        "besinler": besinler,
        "tutarlilik_uyarilari": tutarlilik_uyarilari
    }