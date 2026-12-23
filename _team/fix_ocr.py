from pathlib import Path
import re

p = Path("ocr_okuyucu.py")
kod = p.read_text(encoding="utf-8")

eski_blok = """    for i, satir in enumerate(satirlar):
        if i < baslangic:
            continue
        alt_satir = _tr_lower(satir)
        # İçindekiler paragrafı satırlarını atla
        if "içindekiler" in alt_satir or "icindekiler" in alt_satir or "," in alt_satir and alt_satir.count(",") >= 2:
            continue

        pencere = satir + (" " + satirlar[i + 1] if i + 1 < len(satirlar) else "")

        for alan, desen in desenler:
            if sonuc[alan] is not None:
                continue
            if alan == "toplam_yag_100g" and re.search(r"doymuş|doymus", alt_satir):
                continue

            eslesme = re.search(desen, alt_satir)
            if eslesme:
                deger = _satirdan_gramaj_cek(pencere[eslesme.end():])
                if deger is not None:
                    sonuc[alan] = deger"""

yeni_blok = """    # Satırlar tek bloğa birleşmişse etiket bazlı parçalara böl
    parcalar = []
    for s in satirlar[baslangic:]:
        s_alt = _tr_lower(s)
        if "içindekiler" in s_alt or "icindekiler" in s_alt:
            continue
        # Ondalık virgülleri (32,0) temizleyip gerçek liste virgülünü say
        virgul_say = re.sub(r"\\d,\\d", "", s_alt).count(",")
        if virgul_say >= 3 and not baslik_var:
            continue
        bolunmus = re.split(
            r"(?=(?:doymuş\\s*yağ|doymus\\s*yag|toplam\\s*yağ|toplam\\s*yag|\\byağ\\b|\\byag\\b|karbonhidrat|şekerler|şeker|sekerler|seker|protein|diyet\\s*lifi|besin\\s*lifi|\\blif\\b|\\btuz\\b|sodyum|sodium))",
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
            if alan == "toplam_yag_100g" and re.match(r"^\\s*(?:doymuş|doymus)", alt_satir):
                continue

            eslesme = re.search(desen, alt_satir)
            if eslesme:
                deger = _satirdan_gramaj_cek(pencere[eslesme.end():])
                if deger is not None:
                    sonuc[alan] = deger"""

assert eski_blok in kod, "Eski blok bulunamadi!"
p.write_text(kod.replace(eski_blok, yeni_blok, 1), encoding="utf-8")
print("ocr_okuyucu.py basariyla guncellendi!")
