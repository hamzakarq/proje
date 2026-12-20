#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Sayısal OCR ve Besin Tablosu Değerlendirme Aracı (eval_ocr.py)
--------------------------------------------------------------
Göz kararı yerine ölçülebilir metrikler üretir:
  - CER (Karakter Hata Oranı)
  - WER (Kelime Hata Oranı)
  - Kritik Anahtar Kelime Yakalama Oranı (Recall)
  - Besin Değerleri (100 g) Doğruluk Oranı (±0.1 g, sodyum için ±5 mg)
  - Porsiyon Sütunu Sızıntısı Sayısı (100 g yerine 30 g porsiyonu okuma hatası)
  - None Halüsinasyonu Sayısı (etikette olmayan değeri 0/sayı olarak uydurma)
  - Barkod Tam Eşleşme ve Yanlış Pozitif Sayısı
  - Süre (sn/görsel: ortalama, medyan, en yavaş)

Kullanım (proje kök dizininden — makine/):
  C:\Users\Asus\OneDrive\Masaüstü\.venv\Scripts\python.exe eval_ocr.py
  C:\Users\Asus\OneDrive\Masaüstü\.venv\Scripts\python.exe eval_ocr.py --only-real
  C:\Users\Asus\OneDrive\Masaüstü\.venv\Scripts\python.exe eval_ocr.py --compare-raw-gray
"""

import argparse
import csv
import inspect
import json
import re
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---- Türkçe uyumlu metin normalleştirme ----
def tr_lower(s: str) -> str:
    return (s or "").replace("İ", "i").replace("I", "ı").lower()


def tr_fold_ascii(s: str) -> str:
    table = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return tr_lower(s.translate(table))


def normalize_text(s: str, fold_accents: bool = False) -> str:
    s = tr_fold_ascii(s) if fold_accents else tr_lower(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def levenshtein(a: List[Any], b: List[Any]) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(ref: str, hyp: str, fold_accents: bool = False) -> float:
    r = normalize_text(ref, fold_accents)
    h = normalize_text(hyp, fold_accents)
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(list(r), list(h)) / len(r)


def compute_wer(ref: str, hyp: str, fold_accents: bool = False) -> float:
    r = normalize_text(ref, fold_accents).split()
    h = normalize_text(hyp, fold_accents).split()
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)


def keyword_recall(keywords: List[str], hyp: str) -> Tuple[float, List[str]]:
    if not keywords:
        return 1.0, []
    h_strict = normalize_text(hyp, fold_accents=False)
    h_fold = normalize_text(hyp, fold_accents=True)
    found = 0
    missing = []
    for kw in keywords:
        kw_s = normalize_text(kw, fold_accents=False)
        kw_f = normalize_text(kw, fold_accents=True)
        if kw_s in h_strict or kw_f in h_fold:
            found += 1
        else:
            missing.append(kw)
    return found / len(keywords), missing


# ---- ocr_okuyucu.py çıktı adaptörü ----
def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().replace(",", ".")
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group(0)) if m else None
    return None


def parse_pipeline_output(res: Any) -> Dict[str, Any]:
    """ocr_okuyucu.gorselden_analiz_et çıktısını ortak şemaya çevirir."""
    out = {
        "raw_text": "",
        "clean_text": "",
        "barcode": None,
        "nutrition": {},
        "stage": "",
        "raw_keys": [],
    }
    if res is None:
        return out
    if isinstance(res, str):
        out["raw_text"] = res
        out["clean_text"] = res
        return out
    if isinstance(res, dict):
        d = res
    elif hasattr(res, "__dict__"):
        d = vars(res)
    else:
        out["raw_text"] = str(res)
        out["clean_text"] = str(res)
        return out

    out["raw_keys"] = list(d.keys())

    # Ham ve sözlük sonrası metin alanlarını esnek yakala
    for k in ("ham_metin", "ham_ocr", "ocr_ham_metin", "raw_text", "metin"):
        if k in d and d[k]:
            v = d[k]
            out["raw_text"] = "\n".join(map(str, v)) if isinstance(v, list) else str(v)
            break

    for k in ("icindekiler_metni", "icindekiler", "temiz_metin", "duzeltilmis_metin", "clean_text"):
        if k in d and d[k]:
            v = d[k]
            out["clean_text"] = "\n".join(map(str, v)) if isinstance(v, list) else str(v)
            break

    if not out["raw_text"] and out["clean_text"]:
        out["raw_text"] = out["clean_text"]
    if not out["clean_text"] and out["raw_text"]:
        out["clean_text"] = out["raw_text"]

    # Barkod
    for k in ("barkod", "barcode", "ean13"):
        if k in d and d[k] is not None:
            bc = re.sub(r"\D", "", str(d[k]))
            out["barcode"] = bc if bc else None
            break

    # Besin değerleri
    for k in ("besin_degerleri", "besinler", "nutrition", "besin_tablosu"):
        if k in d and isinstance(d[k], dict):
            out["nutrition"] = {nk: _to_float_or_none(nv) for nk, nv in d[k].items()}
            break

    # Seçilen aşama
    for k in ("secilen_asama", "asama", "stage"):
        if k in d and d[k]:
            out["stage"] = str(d[k])
            break

    return out


def evaluate_nutrition(
    expected: Dict[str, Optional[float]],
    predicted: Dict[str, Optional[float]],
    portion_traps: Optional[Dict[str, float]] = None,
) -> Dict[str, int]:
    """
    Döner:
      - expected_present: gerçekte etikette olan besin sayısı
      - matched: doğru okunan (tolerans dahilinde)
      - missed: etikette olup None dönen
      - wrong_value: etikette olup yanlış sayı dönen
      - portion_leaks: 100g yerine porsiyon değerini okuma sayısı
      - none_hallucinations: etikette YOKKEN (None) sayı/0 uydurma sayısı
    """
    stats = {
        "expected_present": 0,
        "matched": 0,
        "missed": 0,
        "wrong_value": 0,
        "portion_leaks": 0,
        "none_hallucinations": 0,
    }
    for key, exp_val in expected.items():
        pred_val = _to_float_or_none(predicted.get(key)) if predicted else None
        tol = 5.0 if "sodyum" in key else 0.15
        if exp_val is None:
            if pred_val is not None:
                stats["none_hallucinations"] += 1
        else:
            stats["expected_present"] += 1
            if pred_val is None:
                stats["missed"] += 1
            elif abs(pred_val - exp_val) <= tol:
                stats["matched"] += 1
            else:
                stats["wrong_value"] += 1
                if portion_traps and key in portion_traps and abs(pred_val - portion_traps[key]) <= tol:
                    stats["portion_leaks"] += 1
    return stats


def run_project_pipeline(img_path: Path, fn) -> Tuple[Dict[str, Any], float, Optional[str]]:
    t0 = time.perf_counter()
    err = None
    parsed = parse_pipeline_output(None)
    try:
        sig = inspect.signature(fn)
        kwargs = {}
        # Sadece destekliyorsa str/Path ile çağır
        try:
            res = fn(str(img_path))
        except TypeError:
            res = fn(img_path)
        parsed = parse_pipeline_output(res)
    except Exception:
        err = traceback.format_exc()
    elapsed = time.perf_counter() - t0
    return parsed, elapsed, err


def run_raw_gray_easyocr(img_path: Path, reader) -> Tuple[Dict[str, Any], float, Optional[str]]:
    import cv2
    t0 = time.perf_counter()
    err = None
    parsed = parse_pipeline_output(None)
    try:
        img = cv2.imread(str(img_path))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lines = reader.readtext(gray, detail=0, paragraph=False)
        txt = " ".join(lines)
        parsed["raw_text"] = txt
        parsed["clean_text"] = txt
        parsed["stage"] = "raw_gray_easyocr"
    except Exception:
        err = traceback.format_exc()
    elapsed = time.perf_counter() - t0
    return parsed, elapsed, err


def summarize_subset(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    if not rows:
        return {"label": label, "count": 0}
    text_rows = [r for r in rows if r["category"] not in ("barkod", "barkod_zor")]
    bc_rows = [r for r in rows if r["expected_barcode"]]
    non_bc_rows = [r for r in rows if not r["expected_barcode"]]
    nut_present = sum(r["nut_expected_present"] for r in rows)
    nut_matched = sum(r["nut_matched"] for r in rows)
    return {
        "label": label,
        "count": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "avg_cer": round(statistics.mean(r["cer_raw"] for r in text_rows), 4) if text_rows else None,
        "avg_cer_fold": round(statistics.mean(r["cer_fold"] for r in text_rows), 4) if text_rows else None,
        "avg_wer": round(statistics.mean(r["wer_raw"] for r in text_rows), 4) if text_rows else None,
        "avg_kw_recall": round(statistics.mean(r["kw_recall"] for r in text_rows), 4) if text_rows else None,
        "nut_accuracy": round(nut_matched / nut_present, 4) if nut_present else None,
        "nut_matched": nut_matched,
        "nut_expected_present": nut_present,
        "portion_leaks": sum(r["nut_portion_leaks"] for r in rows),
        "none_hallucinations": sum(r["nut_none_hallucinations"] for r in rows),
        "barcode_exact": f"{sum(1 for r in bc_rows if r['barcode_match'] == True)}/{len(bc_rows)}" if bc_rows else "0/0",
        "barcode_false_pos": sum(1 for r in non_bc_rows if r["pred_barcode"]),
        "latency_mean_s": round(statistics.mean(r["elapsed_s"] for r in rows), 3),
        "latency_median_s": round(statistics.median(r["elapsed_s"] for r in rows), 3),
        "latency_max_s": round(max(r["elapsed_s"] for r in rows), 3),
    }


def write_markdown_report(out_md: Path, summaries: Dict[str, Any], results: List[Dict[str, Any]], pipeline_name: str):
    lines = [
        f"# OCR Sayısal Değerlendirme Raporu ({pipeline_name})",
        "",
        "## Özet Metrikler",
        "",
        "| Alt Küme | Görsel | Hata | Ort. CER | Ort. CER (aksansız) | Ort. WER | Anahtar Kelime Recall | Besin 100g Doğruluk | Porsiyon Sızıntısı | None Halüsinasyonu | Barkod | Ort. Süre (sn) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries.values():
        if s.get("count", 0) == 0:
            continue
        lines.append(
            f"| {s['label']} | {s['count']} | {s['errors']} | {s['avg_cer']} | {s['avg_cer_fold']} | {s['avg_wer']} | "
            f"{s['avg_kw_recall']} | {s['nut_accuracy']} ({s['nut_matched']}/{s['nut_expected_present']}) | "
            f"{s['portion_leaks']} | {s['none_hallucinations']} | {s['barcode_exact']} (FP:{s['barcode_false_pos']}) | "
            f"{s['latency_mean_s']} (med:{s['latency_median_s']}, max:{s['latency_max_s']}) |"
        )
    lines += [
        "",
        "## Görsel Bazlı Sonuçlar",
        "",
        "| ID | Dosya | Tür | Süre (sn) | CER | WER | KW Recall | Eksik Anahtar Kelimeler | Besin | None Hal. | Barkod | Hata |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        tag = "sentetik" if r["synthetic"] else "GERÇEK"
        miss = ", ".join(r["missing_keywords"][:5]) + ("..." if len(r["missing_keywords"]) > 5 else "")
        nut_s = f"{r['nut_matched']}/{r['nut_expected_present']}" if r["nut_expected_present"] else "-"
        if r["nut_portion_leaks"]:
            nut_s += f" (PORSİYON:{r['nut_portion_leaks']})"
        bc_s = "-"
        if r["expected_barcode"]:
            bc_s = "OK" if r["barcode_match"] else f"HATALI ({r['pred_barcode']})"
        elif r["pred_barcode"]:
            bc_s = f"FP ({r['pred_barcode']})"
        err_s = "EVET" if r["error"] else ""
        lines.append(
            f"| {r['id']} | {r['filename']} | {tag} | {r['elapsed_s']:.2f} | {r['cer_raw']:.3f} | {r['wer_raw']:.3f} | "
            f"{r['kw_recall']:.2f} | {miss} | {nut_s} | {r['nut_none_hallucinations']} | {bc_s} | {err_s} |"
        )
    out_md.write_text("\n".join(lines), encoding="utf-8")


def evaluate_engine(samples: List[Dict[str, Any]], gt_dir: Path, runner, name: str, out_prefix: Path):
    results = []
    seen_keys = set()
    for s in samples:
        img_path = gt_dir / s["filename"]
        if not img_path.exists():
            print(f"[ATLANDI] Dosya bulunamadı: {img_path}")
            continue
        print(f"[{name}] Çalışıyor: {s['id']} - {s['filename']} ...", flush=True)
        parsed, elapsed, err = runner(img_path)
        if parsed["raw_keys"]:
            seen_keys.update(parsed["raw_keys"])
        hyp_for_text = parsed["clean_text"] or parsed["raw_text"]
        cer_raw = compute_cer(s["expected_text"], hyp_for_text, fold_accents=False)
        cer_fold = compute_cer(s["expected_text"], hyp_for_text, fold_accents=True)
        wer_raw = compute_wer(s["expected_text"], hyp_for_text, fold_accents=False)
        kw_rec, missing_kws = keyword_recall(s.get("expected_keywords", []), hyp_for_text)
        nut_stats = evaluate_nutrition(
            s.get("expected_nutrition_100g", {}),
            parsed.get("nutrition", {}),
            s.get("expected_portion_trap_values"),
        )
        exp_bc = s.get("expected_barcode")
        pred_bc = parsed.get("barcode")
        bc_match = (pred_bc == exp_bc) if exp_bc else None

        results.append({
            "id": s["id"],
            "filename": s["filename"],
            "category": s["category"],
            "difficulty": s.get("difficulty", ""),
            "synthetic": bool(s.get("synthetic", False)),
            "elapsed_s": round(elapsed, 3),
            "stage": parsed["stage"],
            "cer_raw": round(cer_raw, 4),
            "cer_fold": round(cer_fold, 4),
            "wer_raw": round(wer_raw, 4),
            "kw_recall": round(kw_rec, 4),
            "missing_keywords": missing_kws,
            "nut_expected_present": nut_stats["expected_present"],
            "nut_matched": nut_stats["matched"],
            "nut_missed": nut_stats["missed"],
            "nut_wrong": nut_stats["wrong_value"],
            "nut_portion_leaks": nut_stats["portion_leaks"],
            "nut_none_hallucinations": nut_stats["none_hallucinations"],
            "expected_barcode": exp_bc or "",
            "pred_barcode": pred_bc or "",
            "barcode_match": bc_match,
            "hyp_text_sample": hyp_for_text[:400],
            "error": (err or "")[:600],
        })

    summaries = {
        "all": summarize_subset(results, "Tümü"),
        "synthetic": summarize_subset([r for r in results if r["synthetic"]], "Sentetik"),
        "real": summarize_subset([r for r in results if not r["synthetic"]], "Gerçek Fotoğraflar"),
    }

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    # CSV
    csv_path = out_prefix.with_suffix(".csv")
    if results:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
    # JSON
    json_path = out_prefix.with_suffix(".json")
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump({"engine": name, "observed_output_keys": sorted(seen_keys), "summaries": summaries, "results": results}, fp, ensure_ascii=False, indent=2)
    # Markdown
    md_path = out_prefix.parent / (out_prefix.name + "_rapor.md")
    write_markdown_report(md_path, summaries, results, name)

    print(f"\n=== {name} ÖZET ===")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    if seen_keys:
        print("Gözlenen çıktı anahtarları:", sorted(seen_keys))
    print(f"Kaydedildi: {csv_path}, {json_path}, {md_path}\n")


def main():
    parser = argparse.ArgumentParser(description="OCR sayısal değerlendirme scripti")
    parser.add_argument("--gt", default="eval_set/ground_truth.json", help="ground_truth.json yolu")
    parser.add_argument("--only-real", action="store_true", help="Yalnızca synthetic=false gerçek fotoğrafları test et")
    parser.add_argument("--compare-raw-gray", action="store_true", help="Ham gri EasyOCR taban çizgisiyle de karşılaştır")
    parser.add_argument("--raw-gray-only", action="store_true", help="Sadece ham gri EasyOCR çalıştır")
    parser.add_argument("--out-dir", default="_team", help="Rapor çıktı klasörü")
    args = parser.parse_args()

    gt_path = Path(args.gt)
    if not gt_path.exists():
        print(f"HATA: {gt_path} bulunamadı.", file=sys.stderr)
        sys.exit(1)

    data = json.loads(gt_path.read_text(encoding="utf-8"))
    samples = data.get("samples", [])
    if args.only_real:
        samples = [s for s in samples if not s.get("synthetic", False)]

    out_dir = Path(args.out_dir)

    if not args.raw_gray_only:
        sys.path.insert(0, str(Path.cwd()))
        import ocr_okuyucu
        fn = getattr(ocr_okuyucu, "gorselden_analiz_et", None)
        if fn is None:
            print("HATA: ocr_okuyucu.gorselden_analiz_et bulunamadı.", file=sys.stderr)
            sys.exit(1)
        evaluate_engine(samples, gt_path.parent, lambda p: run_project_pipeline(p, fn), "ocr_okuyucu", out_dir / "eval_ocr_okuyucu")

    if args.compare_raw_gray or args.raw_gray_only:
        import easyocr
        reader = easyocr.Reader(["tr", "en"], gpu=False)
        evaluate_engine(samples, gt_path.parent, lambda p: run_raw_gray_easyocr(p, reader), "easyocr_ham_gri", out_dir / "eval_ham_gri")


if __name__ == "__main__":
    main()
