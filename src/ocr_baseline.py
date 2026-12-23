import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR
from tqdm import tqdm

from src.normalize import CHOSEN_FIELDS, normalize_field
from src.split import load_split

PDF_DIR = Path("data/raw/pdfs")
META_PATH = Path("data/raw/download_metadata.json")
OCR_CACHE_DIR = Path("data/raw/ocr_cache")
URL_ROOT = "https://ucsf-idl-dataset.s3.us-east-1.amazonaws.com"
MODEL_VERSION = "rapidocr_ppocrv4_rules_v1"
RENDER_DPI = 200

_WORKER_OCR: RapidOCR | None = None

DATE_RE = re.compile(
    r"(?:"
    r"\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+\d{1,2},?\s+\d{2,4}\b"
    r"|\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?,?\s+\d{2,4}\b"
    r")",
    re.I,
)
MONEY_RE = re.compile(r"(?:\$\s*)?(?:\d{1,3}(?:,\d{3})+|\d+)?\.\d{2}\b")
INV_NUM_RE = re.compile(r"\b(?=[A-Z0-9\-\/]*\d)[A-Z0-9#][A-Z0-9\-\/\.]{2,19}\b", re.I)

FIELD_KEY_RULES = {
    "invoice_number": [
        (re.compile(r"\binv(?:oice)?\.?\s*(?:no\.?|num(?:ber)?|#)", re.I), re.compile(r"order|p\.?o\.?|date|total|amount|page", re.I), 1.0),
        (re.compile(r"\bbill\s*(?:no\.?|num(?:ber)?|#)|\bstatement\s*(?:no\.?|#)", re.I), re.compile(r"order|p\.?o\.?|date|page", re.I), 0.7),
    ],
    "invoice_date": [
        (re.compile(r"\binv(?:oice)?\.?\s*date\b|\bbilling\s*date\b", re.I), re.compile(r"due", re.I), 1.0),
        (re.compile(r"\bdate\b", re.I), re.compile(r"due|order|ship|deliver|print|period|from|thru|through|service|effective|start|end|birth", re.I), 0.75),
    ],
    "due_date": [
        (re.compile(r"\bdue\s*date\b|\bdate\s*due\b|\bpayment\s*due\b|\bpay\s*by\b", re.I), re.compile(r"amount|balance|total|past", re.I), 1.0),
    ],
    "total_amount": [
        (re.compile(r"\binvoice\s*total\b|\bgrand\s*total\b|\btotal\s*amount\b|\btotal\s*invoice\b|\bnet\s*total\b|\btotal\s*charges\b", re.I),
         re.compile(r"sub[\s\-]?total|tax|due|qty|quantity|hours|units|weight|discount", re.I), 1.0),
        (re.compile(r"\btotal\b", re.I),
         re.compile(r"sub[\s\-]?total|tax|due|qty|quantity|hours|units|weight|discount|balance|paid|credit|line|item|page", re.I), 0.75),
    ],
    "total_tax": [
        (re.compile(r"\bsales\s*tax\b|\btotal\s*tax\b|\bstate\s*tax\b|\blocal\s*tax\b|\buse\s*tax\b", re.I),
         re.compile(r"exempt|id|no\.?|number|rate|%|before|taxable", re.I), 1.0),
        (re.compile(r"\btax\b|\bvat\b|\bgst\b", re.I),
         re.compile(r"exempt|id|no\.?|number|rate|%|before|taxable|subtotal|sub-total|incl", re.I), 0.75),
    ],
}


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    global _WORKER_OCR
    _WORKER_OCR = RapidOCR()


def load_file_urls() -> dict[str, str]:
    if META_PATH.exists():
        records = json.loads(META_PATH.read_text(encoding="utf-8"))
        return {r["id"]: r["fileurl"] for r in records}
    return {}


def fallback_url(doc_id: str) -> str:
    prefix = "/".join(doc_id[:4])
    return f"{URL_ROOT}/{prefix}/{doc_id}/{doc_id}.pdf"


def clamp_box(box: list[float], w: int, h: int) -> list[float]:
    x1 = max(0.0, min(float(w), float(box[0])))
    y1 = max(0.0, min(float(h), float(box[1])))
    x2 = max(x1, min(float(w), float(box[2])))
    y2 = max(y1, min(float(h), float(box[3])))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def sub_box_for_span(box: list[float], full_text: str, start: int, end: int) -> list[float]:
    n = max(len(full_text), 1)
    x1, y1, x2, y2 = box
    width = x2 - x1
    sx1 = x1 + width * (start / n)
    sx2 = x1 + width * (end / n)
    return [round(sx1, 1), round(y1, 1), round(max(sx1 + 4.0, sx2), 1), round(y2, 1)]


def run_ocr_for_pdf(doc_id: str, ocr_engine: RapidOCR, use_cache: bool = True) -> list[dict]:
    cache_file = OCR_CACHE_DIR / f"{doc_id}_{RENDER_DPI}dpi.json"
    if use_cache and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    pdf_path = PDF_DIR / f"{doc_id}.pdf"
    pdf = pdfium.PdfDocument(str(pdf_path))
    pages_data = []
    try:
        scale = RENDER_DPI / 72.0
        for page_idx in range(len(pdf)):
            pil_img = pdf[page_idx].render(scale=scale).to_pil().convert("RGB")
            w, h = pil_img.size
            np_img = np.array(pil_img)
            result, _ = ocr_engine(np_img)

            lines = []
            if result:
                for item in result:
                    quad, text, score = item[0], item[1], float(item[2])
                    xs = [p[0] for p in quad]
                    ys = [p[1] for p in quad]
                    box = clamp_box([min(xs), min(ys), max(xs), max(ys)], w, h)
                    lines.append({"text": text.strip(), "box": box, "score": round(score, 4)})

            pages_data.append({
                "page": page_idx + 1,
                "page_width": w,
                "page_height": h,
                "lines": lines,
            })
    finally:
        pdf.close()

    if use_cache:
        OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(pages_data), encoding="utf-8")

    return pages_data


def extract_value_span(field: str, text: str) -> tuple[str, int, int] | None:
    if field in {"invoice_date", "due_date"}:
        m = DATE_RE.search(text)
        if not m:
            return None
        norm = normalize_field(field, m.group(0))
        return (norm, m.start(), m.end()) if norm else None

    if field in {"total_amount", "total_tax"}:
        matches = list(MONEY_RE.finditer(text))
        if not matches:
            return None
        m = matches[-1]
        norm = normalize_field(field, m.group(0))
        return (norm, m.start(), m.end()) if norm else None

    if field == "invoice_number":
        if DATE_RE.search(text) or "$" in text:
            return None
        for m in INV_NUM_RE.finditer(text):
            raw_tok = m.group(0)
            if re.fullmatch(r"\d+\.\d{2}", raw_tok):
                continue
            norm = normalize_field(field, raw_tok)
            if norm and len(norm) >= 3:
                return (norm, m.start(), m.end())
        return None

    return None


def match_key_weight(field: str, text: str) -> float:
    for pos_re, neg_re, weight in FIELD_KEY_RULES[field]:
        if pos_re.search(text) and not neg_re.search(text):
            return weight
    return 0.0


def extract_candidates_from_page(doc_id: str, page_data: dict) -> list[dict]:
    page_num = page_data["page"]
    w = page_data["page_width"]
    h = page_data["page_height"]
    lines = page_data["lines"]
    candidates = []

    for idx, line in enumerate(lines):
        text = line["text"]
        box = line["box"]
        score = line["score"]
        kx1, ky1, kx2, ky2 = box
        kcx, kcy = (kx1 + kx2) / 2.0, (ky1 + ky2) / 2.0
        kh = max(ky2 - ky1, 12.0)

        for field in CHOSEN_FIELDS:
            kw = match_key_weight(field, text)
            if kw <= 0.0:
                continue

            pos_match = next(
                (pos_re.search(text) for pos_re, neg_re, _ in FIELD_KEY_RULES[field] if pos_re.search(text) and not neg_re.search(text)),
                None,
            )
            if pos_match:
                tail = text[pos_match.end():]
                span = extract_value_span(field, tail)
                if span:
                    val, s_start, s_end = span
                    abs_start = pos_match.end() + s_start
                    abs_end = pos_match.end() + s_end
                    vbox = clamp_box(sub_box_for_span(box, text, abs_start, abs_end), w, h)
                    conf = round(min(0.99, kw * score * 0.95), 4)
                    candidates.append({
                        "doc_id": doc_id,
                        "field": field,
                        "value": val,
                        "page": page_num,
                        "box": vbox,
                        "page_width": w,
                        "page_height": h,
                        "confidence": conf,
                        "_rank_score": kw * 1.15 + score * 0.25,
                    })
                    continue

            best_neighbor = None
            for j, cand in enumerate(lines):
                if j == idx:
                    continue
                cx1, cy1, cx2, cy2 = cand["box"]
                ccx, ccy = (cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0
                ch = max(cy2 - cy1, 12.0)

                same_row = abs(ccy - kcy) <= 1.25 * max(kh, ch)
                dx_right = cx1 - kx2
                is_right = same_row and (-25.0 <= dx_right <= 0.55 * w)

                dy_below = cy1 - ky2
                horiz_close = (min(kx2, cx2) - max(kx1, cx1) >= -40.0) or (abs(ccx - kcx) <= 140.0)
                is_below = (not is_right) and (-10.0 <= dy_below <= 2.6 * kh) and horiz_close

                if not (is_right or is_below):
                    continue

                span = extract_value_span(field, cand["text"])
                if not span:
                    continue

                val, s_start, s_end = span
                if is_right:
                    dist_norm = max(0.0, dx_right) / max(w, 1)
                    spatial_bonus = 1.0 - 0.5 * dist_norm
                else:
                    dist_norm = max(0.0, dy_below) / max(3.0 * kh, 1.0)
                    spatial_bonus = 0.88 - 0.35 * dist_norm

                rank_score = kw * spatial_bonus + cand["score"] * 0.20
                if best_neighbor is None or rank_score > best_neighbor["_rank_score"]:
                    vbox = clamp_box(sub_box_for_span(cand["box"], cand["text"], s_start, s_end), w, h)
                    conf = round(max(0.05, min(0.99, kw * cand["score"] * spatial_bonus)), 4)
                    best_neighbor = {
                        "doc_id": doc_id,
                        "field": field,
                        "value": val,
                        "page": page_num,
                        "box": vbox,
                        "page_width": w,
                        "page_height": h,
                        "confidence": conf,
                        "_rank_score": rank_score,
                    }

            if best_neighbor:
                candidates.append(best_neighbor)

    return candidates


def dedup_and_resolve(doc_id: str, all_candidates: list[dict]) -> tuple[dict[str, str | None], list[dict]]:
    def priority_score(c: dict) -> float:
        page_bonus = 0.15 if c["page"] == 1 else 0.0
        y_pos_bonus = 0.10 * (c["box"][1] / max(c["page_height"], 1)) if c["field"] in {"total_amount", "total_tax"} else 0.0
        return c["_rank_score"] + page_bonus + y_pos_bonus

    seen = set()
    unique_cands = []
    for c in sorted(all_candidates, key=priority_score, reverse=True):
        sig = (c["field"], c["page"], c["value"], tuple(round(v / 10) for v in c["box"]))
        if sig in seen:
            continue
        seen.add(sig)
        unique_cands.append(c)

    resolved_fields: dict[str, str | None] = {f: None for f in CHOSEN_FIELDS}
    proposals = []
    for field in CHOSEN_FIELDS:
        field_cands = [c for c in unique_cands if c["field"] == field]
        if field_cands:
            resolved_fields[field] = field_cands[0]["value"]
        for idx, c in enumerate(field_cands, start=1):
            proposals.append({
                "proposal_id": f"{doc_id}_p{c['page']}_{field}_{idx}",
                "doc_id": doc_id,
                "field": field,
                "value": c["value"],
                "page": c["page"],
                "box": c["box"],
                "page_width": c["page_width"],
                "page_height": c["page_height"],
                "confidence": c["confidence"],
                "model_version": MODEL_VERSION,
            })

    return resolved_fields, proposals


def process_one_doc(task: tuple[str, str, bool], ocr_engine: RapidOCR | None = None) -> dict:
    doc_id, fileurl, use_cache = task
    engine = ocr_engine or _WORKER_OCR
    assert engine is not None, "OCR engine not initialized"
    try:
        pages_data = run_ocr_for_pdf(doc_id, engine, use_cache=use_cache)
        all_cands = []
        for pdata in pages_data:
            all_cands.extend(extract_candidates_from_page(doc_id, pdata))

        resolved_fields, proposals = dedup_and_resolve(doc_id, all_cands)
        ext_record = {
            "id": doc_id,
            "filename": f"{doc_id}.pdf",
            "fileurl": fileurl,
            "fields": resolved_fields,
        }
        return {"doc_id": doc_id, "ext": ext_record, "proposals": proposals, "pages": len(pages_data), "failed": False}
    except Exception as exc:
        err_record = {
            "id": doc_id,
            "filename": f"{doc_id}.pdf",
            "fileurl": fileurl,
            "fields": {f: None for f in CHOSEN_FIELDS},
            "error": str(exc),
        }
        return {"doc_id": doc_id, "ext": err_record, "proposals": [], "pages": 0, "failed": True}


def main():
    parser = argparse.ArgumentParser(description="Run RapidOCR + spatial heuristics baseline.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test document limit")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    parser.add_argument("--no-cache", action="store_true", help="Disable OCR cache (forces fresh OCR for timing)")
    args = parser.parse_args()

    split_info = load_split(args.split)
    doc_ids = split_info["ids"][: args.limit] if args.limit else split_info["ids"]
    out_dir = args.out_dir or Path(f"artifacts/{args.split}/baseline")
    out_dir.mkdir(parents=True, exist_ok=True)

    url_map = load_file_urls()
    tasks = [(doc_id, url_map.get(doc_id, fallback_url(doc_id)), not args.no_cache) for doc_id in doc_ids]

    t0 = time.perf_counter()
    results_by_id: dict[str, dict] = {}

    if args.workers <= 1:
        engine = RapidOCR()
        for task in tqdm(tasks, desc=f"OCR baseline ({args.split})"):
            res = process_one_doc(task, ocr_engine=engine)
            results_by_id[res["doc_id"]] = res
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futures = [pool.submit(process_one_doc, task) for task in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"OCR baseline ({args.split}, {args.workers}w)"):
                res = fut.result()
                results_by_id[res["doc_id"]] = res

    extractions_path = out_dir / "extractions.jsonl"
    proposals_path = out_dir / "proposals.jsonl"
    meta_out_path = out_dir / "run_meta.json"

    total_pages = 0
    failed_docs = 0
    total_proposals = 0

    with (
        extractions_path.open("w", encoding="utf-8") as ext_f,
        proposals_path.open("w", encoding="utf-8") as prop_f,
    ):
        for doc_id in doc_ids:
            res = results_by_id[doc_id]
            total_pages += res["pages"]
            failed_docs += int(res["failed"])
            ext_f.write(json.dumps(res["ext"]) + "\n")
            for p in res["proposals"]:
                prop_f.write(json.dumps(p) + "\n")
            total_proposals += len(res["proposals"])

    elapsed = round(time.perf_counter() - t0, 2)
    run_meta = {
        "split": args.split,
        "limit": args.limit,
        "workers": args.workers,
        "docs_processed": len(doc_ids),
        "pages_processed": total_pages,
        "failed_docs": failed_docs,
        "total_proposals": total_proposals,
        "model_version": MODEL_VERSION,
        "render_dpi": RENDER_DPI,
        "used_ocr_cache": not args.no_cache,
        "runtime_seconds": elapsed,
        "sec_per_doc": round(elapsed / max(len(doc_ids), 1), 3),
        "manifest_sha256": split_info["manifest_sha256"],
        "git_commit": split_info["git_commit"],
    }
    meta_out_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved {len(doc_ids)} extractions to {extractions_path}")
    print(f"Saved {total_proposals} proposals to {proposals_path}")
    print(f"Runtime: {elapsed}s ({run_meta['sec_per_doc']}s/doc across {total_pages} pages) | Failed: {failed_docs}")


if __name__ == "__main__":
    main()