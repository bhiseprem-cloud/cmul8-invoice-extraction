import argparse
import json
import re
import time
from decimal import Decimal
from pathlib import Path

import requests
from rapidocr_onnxruntime import RapidOCR
from tqdm import tqdm

from src.normalize import CHOSEN_FIELDS, canonicalize_for_eval, normalize_field
from src.ocr_baseline import (
    DATE_RE,
    INV_NUM_RE,
    RENDER_DPI,
    clamp_box,
    fallback_url,
    load_file_urls,
    run_ocr_for_pdf,
    sub_box_for_span,
)
from src.split import load_split

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:3b"
MODEL_VERSION = "qwen2.5_3b_layout_ocr_v1"

# Keep `raw_text` FIRST so llama.cpp GBNF grammar generates the value before `line_id`.
_ALL_SLOTS = [*CHOSEN_FIELDS, "amount_due", "purchase_order"]

LLM_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        field: {
            "type": "object",
            "properties": {
                "raw_text": {"type": "string"},
                "line_id": {"type": "integer"},
                "confidence": {"type": "number"},
            },
            "required": ["raw_text", "line_id", "confidence"],
        }
        for field in _ALL_SLOTS
    },
    "required": _ALL_SLOTS,
}

SYSTEM_PROMPT = """You extract fields from scanned US invoice OCR lines formatted as:
[L<id>] P<page> (<x>,<y>): <text>   (x,y in 0..1000)

For each field, FIRST copy `raw_text` VERBATIM from the OCR line containing the value (do NOT reformat dates or numbers), THEN give its integer `line_id`, THEN `confidence` (0.0-1.0).
If a field is NOT present, return raw_text="", line_id=-1, confidence=0.0. Never invent values.

Field rules:
- invoice_number: Invoice number/ID ONLY (e.g., "17795", "309445389", "9900001-IN", "0-903-7", "CO - 06"). Put Purchase Order / Your Order numbers in `purchase_order`, NOT here. Ignore P.O. Box, addresses, phone numbers, account/customer IDs, and dates.
- purchase_order: Purchase Order / P.O. / Your Order Number (kept separate from invoice_number).
- invoice_date: Main invoice/billing date (top/header, sometimes unlabeled like "May 31, 1990" or "12/16/88"). Ignore due dates, ship/order dates, and service period dates.
- due_date: ONLY if explicitly labeled "Due Date", "Date Due", "Payment Due", or "Pay By". Usually absent ("").
- total_amount: Explicit invoice total ("Total", "Invoice Total", "Grand Total", "Total Amount", "Total Charges", "Net Total").
  * Put "Amount Due", "Total Due", "Balance Due", or "Please Pay" in `amount_due`, NOT in `total_amount`!
  * NEVER pick Subtotals, unit prices ("$17.97 each"), or individual line-item amounts. If only an Amount/Total Due exists, leave total_amount="".
- amount_due: Explicit "Amount Due", "Total Due", "Balance Due", or "Please Pay" amount.
- total_tax: Explicit numeric tax amount on a Tax / Sales Tax / State Tax / VAT line (including ".00" or "0.00"). Ignore tax rates ("6%"), tax IDs, "Tax Exempt", or non-tax line items.

Prefer Page 1 header/summary values when repeated across pages."""

_KEYWORD_HINT_RE = re.compile(
    r"inv(?:oice)?|date|due|total|tax|amount|balance|pay|bill|order|p\.?o\.?|no\.?|#|summary|\$\s*\d|\d+[.,]\d{2}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}",
    re.I,
)
_PO_BOX_RE = re.compile(r"\b(?:p\.?\s*o\.?\s*box|post\s+office|box\s+\d+|street|ave|blvd|suite|tel|fax|phone)\b", re.I)
_PO_LABEL_RE = re.compile(r"\b(?:purchase\s*order|your\s*order|p\.?\s*o\.?\s*(?:no\.?|num(?:ber)?|#)|order\s*(?:no\.?|num(?:ber)?|#))\b", re.I)
_DUE_OR_SUBTOTAL_RE = re.compile(
    r"\b(?:amount\s*due|total\s*due|balance\s*due|please\s*pay|pay\s*this\s*amount|sub[\s\-]*total)\b",
    re.I,
)
_UNIT_PRICE_RE = re.compile(r"\b(?:each|ea\.?|per\s+\w+|unit\s*price)\b|@", re.I)
_TAX_LABEL_RE = re.compile(r"\b(?:tax|vat|gst)\b", re.I)
_TAX_REJECT_RE = re.compile(r"\b(?:exempt|not\s+to\s+be\s+charged|tax\s*id|rate)\b|%", re.I)
_FLEX_MONEY_RE = re.compile(r"(?:\$\s*)?(?:\d{1,3}(?:,\d{3})+|\d+)?[.,]\d{2}\b")
_FLEX_DATE_RE = re.compile(
    r"\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?[\s\.]+\d{1,2},?\s+\d{2,4}\b"
    r"|\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?,?\s+\d{2,4}\b",
    re.I,
)


def build_layout_lines(pages_data: list[dict], max_lines: int = 125) -> tuple[list[dict], str]:
    all_lines = []
    for pdata in pages_data:
        page_num = pdata["page"]
        pw = max(pdata["page_width"], 1)
        ph = max(pdata["page_height"], 1)

        sorted_lines = sorted(
            pdata["lines"],
            key=lambda ln: (int((ln["box"][1] / ph) * 50), ln["box"][0]),
        )
        for ln in sorted_lines:
            if not ln["text"]:
                continue
            bx = ln["box"]
            cx_norm = int(round(((bx[0] + bx[2]) / 2.0) / pw * 1000))
            cy_norm = int(round(((bx[1] + bx[3]) / 2.0) / ph * 1000))
            all_lines.append({
                "page": page_num,
                "page_width": pdata["page_width"],
                "page_height": pdata["page_height"],
                "text": ln["text"],
                "box": bx,
                "ocr_score": ln["score"],
                "cx_norm": cx_norm,
                "cy_norm": cy_norm,
            })

    if len(all_lines) > max_lines:
        last_page = max((ln["page"] for ln in all_lines), default=1)
        kept = [
            ln for ln in all_lines
            if ln["page"] == 1 or ln["page"] == last_page or _KEYWORD_HINT_RE.search(ln["text"])
        ]
        all_lines = kept[:max_lines]

    prompt_rows = []
    for idx, ln in enumerate(all_lines):
        ln["line_id"] = idx
        prompt_rows.append(
            f"[L{idx}] P{ln['page']} ({ln['cx_norm']},{ln['cy_norm']}): {ln['text']}"
        )

    return all_lines, "\n".join(prompt_rows)


def clean_extracted_value(field: str, raw: str) -> str | None:
    cand = (raw or "").strip()
    if not cand or cand.lower() in {"null", "none", "n/a", "na", "-"}:
        return None

    if field in {"total_amount", "total_tax"}:
        if field == "total_amount" and _UNIT_PRICE_RE.search(cand):
            return None
        fixed = re.sub(r"(\d),(\d{2})\b", r"\1.\2", cand)
        return normalize_field(field, fixed)

    if field in {"invoice_date", "due_date"}:
        fixed = re.sub(r"([A-Za-z])\.(\d)", r"\1 \2", cand)
        return normalize_field(field, fixed)

    if field == "invoice_number":
        if _PO_BOX_RE.search(cand) or _PO_LABEL_RE.search(cand) or "$" in cand or DATE_RE.search(cand):
            return None
        fixed = re.sub(r"\s*-\s*", "-", cand)
        fixed = re.sub(r"^[._:\-#\s]+", "", fixed)
        norm = normalize_field(field, fixed)
        if not norm or len(norm) < 2 or _PO_BOX_RE.search(norm) or _PO_LABEL_RE.search(norm):
            return None
        if re.fullmatch(r"\d+\.\d{2}", norm):
            return None
        return norm

    return normalize_field(field, cand)


def _extract_typed_span_from_line(field: str, line_text: str) -> tuple[str, int, int] | None:
    if field in {"invoice_date", "due_date"}:
        m = _FLEX_DATE_RE.search(line_text)
        if m:
            norm = clean_extracted_value(field, m.group(0))
            if norm:
                return norm, m.start(), m.end()
        return None

    if field in {"total_amount", "total_tax"}:
        if field == "total_amount" and _UNIT_PRICE_RE.search(line_text):
            return None
        matches = list(_FLEX_MONEY_RE.finditer(line_text))
        if matches:
            m = matches[-1]
            norm = clean_extracted_value(field, m.group(0))
            if norm:
                return norm, m.start(), m.end()
        return None

    if field == "invoice_number":
        if _PO_BOX_RE.search(line_text):
            return None
        if _PO_LABEL_RE.search(line_text) and not re.search(r"\binv(?:oice)?\b", line_text, re.I):
            return None
        prefix_m = re.search(r"(?:inv(?:oice)?\.?\s*(?:no\.?|num(?:ber)?|#)?|no\.?|#)\s*[:._\-\s]*", line_text, re.I)
        search_start = prefix_m.end() if prefix_m else 0
        tail = line_text[search_start:]
        spaced_m = re.search(r"\b[A-Z0-9]{1,8}\s*-\s*[A-Z0-9]{1,8}(?:\s*-\s*[A-Z0-9]{1,8})?\b", tail, re.I)
        if spaced_m and re.search(r"\d", spaced_m.group(0)):
            norm = clean_extracted_value(field, spaced_m.group(0))
            if norm:
                return norm, search_start + spaced_m.start(), search_start + spaced_m.end()
        for m in INV_NUM_RE.finditer(tail):
            norm = clean_extracted_value(field, m.group(0))
            if norm:
                return norm, search_start + m.start(), search_start + m.end()
        return None

    return None


def _match_raw_in_line(field: str, line_text: str, raw_text: str) -> tuple[str, int, int] | None:
    if not line_text or not raw_text:
        return None
    if field == "total_amount" and _UNIT_PRICE_RE.search(line_text):
        return None
    if field == "invoice_number":
        if _PO_BOX_RE.search(line_text):
            return None
        if _PO_LABEL_RE.search(line_text) and not re.search(r"\binv(?:oice)?\b", line_text, re.I):
            return None

    rt = raw_text.strip()
    pos = line_text.lower().find(rt.lower())
    if pos != -1:
        sub = line_text[pos : pos + len(rt)]
        norm = clean_extracted_value(field, sub)
        if norm:
            return norm, pos, pos + len(rt)

    tokens = [re.escape(t) for t in re.split(r"[\s,.$]+", rt) if t]
    if tokens:
        pat = r"[\s,.$]*".join(tokens)
        m = re.search(pat, line_text, re.I)
        if m:
            norm = clean_extracted_value(field, m.group(0))
            if norm:
                return norm, m.start(), m.end()

    rt_norm = clean_extracted_value(field, rt)
    if rt_norm:
        typed = _extract_typed_span_from_line(field, line_text)
        if typed and canonicalize_for_eval(field, typed[0]) == canonicalize_for_eval(field, rt_norm):
            return typed

    return None


def _box_from_span(line: dict, start: int, end: int) -> list[float]:
    box = line["box"]
    text = line["text"]
    coverage = (end - start) / max(len(text), 1)
    if coverage >= 0.60:
        return box
    return clamp_box(sub_box_for_span(box, text, start, end), line["page_width"], line["page_height"])


def ground_and_extract(
    field: str,
    raw_text: str,
    line_id: int,
    lines: list[dict],
) -> tuple[str | None, dict | None, list[float] | None]:
    if not lines or (not raw_text and line_id < 0):
        return None, None, None

    if field == "invoice_number" and (_PO_BOX_RE.search(raw_text) or _PO_LABEL_RE.search(raw_text)):
        return None, None, None
    if field == "total_amount" and _UNIT_PRICE_RE.search(raw_text):
        return None, None, None

    chosen = lines[line_id] if (0 <= line_id < len(lines)) else None

    if chosen is not None:
        hit = _match_raw_in_line(field, chosen["text"], raw_text)
        if hit:
            norm, s, e = hit
            return norm, chosen, _box_from_span(chosen, s, e)

        typed = _extract_typed_span_from_line(field, chosen["text"])
        if typed:
            norm, s, e = typed
            return norm, chosen, _box_from_span(chosen, s, e)

        same_page = [ln for ln in lines if ln["page"] == chosen["page"] and ln["line_id"] != chosen["line_id"]]
        same_page.sort(key=lambda ln: abs(ln["cy_norm"] - chosen["cy_norm"]) * 2.0 + abs(ln["cx_norm"] - chosen["cx_norm"]))
        for ln in same_page[:12]:
            hit = _match_raw_in_line(field, ln["text"], raw_text)
            if hit:
                norm, s, e = hit
                return norm, ln, _box_from_span(ln, s, e)

    if raw_text:
        for ln in sorted(lines, key=lambda x: (x["page"], x["line_id"])):
            hit = _match_raw_in_line(field, ln["text"], raw_text)
            if hit:
                norm, s, e = hit
                return norm, ln, _box_from_span(ln, s, e)

    return None, None, None


def warmup_ollama(model: str):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Return empty fields."}],
        "stream": False,
        "format": LLM_RESPONSE_SCHEMA,
        "keep_alive": "15m",
        "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 256},
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    resp.raise_for_status()


def call_ollama(model: str, doc_transcript: str, timeout: int = 180) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"OCR lines:\n{doc_transcript}"},
        ],
        "stream": False,
        "format": LLM_RESPONSE_SCHEMA,
        "keep_alive": "15m",
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": 4096,
            "num_predict": 280,
        },
    }
    for attempt in range(2):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            resp.raise_for_status()
            return json.loads(resp.json()["message"]["content"])
        except requests.exceptions.Timeout:
            if attempt == 1:
                raise
    raise RuntimeError("Ollama call failed")


def has_nearby_label(line: dict, lines: list[dict], pattern: re.Pattern) -> bool:
    if pattern.search(line["text"]):
        return True
    for ln in lines:
        if ln["page"] != line["page"] or ln["line_id"] == line["line_id"]:
            continue
        same_row = abs(ln["cy_norm"] - line["cy_norm"]) <= 40
        to_left = 0 < (line["cx_norm"] - ln["cx_norm"]) <= 920
        above_close = 0 < (line["cy_norm"] - ln["cy_norm"]) <= 65 and abs(ln["cx_norm"] - line["cx_norm"]) <= 150
        if (same_row and to_left) or above_close:
            if pattern.search(ln["text"]):
                return True
    return False


def extract_document(
    doc_id: str,
    fileurl: str,
    model: str,
    ocr_engine: RapidOCR | None,
    use_cache: bool = True,
    debug: bool = False,
) -> tuple[dict, list[dict], int]:
    pages_data = run_ocr_for_pdf(doc_id, ocr_engine, use_cache=use_cache)
    lines, transcript = build_layout_lines(pages_data)

    if not lines:
        return (
            {"id": doc_id, "filename": f"{doc_id}.pdf", "fileurl": fileurl, "fields": {f: None for f in CHOSEN_FIELDS}},
            [],
            len(pages_data),
        )

    llm_out = call_ollama(model, transcript)
    if debug:
        print(f"\n[DEBUG {doc_id}] LLM raw JSON: {json.dumps(llm_out)}")

    po_line_id = int((llm_out.get("purchase_order") or {}).get("line_id", -1))

    resolved_fields: dict[str, str | None] = {f: None for f in CHOSEN_FIELDS}
    proposals: list[dict] = []

    for field in CHOSEN_FIELDS:
        entry = llm_out.get(field) or {}
        raw_text = str(entry.get("raw_text", "") or "").strip()
        try:
            line_id = int(entry.get("line_id", -1))
        except Exception:
            line_id = -1
        try:
            llm_conf = float(entry.get("confidence", 0.0))
        except Exception:
            llm_conf = 0.0

        if not raw_text:
            continue

        norm_val, matched_line, box = ground_and_extract(field, raw_text, line_id, lines)
        if norm_val is None or matched_line is None or box is None:
            continue

        # OCR-verified distractor & label guards
        if field == "invoice_number":
            if (po_line_id >= 0 and matched_line["line_id"] == po_line_id) or (
                has_nearby_label(matched_line, lines, _PO_LABEL_RE)
                and not re.search(r"\binv(?:oice)?\b", matched_line["text"], re.I)
            ):
                continue

        if field == "total_amount":
            if has_nearby_label(matched_line, lines, _DUE_OR_SUBTOTAL_RE):
                continue

        if field == "total_tax":
            if not has_nearby_label(matched_line, lines, _TAX_LABEL_RE) or _TAX_REJECT_RE.search(matched_line["text"]):
                continue

        resolved_fields[field] = norm_val
        conf = round(
            max(0.05, min(0.99, (llm_conf * 0.6 + matched_line["ocr_score"] * 0.4) if llm_conf > 0 else matched_line["ocr_score"] * 0.85)),
            4,
        )

        proposals.append({
            "proposal_id": f"{doc_id}_p{matched_line['page']}_{field}_1",
            "doc_id": doc_id,
            "field": field,
            "value": norm_val,
            "page": matched_line["page"],
            "box": box,
            "page_width": matched_line["page_width"],
            "page_height": matched_line["page_height"],
            "confidence": conf,
            "model_version": MODEL_VERSION,
        })

        occ_idx = 2
        seen_pages = {matched_line["page"]}
        for ln in lines:
            if ln["page"] in seen_pages:
                continue
            hit = _match_raw_in_line(field, ln["text"], raw_text or norm_val)
            if hit:
                _, s, e = hit
                seen_pages.add(ln["page"])
                proposals.append({
                    "proposal_id": f"{doc_id}_p{ln['page']}_{field}_{occ_idx}",
                    "doc_id": doc_id,
                    "field": field,
                    "value": norm_val,
                    "page": ln["page"],
                    "box": _box_from_span(ln, s, e),
                    "page_width": ln["page_width"],
                    "page_height": ln["page_height"],
                    "confidence": round(max(0.05, conf * 0.85), 4),
                    "model_version": MODEL_VERSION,
                })
                occ_idx += 1

    # Domain consistency check: tax cannot be >= invoice total when total > 0
    if resolved_fields["total_tax"] and resolved_fields["total_amount"]:
        try:
            tax_v = Decimal(resolved_fields["total_tax"])
            tot_v = Decimal(resolved_fields["total_amount"])
            if tot_v > 0 and tax_v >= tot_v:
                resolved_fields["total_tax"] = None
                proposals = [p for p in proposals if p["field"] != "total_tax"]
        except Exception:
            pass

    ext_record = {
        "id": doc_id,
        "filename": f"{doc_id}.pdf",
        "fileurl": fileurl,
        "fields": resolved_fields,
    }
    return ext_record, proposals, len(pages_data)


def main():
    parser = argparse.ArgumentParser(description="Run local <=4B Ollama LLM layout-grounded extractor.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--debug", action="store_true", help="Print raw LLM JSON per doc")
    args = parser.parse_args()

    split_info = load_split(args.split)
    doc_ids = split_info["ids"][: args.limit] if args.limit else split_info["ids"]
    out_dir = args.out_dir or Path(f"artifacts/{args.split}/final")
    out_dir.mkdir(parents=True, exist_ok=True)

    url_map = load_file_urls()
    ocr_engine: RapidOCR | None = None

    print(f"Warming up {args.model} on Ollama...")
    warmup_ollama(args.model)

    extractions_path = out_dir / "extractions.jsonl"
    proposals_path = out_dir / "proposals.jsonl"
    meta_out_path = out_dir / "run_meta.json"

    t0 = time.perf_counter()
    total_pages = 0
    failed_docs = 0
    total_proposals = 0

    with (
        extractions_path.open("w", encoding="utf-8") as ext_f,
        proposals_path.open("w", encoding="utf-8") as prop_f,
    ):
        for doc_id in tqdm(doc_ids, desc=f"{args.model} extractor ({args.split})"):
            fileurl = url_map.get(doc_id, fallback_url(doc_id))
            cache_file = Path("data/raw/ocr_cache") / f"{doc_id}_{RENDER_DPI}dpi.json"
            if (args.no_cache or not cache_file.exists()) and ocr_engine is None:
                ocr_engine = RapidOCR()

            try:
                ext_rec, props, n_pages = extract_document(
                    doc_id, fileurl, args.model, ocr_engine, use_cache=not args.no_cache, debug=args.debug
                )
                total_pages += n_pages
                ext_f.write(json.dumps(ext_rec) + "\n")
                for p in props:
                    prop_f.write(json.dumps(p) + "\n")
                total_proposals += len(props)
            except Exception as exc:
                failed_docs += 1
                err_rec = {
                    "id": doc_id,
                    "filename": f"{doc_id}.pdf",
                    "fileurl": fileurl,
                    "fields": {f: None for f in CHOSEN_FIELDS},
                    "error": str(exc),
                }
                ext_f.write(json.dumps(err_rec) + "\n")

    elapsed = round(time.perf_counter() - t0, 2)
    run_meta = {
        "split": args.split,
        "limit": args.limit,
        "model": args.model,
        "model_version": MODEL_VERSION,
        "docs_processed": len(doc_ids),
        "pages_processed": total_pages,
        "failed_docs": failed_docs,
        "total_proposals": total_proposals,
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