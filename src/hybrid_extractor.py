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
    dedup_and_resolve,
    extract_candidates_from_page,
    fallback_url,
    load_file_urls,
    run_ocr_for_pdf,
    sub_box_for_span,
)
from src.split import load_split

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:3b"
MODEL_VERSION = "hybrid_rapidocr_qwen2.5_3b_v2"
LLM_CACHE_DIR = Path("data/raw/llm_cache")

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

For each field, copy ONLY the VALUE substring (NOT the label) into `raw_text` verbatim from the OCR line, then give its integer `line_id` and `confidence` (0.0-1.0).
If absent, return raw_text="", line_id=-1, confidence=0.0. Keep `raw_text` short (under 30 chars). Never invent values.

Rules:
- invoice_number: Invoice number/ID ONLY (e.g., "17795", "309445389", "9900001-IN", "0-903-7", "CO - 06"). Put Purchase Order / Your Order numbers in `purchase_order`. Ignore P.O. Box, addresses, phone/fax, account IDs, dates.
- purchase_order: Purchase Order / P.O. / Your Order Number.
- invoice_date: Main invoice/billing date (often top/header, sometimes unlabeled like "May 31, 1990" or "12/16/88"). Ignore due dates, ship/order dates, service periods.
- due_date: ONLY if explicitly labeled "Due Date", "Date Due", "Payment Due", or "Pay By". Usually absent ("").
- total_amount: Explicit invoice total ("Total", "Invoice Total", "Grand Total", "Total Amount", "Total Charges", "Net Total").
  * Put "Amount Due", "Total Due", "Balance Due", or "Please Pay" in `amount_due`, NOT here.
  * NEVER pick Subtotals, unit prices ("$17.97 each"), or single line items.
- amount_due: Explicit "Amount Due", "Total Due", "Balance Due", or "Please Pay" amount.
- total_tax: Explicit numeric tax amount on a Tax / Sales Tax / State Tax / VAT line (including ".00" or "0.00"). Ignore tax rates ("6%"), tax IDs, or "Tax Exempt" with no dollar amount.

Prefer Page 1 header/summary lines when repeated across pages."""

_KEYWORD_HINT_RE = re.compile(
    r"inv(?:oice)?|date|due|total|tax|amount|balance|pay|bill|order|p\.?o\.?|no\.?|#|summary|\$\s*\d|\d+[.,]\d{2}|\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}",
    re.I,
)
_PO_BOX_RE = re.compile(r"\b(?:p\.?\s*o\.?\s*box|post\s+office|box\s+\d+|street|ave|blvd|suite|tel|fax|phone)\b", re.I)
_PO_LABEL_RE = re.compile(r"\b(?:purchase\s*order|your\s*order|p\.?\s*o\.?\s*(?:no\.?|num(?:ber)?|#)|order\s*(?:no\.?|num(?:ber)?|#))\b", re.I)
_INV_LABEL_RE = re.compile(r"\binv(?:oice)?\.?\s*(?:no\.?|num(?:ber)?|#)\b|\bbill\s*(?:no\.?|#)\b", re.I)
_DUE_DATE_LABEL_RE = re.compile(r"\b(?:due\s*date|date\s*due|payment\s*due|pay\s*by)\b", re.I)
_DUE_OR_SUBTOTAL_RE = re.compile(
    r"\b(?:amount\s*due|total\s*due|balance\s*due|please\s*pay|pay\s*this\s*amount|sub[\s\-]*total)\b",
    re.I,
)
_TOTAL_LABEL_RE = re.compile(r"\b(?:invoice\s*total|grand\s*total|total\s*amount|total\s*charges|net\s*total|total)\b", re.I)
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
_INV_PREFIX_RE = re.compile(
    r"^(?:inv(?:oice)?\.?\s*(?:no\.?|num(?:ber)?|#)?|no\.?|#)\s*[:._\-\s]*",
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


def pad_ocr_box(box: list[float], w: int, h: int) -> list[float]:
    """Clamps OCR box directly without artificial vertical bloat."""
    return clamp_box(box, w, h)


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
        fixed = _INV_PREFIX_RE.sub("", cand)
        fixed = re.sub(r"\s*-\s*", "-", fixed)
        fixed = re.sub(r"^[._:\-#\s]+", "", fixed)
        norm = normalize_field(field, fixed)
        if not norm or len(norm) < 2 or _PO_BOX_RE.search(norm) or _PO_LABEL_RE.search(norm):
            return None
        if re.fullmatch(r"\d+\.\d{2}", norm):
            return None
        return norm

    return normalize_field(field, cand)


def _refine_value_span(field: str, line_text: str, s: int, e: int) -> tuple[int, int]:
    sub = line_text[s:e]
    if field in {"invoice_date", "due_date"}:
        m = _FLEX_DATE_RE.search(sub)
        if m:
            return s + m.start(), s + m.end()
    elif field in {"total_amount", "total_tax"}:
        matches = list(_FLEX_MONEY_RE.finditer(sub))
        if matches:
            m = matches[-1]
            return s + m.start(), s + m.end()
    elif field == "invoice_number":
        pm = _INV_PREFIX_RE.match(sub)
        if pm:
            s += pm.end()
            sub = line_text[s:e]
        ltrim = len(sub) - len(sub.lstrip(" :._#"))
        rtrim = len(sub) - len(sub.rstrip(" :.,;"))
        if s + ltrim < e - rtrim:
            s += ltrim
            e -= rtrim
    return s, e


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
        s, e = _refine_value_span(field, line_text, pos, pos + len(rt))
        norm = clean_extracted_value(field, line_text[s:e])
        if norm:
            return norm, s, e

    rt_clean = _INV_PREFIX_RE.sub("", rt).strip() if field == "invoice_number" else rt
    if rt_clean and rt_clean != rt:
        pos2 = line_text.lower().find(rt_clean.lower())
        if pos2 != -1:
            s, e = _refine_value_span(field, line_text, pos2, pos2 + len(rt_clean))
            norm = clean_extracted_value(field, line_text[s:e])
            if norm:
                return norm, s, e

    tokens = [re.escape(t) for t in re.split(r"[\s,.$]+", rt_clean) if t]
    if tokens:
        pat = r"[\s,.$]*".join(tokens)
        m = re.search(pat, line_text, re.I)
        if m:
            s, e = _refine_value_span(field, line_text, m.start(), m.end())
            norm = clean_extracted_value(field, line_text[s:e])
            if norm:
                return norm, s, e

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
    if coverage >= 0.85:
        raw_box = box
    else:
        raw_box = sub_box_for_span(box, text, start, end)
    return pad_ocr_box(raw_box, line["page_width"], line["page_height"])


def has_same_row_label(line: dict, lines: list[dict], pattern: re.Pattern) -> bool:
    if pattern.search(line["text"]):
        return True
    for ln in lines:
        if ln["page"] != line["page"] or ln["line_id"] == line["line_id"]:
            continue
        same_row = abs(ln["cy_norm"] - line["cy_norm"]) <= 28
        to_left = 0 < (line["cx_norm"] - ln["cx_norm"]) <= 920
        if same_row and to_left and pattern.search(ln["text"]):
            return True
    return False


def has_nearby_label(line: dict, lines: list[dict], pattern: re.Pattern) -> bool:
    if has_same_row_label(line, lines, pattern):
        return True
    for ln in lines:
        if ln["page"] != line["page"] or ln["line_id"] == line["line_id"]:
            continue
        above_close = 0 < (line["cy_norm"] - ln["cy_norm"]) <= 55 and abs(ln["cx_norm"] - line["cx_norm"]) <= 140
        if above_close and pattern.search(ln["text"]):
            return True
    return False


def _score_occurrence_location(field: str, line: dict, lines: list[dict], preferred_line_id: int) -> float:
    """Ranks duplicate occurrences by Page 1 preference, LLM exact line_id, same-row labels, and layout."""
    score = 0.0
    if line["page"] == 1:
        score += 5.0
    if line["line_id"] == preferred_line_id:
        score += 4.0

    if field == "total_amount":
        if has_same_row_label(line, lines, _TOTAL_LABEL_RE) and not has_same_row_label(line, lines, _DUE_OR_SUBTOTAL_RE):
            score += 3.0
        elif has_nearby_label(line, lines, _TOTAL_LABEL_RE) and not has_nearby_label(line, lines, _DUE_OR_SUBTOTAL_RE):
            score += 1.5
        score += 1.0 * (line["cy_norm"] / 1000.0) + 0.5 * (line["cx_norm"] / 1000.0)
    elif field == "total_tax":
        if has_same_row_label(line, lines, _TAX_LABEL_RE):
            score += 3.5
        elif has_nearby_label(line, lines, _TAX_LABEL_RE):
            score += 1.0
        score += 0.5 * (line["cy_norm"] / 1000.0)
    elif field == "invoice_number":
        if has_same_row_label(line, lines, _INV_LABEL_RE):
            score += 3.0
        elif has_nearby_label(line, lines, _INV_LABEL_RE):
            score += 1.5
        score += 0.8 * (1.0 - line["cy_norm"] / 1000.0)
    elif field == "due_date":
        if has_same_row_label(line, lines, _DUE_DATE_LABEL_RE):
            score += 3.0
        elif has_nearby_label(line, lines, _DUE_DATE_LABEL_RE):
            score += 1.5
    elif field == "invoice_date":
        score += 0.8 * (1.0 - line["cy_norm"] / 1000.0)

    return score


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
    norm_target: str | None = None

    if chosen is not None:
        hit = _match_raw_in_line(field, chosen["text"], raw_text)
        if hit:
            norm_target = hit[0]
        else:
            typed = _extract_typed_span_from_line(field, chosen["text"])
            if typed:
                norm_target = typed[0]
    if norm_target is None:
        norm_target = clean_extracted_value(field, raw_text)
    if norm_target is None:
        return None, None, None

    canon_target = canonicalize_for_eval(field, norm_target)

    matches = []
    for ln in lines:
        hit = _match_raw_in_line(field, ln["text"], raw_text)
        if hit and canonicalize_for_eval(field, hit[0]) == canon_target:
            matches.append((ln, hit[0], hit[1], hit[2]))
            continue
        typed = _extract_typed_span_from_line(field, ln["text"])
        if typed and canonicalize_for_eval(field, typed[0]) == canon_target:
            matches.append((ln, typed[0], typed[1], typed[2]))

    if not matches:
        return None, None, None

    best_ln, best_val, s, e = max(
        matches,
        key=lambda item: _score_occurrence_location(field, item[0], lines, line_id),
    )
    return best_val, best_ln, _box_from_span(best_ln, s, e)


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


def call_ollama_cached(doc_id: str, model: str, doc_transcript: str, use_llm_cache: bool = True, timeout: int = 180) -> dict:
    safe_model = re.sub(r"[^A-Za-z0-9_.-]", "_", model)
    cache_file = LLM_CACHE_DIR / f"{doc_id}_{safe_model}_v2.json"
    if use_llm_cache and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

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
            "num_predict": 640,
        },
    }
    for attempt in range(2):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            resp.raise_for_status()
            parsed = json.loads(resp.json()["message"]["content"])
            if use_llm_cache:
                LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(parsed), encoding="utf-8")
            return parsed
        except (requests.exceptions.Timeout, json.JSONDecodeError):
            if attempt == 1:
                raise
    raise RuntimeError("Ollama call failed")


def get_rule_candidates_by_field(doc_id: str, pages_data: list[dict]) -> dict[str, list[dict]]:
    all_cands = []
    for pdata in pages_data:
        all_cands.extend(extract_candidates_from_page(doc_id, pdata))
    _, rule_props = dedup_and_resolve(doc_id, all_cands)

    by_field: dict[str, list[dict]] = {f: [] for f in CHOSEN_FIELDS}
    for p in rule_props:
        p = dict(p)
        p["box"] = pad_ocr_box(p["box"], p["page_width"], p["page_height"])
        by_field[p["field"]].append(p)
    # Prefer Page 1 candidates first when confidence is comparable
    for f in by_field:
        by_field[f].sort(key=lambda p: (0 if p["page"] == 1 else 1, -(p["confidence"] or 0.0)))
    return by_field


def extract_document(
    doc_id: str,
    fileurl: str,
    model: str,
    ocr_engine: RapidOCR | None,
    use_cache: bool = True,
    use_llm_cache: bool = True,
) -> tuple[dict, list[dict], int]:
    pages_data = run_ocr_for_pdf(doc_id, ocr_engine, use_cache=use_cache)
    lines, transcript = build_layout_lines(pages_data)

    if not lines:
        return (
            {"id": doc_id, "filename": f"{doc_id}.pdf", "fileurl": fileurl, "fields": {f: None for f in CHOSEN_FIELDS}},
            [],
            len(pages_data),
        )

    rule_by_field = get_rule_candidates_by_field(doc_id, pages_data)

    llm_out = call_ollama_cached(doc_id, model, transcript, use_llm_cache=use_llm_cache)
    po_line_id = int((llm_out.get("purchase_order") or {}).get("line_id", -1))

    llm_by_field: dict[str, dict | None] = {f: None for f in CHOSEN_FIELDS}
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

        if field == "due_date":
            if not has_nearby_label(matched_line, lines, _DUE_DATE_LABEL_RE):
                continue

        conf = round(
            max(0.05, min(0.99, (llm_conf * 0.6 + matched_line["ocr_score"] * 0.4) if llm_conf > 0 else matched_line["ocr_score"] * 0.85)),
            4,
        )
        llm_by_field[field] = {
            "value": norm_val,
            "raw_text": raw_text,
            "page": matched_line["page"],
            "box": box,
            "page_width": matched_line["page_width"],
            "page_height": matched_line["page_height"],
            "confidence": conf,
            "line": matched_line,
        }

    resolved_fields: dict[str, str | None] = {f: None for f in CHOSEN_FIELDS}
    proposals: list[dict] = []

    for field in CHOSEN_FIELDS:
        rule_top = rule_by_field[field][0] if rule_by_field[field] else None
        llm_top = llm_by_field[field]

        chosen: dict | None = None
        if rule_top is not None and llm_top is not None:
            rv = canonicalize_for_eval(field, rule_top["value"])
            lv = canonicalize_for_eval(field, llm_top["value"])
            if rv == lv:
                chosen = dict(llm_top if llm_top["page"] <= rule_top["page"] else rule_top)
                chosen["confidence"] = round(min(0.99, max(rule_top["confidence"], llm_top["confidence"]) + 0.08), 4)
            else:
                if field in {"invoice_number", "due_date"}:
                    if field == "invoice_number" and rv and lv and rv in lv and len(lv) > len(rv):
                        chosen = dict(llm_top)
                    elif rule_top["confidence"] >= 0.72:
                        chosen = dict(rule_top)
                    else:
                        chosen = dict(llm_top)
                else:
                    chosen = dict(llm_top)
        elif llm_top is not None:
            chosen = dict(llm_top)
        elif rule_top is not None:
            min_conf = 0.72 if field in {"total_amount", "total_tax"} else 0.50
            if rule_top["confidence"] >= min_conf:
                chosen = dict(rule_top)

        if chosen is None:
            continue

        # If chosen came from Page 2+ but the exact same value also exists on Page 1, anchor primary on Page 1
        if chosen["page"] > 1:
            raw_hint = chosen.get("raw_text") or chosen["value"]
            canon_val = canonicalize_for_eval(field, chosen["value"])
            p1_matches = []
            for ln in lines:
                if ln["page"] != 1:
                    continue
                hit = _match_raw_in_line(field, ln["text"], raw_hint)
                if hit and canonicalize_for_eval(field, hit[0]) == canon_val:
                    p1_matches.append((ln, hit[1], hit[2]))
                    continue
                typed = _extract_typed_span_from_line(field, ln["text"])
                if typed and canonicalize_for_eval(field, typed[0]) == canon_val:
                    p1_matches.append((ln, typed[1], typed[2]))
            if p1_matches:
                best_p1, s, e = max(
                    p1_matches,
                    key=lambda item: _score_occurrence_location(field, item[0], lines, -1),
                )
                chosen = dict(chosen)
                chosen["page"] = 1
                chosen["box"] = _box_from_span(best_p1, s, e)
                chosen["page_width"] = best_p1["page_width"]
                chosen["page_height"] = best_p1["page_height"]

        resolved_fields[field] = chosen["value"]
        proposals.append({
            "proposal_id": f"{doc_id}_p{chosen['page']}_{field}_1",
            "doc_id": doc_id,
            "field": field,
            "value": chosen["value"],
            "page": chosen["page"],
            "box": chosen["box"],
            "page_width": chosen["page_width"],
            "page_height": chosen["page_height"],
            "confidence": chosen["confidence"],
            "model_version": MODEL_VERSION,
        })

        occ_idx = 2
        seen_pages = {chosen["page"]}
        raw_hint = chosen.get("raw_text") or chosen["value"]
        for ln in lines:
            if ln["page"] in seen_pages:
                continue
            hit = _match_raw_in_line(field, ln["text"], raw_hint)
            if hit and canonicalize_for_eval(field, hit[0]) == canonicalize_for_eval(field, chosen["value"]):
                seen_pages.add(ln["page"])
                proposals.append({
                    "proposal_id": f"{doc_id}_p{ln['page']}_{field}_{occ_idx}",
                    "doc_id": doc_id,
                    "field": field,
                    "value": chosen["value"],
                    "page": ln["page"],
                    "box": _box_from_span(ln, hit[1], hit[2]),
                    "page_width": ln["page_width"],
                    "page_height": ln["page_height"],
                    "confidence": round(max(0.05, chosen["confidence"] * 0.85), 4),
                    "model_version": MODEL_VERSION,
                })
                occ_idx += 1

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
    parser = argparse.ArgumentParser(description="Run hybrid RapidOCR spatial anchors + <=4B Qwen2.5-3B extractor.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true", help="Disable OCR cache")
    parser.add_argument("--no-llm-cache", action="store_true", help="Disable LLM response cache")
    args = parser.parse_args()

    split_info = load_split(args.split)
    doc_ids = split_info["ids"][: args.limit] if args.limit else split_info["ids"]
    out_dir = args.out_dir or Path(f"artifacts/{args.split}/final")
    out_dir.mkdir(parents=True, exist_ok=True)

    url_map = load_file_urls()
    ocr_engine: RapidOCR | None = None

    safe_model = re.sub(r"[^A-Za-z0-9_.-]", "_", args.model)
    needs_llm = args.no_llm_cache or any(
        not (LLM_CACHE_DIR / f"{doc_id}_{safe_model}_v2.json").exists() for doc_id in doc_ids
    )
    if needs_llm:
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
        for doc_id in tqdm(doc_ids, desc=f"Hybrid {args.model} ({args.split})"):
            fileurl = url_map.get(doc_id, fallback_url(doc_id))
            cache_file = Path("data/raw/ocr_cache") / f"{doc_id}_{RENDER_DPI}dpi.json"
            if (args.no_cache or not cache_file.exists()) and ocr_engine is None:
                ocr_engine = RapidOCR()

            try:
                ext_rec, props, n_pages = extract_document(
                    doc_id,
                    fileurl,
                    args.model,
                    ocr_engine,
                    use_cache=not args.no_cache,
                    use_llm_cache=not args.no_llm_cache,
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
        "used_llm_cache": not args.no_llm_cache,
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