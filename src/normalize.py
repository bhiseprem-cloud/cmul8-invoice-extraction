import re
from decimal import Decimal, InvalidOperation
from dateutil import parser as date_parser

# Maps our canonical schema field names to INV-CDIP ground-truth JSON labels
CANONICAL_TO_GT_LABEL = {
    "invoice_number": "Invoice_number",
    "invoice_date": "Invoice_date",
    "due_date": "due_date",
    "total_amount": "total_amount",
    "total_tax": "total_tax_amount",
}

CHOSEN_FIELDS = list(CANONICAL_TO_GT_LABEL.keys())

_TWO_DIGIT_YEAR_RE = re.compile(r"(?:^|\D)(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2})(?:\D|$)")
_MONEY_CLEAN_RE = re.compile(r"[^0-9.\-]")


def normalize_date(raw: str | None) -> str | None:
    if not raw:
        return None
    text = raw.strip().strip(":;,. ")
    if not text:
        return None
    try:
        # INV-CDIP invoices are US documents (MM/DD/YY)
        dt = date_parser.parse(text, dayfirst=False, fuzzy=False)
    except Exception:
        return None

    # Guard against 2-digit legacy years (e.g., '68 -> 2068 instead of 1968)
    if _TWO_DIGIT_YEAR_RE.search(text) and dt.year > 2025:
        dt = dt.replace(year=dt.year - 100)

    if not (1940 <= dt.year <= 2026):
        return None
    return dt.strftime("%Y-%m-%d")


def normalize_amount(raw: str | None) -> str | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None

    negative = text.startswith("(") and text.endswith(")")
    cleaned = text.replace(",", "").replace("$", "").replace("USD", "").strip("() ")
    # Handle OCR spaces inside decimal numbers like "123 . 45" or ".00"
    cleaned = re.sub(r"\s+", "", cleaned)
    if cleaned.startswith("."):
        cleaned = "0" + cleaned

    cleaned = _MONEY_CLEAN_RE.sub("", cleaned)
    if not cleaned or cleaned in {"-", ".", "-."}:
        return None
    if cleaned.count(".") > 1:
        return None

    try:
        val = Decimal(cleaned)
    except InvalidOperation:
        return None

    if negative and val > 0:
        val = -val
    return f"{val:.2f}"


def normalize_invoice_number(raw: str | None) -> str | None:
    if not raw:
        return None
    text = raw.strip()
    # Strip accidental leading label prefixes
    text = re.sub(r"^(?:inv(?:oice)?\.?\s*(?:no\.?|num(?:ber)?|#)?|no\.?|#)\s*[:#\-]?\s*", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" :;.,")
    if not text:
        return None
    return text


def normalize_field(field: str, raw: str | None) -> str | None:
    if raw is None:
        return None
    if field in {"invoice_date", "due_date"}:
        return normalize_date(raw)
    if field in {"total_amount", "total_tax"}:
        return normalize_amount(raw)
    if field == "invoice_number":
        return normalize_invoice_number(raw)
    return raw.strip() or None


def canonicalize_for_eval(field: str, raw: str | None) -> str | None:
    """Strict canonical form used by src/evaluate.py for both GT and predictions."""
    norm = normalize_field(field, raw)
    if norm is None:
        return None
    if field == "invoice_number":
        # Case-insensitive and ignore internal spaces for fair identifier comparison
        return re.sub(r"\s+", "", norm).upper()
    return norm