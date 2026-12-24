# Data Contracts — INV-CDIP Invoice Extraction

This document defines the dataset split, target field boundaries, normalization rules, evaluation protocol, and JSON Schema contracts enforced across `cmul8-invoice-extraction`.

## 1. Dataset & Frozen Split

- **Source corpus:** 350 PDF documents from the UCSF Industry Documents archive (INV-CDIP invoice subset, `https://www.industrydocuments.ucsf.edu/docs/<doc_id>`).
- **Split strategy:** Deterministic **200 dev / 150 test** split grouped across **304 clusters** to prevent duplicate/near-duplicate invoice leakage between splits.
- **Frozen manifest SHA-256:** `f6052dd6ed5161a6260ee93bb927115efa8f3daee769d1b9fe3a7bd08fb7b205`
- **Held-out test volume:** 150 documents, 250 rendered pages (200 DPI baseline render scale), 443 present ground-truth field instances:

| Field | Present GT (`test`) | Absent GT (test, 150 − Present GT) |
| :--- | :---: | :---: |
| `invoice_number` | 144 | 6 |
| `invoice_date` | 146 | 4 |
| `due_date` | 25 | 125 |
| `total_amount` | 105 | 45 |
| `total_tax` | 23 | 127 |
| **Total** | **443** | **307** |

## 2. Target Fields & Semantic Boundaries

Five fields are extracted and evaluated. Values that are absent from the document remain `null` / omitted rather than imputed from payment terms or neighboring labels.

| Field | In Scope | Explicitly Excluded / Distractors | Canonical Format |
| :--- | :--- | :--- | :--- |
| `invoice_number` | Explicit invoice identifiers (`INVOICE #`, `Invoice No.`, `Invoice:`) | Bates stamps (e.g., `TI15361600`, `2030394022`), purchase order numbers, customer/account/voucher numbers, leaked label prefixes | String with leading label text stripped (e.g., `22981`, `04T44636`, `PR09011327`, `5-075-57293`) |
| `invoice_date` | Explicit invoice issue date (`INVOICE DATE`, `DATE` in invoice header) | Print dates, `PERIOD ENDING` / `WEEK ENDING` / `Period-From`/`Period-To`, `DATE ORDERED`, `RECEIVED` stamps, handwritten approval dates, credit memo `DATE` when `INVOICE DATE` is present | ISO-8601 `YYYY-MM-DD` (e.g., `1999-09-01`) |
| `due_date` | Explicit calendar due dates (`DUE DATE`, `TOTAL AMOUNT DUE BY`) | Relative terms such as `NET 30`, `NET 10`, `Upon Receipt`, `NET DUE` | ISO-8601 `YYYY-MM-DD` (e.g., `1985-10-08`) |
| `total_amount` | Explicit invoice totals (`TOTAL`, `TOTAL INVOICE`, `Invoice Amount>>>>`, `JOB TOTAL`, `TOTAL REMITTANCE`, `TOTAL CREDIT`) | Values explicitly labeled `TOTAL DUE`, `AMOUNT DUE`, `TOTAL AMOUNT DUE`, `TOTAL AMOUNT DUE BY` (reserved for INV-CDIP's separate `amount_due` field); pre-tax `SUBTOTAL` / `NET AMOUNT` / line-item rows / `NET BILL` when an explicit `TOTAL INVOICE` row exists | Decimal string stripped of `$` and commas, 2 decimal places (e.g., `1250.00`) |
| `total_tax` | Explicit tax totals (`TAX`, `SALES TAX`, `SALES TAX INCURRED`, `SALES TAXES / STATE`), including explicit `0.00` entries | Blank tax rows, pre-tax subtotals, total-due stub amounts | Decimal string stripped of `$` and commas, 2 decimal places (e.g., `0.00`, `41.25`) |

## 3. Bounding-Box & Evaluation Contract

- **Coordinates:** Axis-aligned `[x1, y1, x2, y2]` pixel boxes relative to the rendered page image dimensions (observed task page widths in dev review range roughly 1653–2516 px).
- **Value-only match:** Predicted normalized value matches ground-truth normalized value.
- **Joint match (value + location):** Value matches **and** predicted box overlaps the ground-truth box on the matching page at **`IoU >= 0.5`**.
- **Disagreement record types observed in `reports/test_final_disagreements.jsonl`:**
  - `false_positive_absent_gt` — prediction emitted where `gt_norm` is `null` (`iou: null`).
  - `value_ok_bad_box` — `pred_norm == gt_norm`, but `iou < 0.5` (includes `iou: 0.0` matches on duplicate values elsewhere on the page).

## 4. Schema-Validated Artifacts

All JSONL artifacts are validated using `uv run python -m src.validate <artifact.jsonl> <schema.json>`:

| Artifact | Schema | Verified Frozen Record Count |
| :--- | :--- | :---: |
| `artifacts/test/final/extractions.jsonl` | `schemas/extraction_record.schema.json` | 150 |
| `artifacts/test/final/proposals.jsonl` | `schemas/grounded_proposal.schema.json` | 481 |
| `artifacts/label_studio/review_changelog.jsonl` | `schemas/review_change.schema.json` | 62 |

Refer directly to the JSON Schema files under `schemas/` as the canonical field-by-field contract for `extraction_record.schema.json` and `grounded_proposal.schema.json`.

### `review_change.schema.json` Fields

Each line in `artifacts/label_studio/review_changelog.jsonl` logs one atomic human-in-the-loop review outcome:

- `task_id` — Label Studio task integer ID
- `doc_id` — UCSF document ID
- `page` — 1-indexed page number
- `field` — one of the five target field names
- `proposal_id` — source model proposal ID (`null` when `action == "added"`)
- `action` — one of `"accepted"`, `"corrected"`, `"added"`, `"rejected"`
- `before` — `{"value": str, "box": [x1, y1, x2, y2]}` or `null` (for `"added"`)
- `after` — `{"value": str, "box": [x1, y1, x2, y2]}` or `null` (for `"rejected"`)
- `iou_before_after` — float IoU between `before.box` and `after.box` (or `null` when absent)
- `updated_at` — ISO-8601 UTC timestamp