# Data Contracts

This document defines the file formats, schemas, coordinate conventions, normalization rules, and validation commands used across the invoice extraction pipeline.

---

## 1. Frozen Split Manifest (`data/split_manifest.json`)

Assigns all 350 labeled INV-CDIP documents to exactly one split without inspecting ground-truth annotations:

- **Development (`dev_ids`):** 200 unique document IDs
- **Test (`test_ids`):** 150 unique document IDs
- **Integrity Guarantees:** Zero overlap, no duplicates, full coverage of all 350 IDs, enforced at runtime by `src/split.py`.
- **Selection & Grouping:** Page-1 perceptual hashing (`imagehash.phash`, Hamming distance <= 8) grouped 65 near-duplicate documents into 19 intact clusters (304 clusters total; largest cluster = 17) prior to splitting with `seed = 42`. Remaining singletons were stratified by page count (single-page vs. multi-page) and page-1 grayscale contrast terciles.
- **Auditability:** Every pipeline run logs the manifest's SHA-256 hash (`f6052dd6ed51...`) and current Git commit hash.

---

## 2. Extraction Records JSONL

- **Schema:** `schemas/extraction_record.schema.json`
- **Format:** JSON Lines (`.jsonl`) — one complete JSON object per line, one record per PDF, covering all pages. No outer array and no trailing commas between lines.
- **Required Top-Level Keys:** `id`, `filename`, `fileurl`, `fields` (plus optional `error` string for failed documents).
- **Chosen Fields (`fields`):** Every record must include all 5 keys from `artifacts/chosen_fields.json`:
  - `invoice_number` (`string | null`)
  - `invoice_date` (`string | null`)
  - `due_date` (`string | null`)
  - `total_amount` (`string | null`)
  - `total_tax` (`string | null`)
- **Failed Documents:** Retained in the JSONL file with all field values set to `null` and a non-empty `error` message describing the failure.

### Value Formatting & Multi-Page Resolution Rules
- **Dates (`invoice_date`, `due_date`):** Normalized to ISO-8601 `YYYY-MM-DD` (when day/month/year are parseable).
- **Monetary Amounts (`total_amount`, `total_tax`):** Numeric strings with two decimal places and no currency symbols or thousands separators (e.g., `"1234.50"`).
- **Identifiers (`invoice_number`):** Trimmed of leading/trailing whitespace and surrounding label prefixes (e.g., `"INV-1024"`).
- **Repeated Values & Multi-Page PDFs:** All pages of a PDF are processed and every candidate occurrence is preserved in Grounded Proposals. Document-level field values in Extraction JSONL are resolved from page-level proposals by selecting the highest-confidence/highest-priority candidate per field (e.g., final-page summary totals for `total_amount`/`total_tax` and page-1 header values for `invoice_number`/`invoice_date`).

---

## 3. Grounded Proposals JSONL

- **Schema:** `schemas/grounded_proposal.schema.json`
- **Format:** JSON Lines (`.jsonl`) stored separately from Extraction JSONL. Keeps **all** proposed occurrences across all pages.
- **Required Keys:**
  - `proposal_id` (unique string identifier, e.g., `<doc_id>_p<page>_<field>_<idx>`)
  - `doc_id` (INV-CDIP document ID)
  - `field` (one of the 5 chosen field names)
  - `value` (extracted string value)
  - `page` (**1-indexed** integer, `page >= 1`)
  - `box` (`[x1, y1, x2, y2]` in **page-image pixels** at the rendered DPI)
  - `page_width`, `page_height` (rendered page-image dimensions in pixels)
  - `model_version` (identifier of the OCR rule set or model version)
  - `confidence` (`number | null`, range `[0.0, 1.0]`)

### Coordinate Conventions & Conversions
- **Internal Grounded Format:** Absolute pixels `[x1, y1, x2, y2]` on the rendered page image (`width = W`, `height = H`, origin at top-left).
- **To Label Studio Percentage Format (`0–100`):**
  - `x = (x1 / W) * 100`
  - `y = (y1 / H) * 100`
  - `width = ((x2 - x1) / W) * 100`
  - `height = ((y2 - y1) / H) * 100`
- **To Reference (INV-CDIP Ground Truth) Coordinates:** Reference annotations store `[xmin, ymin, xmax, ymax]` at 200 DPI page-1 render scale. When rendered at a different DPI, boxes are rescaled linearly by `(ref_width / W, ref_height / H)` before computing IoU.

---

## 4. Label Studio Imports, Reviewed Exports, & Review Change Logs

*(Schemas and concrete examples to be finalized on Day 3 once Label Studio review artifacts are generated.)*

- **Label Studio Imports (`schemas/label_studio_import.schema.json`):** Task JSON linking each page image to pre-annotated `predictions` converted into Label Studio rectangle + text regions.
- **Reviewed Exports (`schemas/label_studio_export.schema.json`):** Raw JSON exported from Label Studio after human review, stored separately from original proposals.
- **Review Change Logs (`schemas/review_change.schema.json`):** JSONL diff linking `task_id`, `proposal_id` (or `null` for newly added fields), `doc_id`, `page`, and `field` to reviewer `action` (`accepted`, `rejected`, `corrected`, `added`), with `before` and `after` values and pixel boxes.

---

## 5. Artifact & Output Directory Separation

| Artifact Type | Path |
| :--- | :--- |
| Frozen split manifest | `data/split_manifest.json` |
| Chosen fields | `artifacts/chosen_fields.json` |
| Dev baseline outputs | `artifacts/dev/baseline/` |
| Dev final outputs | `artifacts/dev/final/` |
| Label Studio config, imports, exports, change log | `artifacts/label_studio/` |
| Test baseline predictions (frozen) | `artifacts/test/baseline/` |
| Test final predictions (frozen) | `artifacts/test/final/` |
| Evaluation reports & per-doc disagreements | `reports/` |

---

## 6. Validation Command

Validate any JSONL artifact against its JSON Schema using `uv`:

```bash
uv run python -m src.validate <path/to/file.jsonl> <path/to/schema.json>
```

Examples:

```bash
uv run python -m src.validate artifacts/dev/baseline/extractions.jsonl schemas/extraction_record.schema.json
uv run python -m src.validate artifacts/dev/baseline/proposals.jsonl schemas/grounded_proposal.schema.json
```

---

## 7. Real Examples

*(To be populated on Days 2–3 with real records from your dev extractions, grounded proposals, Label Studio import/export, and review change log.)*