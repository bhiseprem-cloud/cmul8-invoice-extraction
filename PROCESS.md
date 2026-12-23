# Process Log

## Key Audit Milestones
- **Split created & frozen:** 2026-12-22 (commit `0b609cf`, `data/split_manifest.json`, SHA-256 prefix `f6052dd6ed51`) — committed before inspecting any ground-truth annotations or running extraction experiments.
- **Solution frozen:** *(TBD — Day 3)*
- **Test set first evaluated:** *(TBD — Day 4)*

---

## Day 1 — 2026-12-22

### Time Spent
- ~2.0 hours (0.5h reading requirements & scoping; 1.5h `uv` setup, debugging/rewriting the INV-CDIP downloader, freezing the 200/150 split, and defining schemas/data contracts)

### Plan
- Initialize a reproducible `uv` repository with the required folder structure.
- Download all 350 labeled INV-CDIP documents without inspecting ground-truth annotations.
- Select and lock 5 target extraction fields.
- Run an upfront near-duplicate grouping pass and freeze the 200 dev / 150 test split manifest in code and Git.
- Define initial JSON Schemas, validation CLI, and `DATA_CONTRACTS.md`.

### Achievements
- Initialized `uv` project (Python 3.11) with locked dependencies (`pyproject.toml`, `uv.lock`) and `.gitignore` excluding `data/raw/`, `.venv/`, and `.env`.
- Built a cross-platform multi-threaded PDF downloader (`src/download_data.py`) and downloaded all **350/350** multi-page INV-CDIP PDFs cleanly (`4m 02s`).
- Locked 5 fields (`invoice_number`, `invoice_date`, `due_date`, `total_amount`, `total_tax`) with rationale in `artifacts/chosen_fields.json`.
- Built `src/build_split.py` and froze `data/split_manifest.json` (`seed = 42`, SHA-256 prefix `f6052dd6ed51`), enforced at runtime by `src/split.py`.
- Created initial data contracts (`DATA_CONTRACTS.md`), schemas (`schemas/extraction_record.schema.json`, `schemas/grounded_proposal.schema.json`), and validator (`src/validate.py`).

### Experiments, Unsuccessful Attempts, & Blockers
1. **Nested clone path:** Cloning `salesforce/inv-cdip` from inside `data/raw/inv-cdip` created a double-nested path (`data/raw/inv-cdip/data/raw/inv-cdip`). Flattened the directory structure before running scripts.
2. **Broken upstream downloader (`download_data.py`):** Running the upstream script failed on missing `tqdm` and `matplotlib` dependencies. Inspecting the script revealed three structural issues: `URL_root` was left as `'<placeholder>'`, it relied on Linux-only `wget`/`rm -r` and Poppler (`pdf2image`), and it discarded pages 2+ (`last_page=1`). Replaced it with a native Python downloader (`src/download_data.py`) using `requests` and `pypdfium2` that preserves all pages and real source URLs.
3. **Expired UCSF TLS certificate (0/350 failed):** First run against `https://download.industrydocuments.ucsf.edu` failed all 350 downloads with `SSLCertVerificationError` (`certificate has expired`), confirmed via `curl.exe -I` (`SEC_E_CERT_EXPIRED`). Rather than disabling SSL verification, switched `URL_ROOT` to UCSF's official AWS Open Data mirror (`https://ucsf-idl-dataset.s3.us-east-1.amazonaws.com`), which resolved the issue over valid HTTPS (350/350 succeeded).

### Observations & Split Coverage
- **Upfront grouping pass:** Page-1 perceptual hashing (`imagehash.phash`, Hamming distance <= 8) identified **304 clusters** total, including **19 multi-document clusters covering 65 documents** (largest cluster = 17). Keeping clusters intact prevents near-duplicate invoice templates from leaking between dev and test.
- **Balanced split coverage (no annotations inspected):**
  - **Dev (200):** 163 single-page, 37 multi-page (max 13 pages), median grayscale contrast std `44.47`.
  - **Test (150):** 113 single-page, 37 multi-page (max 13 pages), median grayscale contrast std `42.44`.

### Decisions
- Chose `invoice_number`, `invoice_date`, `due_date`, `total_amount`, and `total_tax` to cover identifiers, dates, core totals, and optional/absent fields (`due_date`, `total_tax`).
- Kept raw invoice PDFs out of Git (`data/raw/` gitignored) to respect scan redistribution restrictions while committing the exact downloader script and source URLs.
- Standardized internal grounded bounding boxes as `[x1, y1, x2, y2]` in rendered page-image pixels with 1-indexed page numbers.

### Next Steps (Day 2)
- Write Jupytext exploration notebook (`notebooks/01_eda.py`) strictly on the 200 dev documents to inspect scan quality, multi-page layouts, and annotation format.
- Build and run the OCR + heuristics baseline (`src/ocr_baseline.py`) on all 200 dev documents and validate outputs against schemas.
- Implement the normalization and scoring engine (`src/evaluate.py`) for both value-only and joint value-and-location (`IoU >= 0.50`) metrics.
- Categorize baseline failure modes (`notebooks/02_baseline_errors.py`) into OCR misreads, wrong field selection, and wrong boxes.

---

## Day 2 — 2026-12-22 / 2026-12-23

### Time Spent
- ~2.5 hours (~1.25h hands-on EDA, baseline coding, evaluation & error analysis; ~0.75h full 200-doc RapidOCR run)

### Plan
- Run dev-only EDA (`notebooks/01_eda.py`) strictly via `load_split("dev")` to inspect label names, presence rates, raw formats, and bounding-box scale.
- Implement shared field normalization (`src/normalize.py`) and an open-source OCR + spatial heuristics baseline (`src/ocr_baseline.py`) across all pages of all 200 dev PDFs.
- Build the value-only and joint value-and-location (`IoU >= 0.50`) evaluation engine (`src/evaluate.py`).
- Categorize all baseline disagreements (`notebooks/02_baseline_errors.py`) to guide Day 3 modeling.

### Achievements
- Completed Jupytext dev EDA (`notebooks/01_eda.py`) on all 200 dev documents with 0 missing annotations.
- Built `src/normalize.py` (US `MM/DD/YY` century-guarded ISO dates, 2-decimal amounts, trimmed invoice IDs) and `src/ocr_baseline.py` using RapidOCR (PaddleOCR PP-OCRv4, <20M params) with 4-worker parallelism and page-level OCR caching (`data/raw/ocr_cache/`, gitignored).
- Ran baseline across all 200 dev PDFs (**291 pages**, **0 failed docs**, **671 grounded proposals**, `2616.16s` / `13.08s/doc` uncached) and passed JSON Schema validation on both `extractions.jsonl` and `proposals.jsonl`.
- Built `src/evaluate.py` and generated `reports/dev_baseline_metrics.json` and `reports/dev_baseline_disagreements.jsonl`.
- Built Jupytext error-analysis notebook (`notebooks/02_baseline_errors.py`) and saved structured breakdown to `reports/dev_baseline_error_analysis.json`.

### Baseline Dev Results (`N = 200`, `IoU >= 0.50`)
| Field | Val P | Val R | Val F1 | Joint P | Joint R | Joint F1 | TP/FP/FN (Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `invoice_number` | 0.769 | 0.518 | 0.619 | 0.685 | 0.461 | 0.551 | 100/30/93 |
| `invoice_date` | 0.841 | 0.673 | 0.748 | 0.796 | 0.638 | 0.708 | 132/25/64 |
| `due_date` | 0.929 | 0.433 | 0.591 | 0.857 | 0.400 | 0.545 | 13/1/17 |
| `total_amount` | 0.619 | 0.508 | 0.558 | 0.546 | 0.449 | 0.493 | 60/37/58 |
| `total_tax` | 0.518 | 0.580 | 0.547 | 0.446 | 0.500 | 0.472 | 29/27/21 |
| **MACRO** | **0.735** | **0.543** | **0.613** | **0.666** | **0.490** | **0.554** | — |
| **MICRO** | **0.736** | **0.569** | **0.642** | **0.670** | **0.518** | **0.584** | — |

### Failure-Mode Breakdown (`331` Dev Disagreements)
- **Wrong field or rule miss:** `208` (`62.8%`) — exact GT text was present in OCR output, but keyword/spatial rules missed unlabeled header dates (`May.31, 1990`, `October 8, 1986`), spaced IDs (`CO - 06`), or noisy prefixes (`Invoice No.._0-903-7`).
- **False positive on absent GT:** `48` (`14.5%`) — concentrated in `total_amount` (`30`) and `total_tax` (`14`), mainly confusing `amount_due` invoices (`fqwm0045`, `ggbh0038`) or multi-page/line-item totals with `total_amount`.
- **OCR misread:** `44` (`13.3%`) — punctuation confusion (`1905,88`, `2/6187`) and 180° rotated digit misreads (`00885` → `58800`, `81966` → `99618` at `0.83–0.92` IoU).
- **Value correct, box failed (`IoU < 0.50`):** `30` (`9.1%`) — near-threshold character-width box slicing (`0.41–0.49` IoU) and selecting duplicate values in non-GT locations.
- **OCR missed region:** `1` (`0.3%`) — `lzph0118` (`invoice_date`).

### Experiments, Unsuccessful Attempts, & Decisions
- **GT schema findings:** Discovered exact INV-CDIP label names (`Invoice_number`, `Invoice_date`, `due_date`, `total_amount`, `total_tax_amount`) and confirmed `amount_due` (48% of dev) is distinct from `total_amount` (59% of dev); updated `src/normalize.py` and `DATA_CONTRACTS.md` accordingly.
- **Performance bottleneck:** Single-threaded OCR took `13.95s/doc` on the 5-doc smoke test. Added `ProcessPoolExecutor` (`--workers 4`) and persistent per-PDF OCR caching (`data/raw/ocr_cache/`), keeping outputs deterministic while making downstream iteration near-instant.

### Next Steps (Day 3)
- Build a ≤ 4B open-weights layout-aware extraction model over cached multi-page OCR + boxes to fix the 62.8% rule-miss and 14.5% absent-GT FP bottlenecks, plus refine box grounding and OCR-typo normalization.
- Run and validate the improved model on the 200 dev documents, iterate on dev errors, and freeze the final solution.
- Set up Label Studio human-in-the-loop review on a targeted dev subset (imports, reviewed exports, change log, and schemas).