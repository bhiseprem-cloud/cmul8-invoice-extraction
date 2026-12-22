# Process Log

## Key Audit Milestones
- **Split created & frozen:** 2026-12-22 (`data/split_manifest.json`, SHA-256 prefix `f6052dd6ed51`) — committed before inspecting any ground-truth annotations or running extraction experiments.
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