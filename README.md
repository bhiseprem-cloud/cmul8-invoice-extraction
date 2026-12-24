# INV-CDIP Grounded Invoice Extraction

Grounded key-field extraction pipeline for historical scanned invoices from the UCSF Industry Documents archive (INV-CDIP subset), combining local OCR, hybrid LLM extraction via Ollama (`qwen2.5:3b`), strict JSON Schema validation, and a human-in-the-loop (HITL) Label Studio review loop.

- **Frozen tag / commit:** `solution-frozen` (`f03a836` / `f03a836c067bc2c015fd53589d4352fac3ecaa4b`)
- **Dataset:** 350 PDFs across 304 clusters, deterministic 200 dev / 150 test split
- **Manifest SHA-256:** `f6052dd6ed5161a6260ee93bb927115efa8f3daee769d1b9fe3a7bd08fb7b205`
- **Extracted fields:** `invoice_number`, `invoice_date`, `due_date`, `total_amount`, `total_tax` (with pixel bounding boxes `[x1, y1, x2, y2]`)

## Held-Out Test Results (`N=150`, `250 pages`, `IoU >= 0.5`)

| Run | Micro Val P / R / F1 | Macro Val F1 | Micro Joint P / R / F1 | Macro Joint F1 | Runtime | Failed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_baseline` (`rapidocr_ppocrv4_rules_v1`) | 0.779 / 0.555 / **0.648** | 0.574 | 0.696 / 0.497 / **0.580** | 0.518 | 2750.45s (18.336s/doc) | 0 |
| `test_final` (`hybrid_extractor`, `qwen2.5:3b`) | 0.705 / 0.700 / **0.702** | 0.639 | 0.609 / 0.605 / **0.607** | 0.570 | 991.77s (6.612s/doc) | 0 |
| **Δ (Final − Baseline)** | -0.074 / +0.145 / **+0.054** | **+0.065** | -0.087 / +0.108 / **+0.027** | **+0.052** | — | — |

On value matching, `test_final` improved all five fields (`total_amount` `+0.116`, `total_tax` `+0.117`). Under strict `IoU >= 0.5` joint scoring, **`total_amount` slipped `-0.009` (`0.466` → `0.457`)** because 29 of 42 total grounding misses occurred on `total_amount` (sampled misses landed in the wrong row or column at `IoU 0.0`, likely from duplicate dollar values)—detailed in [`PROCESS.md`](PROCESS.md).

## Stage 3 Human-in-the-Loop Review (Label Studio)

An 18-task edge-case dev batch was reviewed in Label Studio (`INV-CDIP Invoice Review (Dev)`), exported as full **JSON** to `artifacts/label_studio/reviewed_export.json`, and converted into a schema-validated changelog (`artifacts/label_studio/review_changelog.jsonl`):

| Accepted | Corrected | Added | Rejected | Total Records |
| :---: | :---: | :---: | :---: | :---: |
| 37 (59.7%) | 12 (19.4%) | 10 (16.1%) | 3 (4.8%) | **62** |

![Label Studio completed task list](docs/label_studio_tasks.png)

![Label Studio reviewed invoice example](docs/label_studio_review_example.png)

## Setup & Commands (Windows / PowerShell)

Environment management uses `uv`, and the hybrid extractor runs against a local Ollama server serving `qwen2.5:3b`.

### 1. Environment & Model Setup
```powershell
uv sync
ollama pull qwen2.5:3b
```

### 2. Run Hybrid Extraction on Test Split
```powershell
uv run python -m src.hybrid_extractor --split test
```

### 3. Validate Extraction & Proposal Artifacts
```powershell
uv run python -m src.validate artifacts/test/final/extractions.jsonl schemas/extraction_record.schema.json
uv run python -m src.validate artifacts/test/final/proposals.jsonl schemas/grounded_proposal.schema.json
```

### 4. Evaluate Baseline & Final Runs
```powershell
uv run python -m src.evaluate --split test --run-dir artifacts/test/baseline --report-prefix test_baseline
uv run python -m src.evaluate --split test --run-dir artifacts/test/final --report-prefix test_final
```

### 5. Export & Validate Label Studio Review Diff
After exporting **JSON** (not JSON-MIN) from Label Studio to `artifacts/label_studio/reviewed_export.json`:

```powershell
uv run python -m src.export_review_diff
uv run python -m src.validate artifacts/label_studio/review_changelog.jsonl schemas/review_change.schema.json
```

## Documentation & Key Artifacts

- [`DATA_CONTRACTS.md`](DATA_CONTRACTS.md) — split hash, field inclusion/exclusion rules (`total_amount` vs. `amount_due`), normalization, and JSON Schema contracts
- [`PROCESS.md`](PROCESS.md) — full per-field baseline vs. final tables, disagreement analysis, and Label Studio audit breakdown
- `schemas/` — `extraction_record.schema.json`, `grounded_proposal.schema.json`, `review_change.schema.json`
- `reports/` — dev iteration metrics and error analysis (`dev_baseline_*`, `dev_final_v1_*`, `dev_final_*`) and held-out test metrics and disagreements (`test_baseline_*`, `test_final_*`)
- `artifacts/test/baseline/` — baseline test run outputs (475 proposals, 239 disagreements in `reports/test_baseline_disagreements.jsonl`)
- `artifacts/test/final/` — `extractions.jsonl` (150 records) and `proposals.jsonl` (481 records; 224 disagreements in `reports/test_final_disagreements.jsonl`)
- `artifacts/label_studio/` — Label Studio XML config, import file, `reviewed_export.json`, and `review_changelog.jsonl` (62 validated HITL records across 18 tasks)
- `docs/` — Label Studio evidence screenshots rendered above