# Process & Evaluation Report — INV-CDIP Invoice Extraction

This report documents the frozen model evaluation (`test_baseline` vs. `test_final`), Stage 3 human-in-the-loop (HITL) review results in Label Studio, and concrete error patterns observed in the held-out test set.

- **Frozen code tag:** `solution-frozen`
- **Git commit:** `f03a836` (`f03a836c067bc2c015fd53589d4352fac3ecaa4b`)
- **Manifest SHA-256:** `f6052dd6ed5161a6260ee93bb927115efa8f3daee769d1b9fe3a7bd08fb7b205`

## 1. Pipeline Progression & Stored Reports

Development iterations were conducted strictly on the 200-document `dev` split prior to freezing `solution-frozen` and running the 150-document held-out `test` split. Saved report artifacts in `reports/`:

- Dev iterations: `dev_baseline_metrics.json`, `dev_baseline_error_analysis.json`, `dev_final_v1_metrics.json`, `dev_final_metrics.json` (plus corresponding `*_disagreements.jsonl` files)
- Held-out test runs: `test_baseline_metrics.json`, `test_final_metrics.json` (plus `test_baseline_disagreements.jsonl` and `test_final_disagreements.jsonl`)

### Held-Out Run Configuration

| Run | Extractor / Model | Docs / Pages | Proposals | Failed Docs | Runtime | Sec / Doc | Disagreements |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_baseline` | `rapidocr_ppocrv4_rules_v1` (`render_dpi: 200`, `workers: 4`, `used_ocr_cache: true`) | 150 / 250 | 475 | 0 | 2750.45s | 18.336s | 239 |
| `test_final` | `src.hybrid_extractor` (`qwen2.5:3b` via Ollama) | 150 / 250 | 481 | 0 | 991.77s | 6.612s | 224 |

## 2. Held-Out Test Evaluation (`N=150`, `IoU >= 0.5`)

### Value-Only Metrics

| Field | Baseline P / R / F1 | Final P / R / F1 | Δ F1 | Baseline TP/FP/FN | Final TP/FP/FN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `invoice_number` | 0.802 / 0.590 / **0.680** | 0.715 / 0.681 / **0.698** | **+0.018** | 85 / 21 / 59 | 98 / 39 / 46 |
| `invoice_date` | 0.867 / 0.623 / **0.725** | 0.803 / 0.726 / **0.763** | **+0.038** | 91 / 14 / 55 | 106 / 26 / 40 |
| `due_date` | 0.875 / 0.280 / **0.424** | 0.643 / 0.360 / **0.462** | **+0.038** | 7 / 1 / 18 | 9 / 5 / 16 |
| `total_amount` | 0.732 / 0.495 / **0.591** | 0.646 / 0.781 / **0.707** | **+0.116** | 52 / 19 / 53 | 82 / 45 / 23 |
| `total_tax` | 0.423 / 0.478 / **0.449** | 0.500 / 0.652 / **0.566** | **+0.117** | 11 / 15 / 12 | 15 / 15 / 8 |
| **MACRO** | 0.740 / 0.493 / **0.574** | 0.661 / 0.640 / **0.639** | **+0.065** | — | — |
| **MICRO** | 0.779 / 0.555 / **0.648** | 0.705 / 0.700 / **0.702** | **+0.054** | 246 / 70 / 197 | 310 / 130 / 133 |

### Joint Value + Location Metrics (`IoU >= 0.5`)

| Field | Baseline P / R / F1 | Final P / R / F1 | Δ F1 | Baseline Grounding Misses | Final Grounding Misses |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `invoice_number` | 0.736 / 0.542 / **0.624** | 0.657 / 0.625 / **0.641** | **+0.017** | 7 | 8 |
| `invoice_date` | 0.800 / 0.575 / **0.669** | 0.765 / 0.692 / **0.727** | **+0.058** | 7 | 5 |
| `due_date` | 0.875 / 0.280 / **0.424** | 0.643 / 0.360 / **0.462** | **+0.038** | 0 | 0 |
| `total_amount` | 0.578 / 0.391 / **0.466** | 0.417 / 0.505 / **0.457** | **-0.009** | 11 | 29 |
| `total_tax` | 0.385 / 0.435 / **0.408** | 0.500 / 0.652 / **0.566** | **+0.158** | 1 | 0 |
| **MACRO** | 0.675 / 0.445 / **0.518** | 0.597 / 0.567 / **0.570** | **+0.052** | — | — |
| **MICRO** | 0.696 / 0.497 / **0.580** | 0.609 / 0.605 / **0.607** | **+0.027** | 26 / 246 (10.6%) | 42 / 310 (13.5%) |

### Key Analytical Takeaways

1. **Higher recall drove the value gains at the cost of precision:** `test_final` recovered **+64 true positives** on value matching (`246` → `310`, recall `+0.145`), raising Micro Val F1 by **`+0.054`**, while adding `+60` false positives (`70` → `130`, precision `-0.074`).
2. **Grounding losses are heavily concentrated in `total_amount`:** Out of **42** value-correct predictions failing `IoU >= 0.5` across `test_final`, **29 (69.0%)** occurred on `total_amount` (dropping `total_amount` from `0.707` Val F1 to `0.457` Joint F1—a **`0.250` drop**, and **`-0.009`** below baseline Joint F1). Header fields grounded far more reliably (`invoice_date`: 5 misses; `invoice_number`: 8 misses), and sparse fields (`due_date`, `total_tax`) had **0** grounding misses.
3. **Sparse fields depress Macro F1:** `due_date` (25 GT) and `total_tax` (23 GT) account for only 10.8% of total GT fields, yet low `due_date` recall (`0.360`) and low `total_tax` precision (`0.500`) pull Macro F1 below Micro F1 across both runs.

## 3. Concrete Test Disagreement Examples (`total_amount`)

Sample lines inspected from `reports/test_final_disagreements.jsonl`:

- **Repeated-value grounding miss (same row, wrong column):** `fhhh0144` — `pred_norm: "1250.00"` matched `gt_norm: "1250.00"` (`value_ok_bad_box`, `iou: 0.0`), but the predicted box `[564.6, 817.1, 702.1, 848.9]` landed ~707 px left of the GT box `[1272.0, 809.0, 1420.0, 855.0]`.
- **Repeated-value grounding miss (same column, wrong row):** `fpym0047` — `pred_norm: "316.77"` matched `gt_norm: "316.77"` (`value_ok_bad_box`, `iou: 0.0`), but the predicted box `[2138.2, 1761.6, 2285.2, 1805.5]` landed ~113 px above the GT box `[2139.0, 1875.0, 2295.0, 1946.0]`.
- **Absent-GT false positives:** `fflb0108` (`5450.00`), `fgwd0023` (`3000.00`), and `fmly0054` (`12600.00`) all logged `false_positive_absent_gt`—likely reflecting invoices where the final sum is stored under INV-CDIP's separate `amount_due` field rather than `total_amount`.

## 4. Stage 3 Human-in-the-Loop Review (Label Studio)

A targeted **18-task** dev review batch (`INV-CDIP Invoice Review (Dev)`) focused on edge cases (missing fields, low confidence, distractors, and multi-page invoices) was reviewed and exported to `artifacts/label_studio/reviewed_export.json` (JSON format, not JSON-MIN), then diffed against model proposals via `src.export_review_diff`.

### Review Changelog Summary (`review_changelog.jsonl`, 62 Validated Records)

| Field | Accepted | Corrected | Added | Rejected | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `invoice_number` | 12 | 3 | 3 | 0 | **18** |
| `invoice_date` | 10 | 4 | 3 | 0 | **17** |
| `due_date` | 4 | 0 | 1 | 1 | **6** |
| `total_amount` | 7 | 3 | 1 | 2 | **13** |
| `total_tax` | 4 | 2 | 2 | 0 | **8** |
| **Total** | **37** | **12** | **10** | **3** | **62** |
| **Share of 62 actions** | **59.7%** | **19.4%** | **16.1%** | **4.8%** | **100.0%** |

Across the **52 model predictions** (`accepted + corrected + rejected`), **37 (71.2%)** were accepted verbatim, **12 (23.1%)** corrected, and **3 (5.8%)** rejected, plus **10** missed fields added manually.

### Audit Pass & Correction Breakdown

- **Rule-consistency audit:** An initial export produced 63 records; reviewing the non-accepted entries caught one `amount_due` boundary violation on task `#14` (`thgp0041`, `total_amount: 864.05` on the bottom `AMOUNT DUE` stub matching `TOTAL AMOUNT DUE BY`). Deleting it in Label Studio and re-exporting brought the validated changelog to **62 records**.
- **Breakdown of the 12 `corrected` records:**
  - **Box-only shifts, value already right (7):** `lqlh0050` p1 `invoice_date` (`IoU 0.4485`), `fqwm0045` p1 `invoice_date` (`IoU 0.8052`), `thgp0041` p1 `invoice_date` (`IoU 0.7507`), and four `IoU 0.0` wrong-row/repeated-value shifts (`mjpy0094` p2 `total_amount`, `rpmp0137` p1 `total_tax`, `rpmp0137` p2 `total_amount`, `rpmp0137` p2 `total_tax`).
  - **Value-only OCR fixes, box already right (`IoU 1.0`) (3):** `tjcv0027` p1 `total_amount` (`33.73` → `33.75`), `mpfm0044` p1 `invoice_date` (`1989-09-24` → `1989-09-29`), and `lswj0034` p1 `invoice_number` (`04744636` → `04T44636`).
  - **Box + value fixes (2):** `fqwm0045` p1 `invoice_number` (`"0ICE N0.: 22981"` → `"22981"`, `IoU 0.4308`, trimmed leaked label text) and `gtmk0035` p1 `invoice_number` (`"TI15361600"` → `"61"`, `IoU 0.0`, relocated from bottom Bates stamp to header invoice number).
- **Notable `rejected` and `added` examples:**
  - Rejected: `lqlh0050` p1 `due_date` (`1985-05-10`, duplicated invoice date); `mjpy0094` p1 `total_amount` (`5500.00`, `AMOUNT DUE`); `mpfm0044` p1 `total_amount` (`870.60`, pre-tax `NET AMOUNT`).
  - Added: `smmk0117` p1 `total_amount` (`949.50`, partially occluded by Bates stamp); `lzph0118` p1 `invoice_date` (`1993-04-23`) and `total_tax` (`41.25`); `thgp0041` p1 `due_date` (`1985-10-08`) and `total_tax` (`33.05`).

## 5. Planned Next Improvements

- **Label-anchored re-ranking for `total_amount`:** Disambiguate duplicate dollar values by preferring OCR boxes spatially aligned with explicit `TOTAL` / `TOTAL INVOICE` / `JOB TOTAL` anchors over line items, subtotals, or `NET BILL` rows.
- **`amount_due` vs. `total_amount` classifier guard:** Explicitly detect `AMOUNT DUE` / `TOTAL DUE` / `TOTAL AMOUNT DUE BY` row headers to cut `false_positive_absent_gt` errors on `total_amount`.
- **Recall boost for sparse `due_date`:** Expand header/table cue matching for `DUE DATE` and `BY` deadlines while keeping relative terms (`NET 30`, `Upon Receipt`) suppressed.