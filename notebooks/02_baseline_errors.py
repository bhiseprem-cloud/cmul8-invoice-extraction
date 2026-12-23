# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # 02 — Baseline Failure-Mode Analysis (Dev Set Only, N = 200)
#
# Categorizes all 331 dev baseline disagreements into actionable root causes:
# - **wrong_field_or_rule_miss:** OCR read the exact GT text at the GT box, but heuristics missed it or picked a different value.
# - **ocr_misread:** OCR detected the GT region, but misread characters/digits.
# - **ocr_missed_region:** OCR produced no box overlapping the GT region (faint scan, stamp, low contrast).
# - **wrong_box_value_ok:** Extracted value matched GT, but predicted box failed `IoU >= 0.50` or wrong page.
# - **fp_absent_gt:** Ground truth had no value for this field, but baseline predicted one.

# %%
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import compute_iou, load_ground_truth, rescale_box
from src.normalize import CHOSEN_FIELDS, canonicalize_for_eval
from src.split import load_split

OCR_CACHE_DIR = Path("data/raw/ocr_cache")
DISAGREE_PATH = Path("reports/dev_baseline_disagreements.jsonl")
SUMMARY_OUT = Path("reports/dev_baseline_error_analysis.json")

dev_info = load_split("dev")
dev_id_set = set(dev_info["ids"])
gt_by_doc = load_ground_truth(dev_info["ids"])

disagreements = [
    json.loads(line)
    for line in DISAGREE_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
assert all(d["doc_id"] in dev_id_set for d in disagreements), "Non-dev ID found in disagreements!"
print(f"Loaded {len(disagreements)} dev disagreements | manifest={dev_info['manifest_sha256'][:12]}")

# %% [markdown]
# ## 1. Helper: Inspect Cached OCR Text Overlapping Each Ground-Truth Box

# %%
def box_overlap_ratio(gt_box: list[float], ocr_box: list[float]) -> float:
    """Fraction of gt_box area covered by ocr_box (handles wide OCR lines containing key + value)."""
    ix1, iy1 = max(gt_box[0], ocr_box[0]), max(gt_box[1], ocr_box[1])
    ix2, iy2 = min(gt_box[2], ocr_box[2]), min(gt_box[3], ocr_box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    gt_area = max(0.0, gt_box[2] - gt_box[0]) * max(0.0, gt_box[3] - gt_box[1])
    return inter / gt_area if gt_area > 0 else 0.0


def ocr_text_at_gt_box(doc_id: str, gt_box: list[float], gt_w: int, gt_h: int) -> list[str]:
    cache_file = OCR_CACHE_DIR / f"{doc_id}_200dpi.json"
    if not cache_file.exists():
        return []
    pages = json.loads(cache_file.read_text(encoding="utf-8"))
    if not pages:
        return []
    p1 = pages[0]
    pw, ph = p1["page_width"], p1["page_height"]

    hits = []
    for line in p1["lines"]:
        rbox = rescale_box(line["box"], pw, ph, gt_w, gt_h)
        iou = compute_iou(gt_box, rbox)
        cov = box_overlap_ratio(gt_box, rbox)
        if iou >= 0.15 or cov >= 0.35:
            hits.append((max(iou, cov), line["text"]))
    hits.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in hits]


def gt_present_in_ocr(field: str, gt_raw: str | None, gt_norm: str | None, ocr_texts: list[str]) -> bool:
    if not ocr_texts or not gt_norm:
        return False
    joined = " ".join(ocr_texts)
    # Direct raw substring check (ignoring spaces/case/$)
    if gt_raw:
        clean_raw = re.sub(r"[\s$,]", "", gt_raw).upper()
        clean_ocr = re.sub(r"[\s$,]", "", joined).upper()
        if clean_raw and clean_raw in clean_ocr:
            return True
    # Check if any token/window normalizes to gt_norm
    for txt in ocr_texts:
        if canonicalize_for_eval(field, txt) == gt_norm:
            return True
        for tok in re.split(r"[\s:;]+", txt):
            if canonicalize_for_eval(field, tok) == gt_norm:
                return True
    return False

# %% [markdown]
# ## 2. Categorize All Disagreements

# %%
CATEGORIES = [
    "wrong_field_or_rule_miss",
    "ocr_misread",
    "ocr_missed_region",
    "wrong_box_value_ok",
    "fp_absent_gt",
]

overall_counts = Counter()
by_field_cat = {f: Counter() for f in CHOSEN_FIELDS}
examples_by_cat = defaultdict(list)

for d in disagreements:
    doc_id = d["doc_id"]
    field = d["field"]
    dtype = d["type"]

    if dtype == "false_positive_absent_gt":
        cat = "fp_absent_gt"
        ocr_hits = []
    elif dtype == "value_ok_bad_box":
        cat = "wrong_box_value_ok"
        ocr_hits = []
    else:
        gt_doc = gt_by_doc[doc_id]
        gt_box = d["gt_box"]
        ocr_hits = ocr_text_at_gt_box(doc_id, gt_box, gt_doc["width"], gt_doc["height"])
        if not ocr_hits:
            cat = "ocr_missed_region"
        elif dtype == "box_ok_bad_value":
            cat = "ocr_misread"
        elif gt_present_in_ocr(field, d["gt_raw"], d["gt_norm"], ocr_hits):
            cat = "wrong_field_or_rule_miss"
        else:
            cat = "ocr_misread"

    overall_counts[cat] += 1
    by_field_cat[field][cat] += 1

    if len(examples_by_cat[cat]) < 6:
        examples_by_cat[cat].append({
            "doc_id": doc_id,
            "field": field,
            "raw_type": dtype,
            "gt_raw": d.get("gt_raw"),
            "gt_norm": d.get("gt_norm"),
            "pred_raw": d.get("pred_raw"),
            "iou": d.get("iou"),
            "ocr_at_gt_box": ocr_hits[:2],
        })

# %% [markdown]
# ## 3. Error Breakdown Table & Concrete Examples

# %%
total_err = len(disagreements)
print("\n=== OVERALL FAILURE-MODE BREAKDOWN (N = 331 disagreements) ===")
for cat in CATEGORIES:
    cnt = overall_counts[cat]
    pct = 100.0 * cnt / max(total_err, 1)
    print(f"  {cat:26s} : {cnt:3d} ({pct:5.1f}%)")

print("\n=== FAILURE MODES BY FIELD ===")
hdr = f"{'Field':16s} | " + " | ".join(f"{c[:12]:>12s}" for c in CATEGORIES) + " | Total"
print(hdr)
print("-" * len(hdr))
for f in CHOSEN_FIELDS:
    row_vals = [by_field_cat[f][c] for c in CATEGORIES]
    print(f"{f:16s} | " + " | ".join(f"{v:12d}" for v in row_vals) + f" | {sum(row_vals):5d}")

print("\n=== CONCRETE EXAMPLES PER FAILURE MODE ===")
for cat in CATEGORIES:
    print(f"\n[{cat}]")
    for ex in examples_by_cat[cat][:4]:
        print(
            f"  - {ex['doc_id']} | {ex['field']:14s} | GT={ex['gt_raw']!r} ({ex['gt_norm']}) "
            f"| Pred={ex['pred_raw']!r} | IoU={ex['iou']} | OCR@GT={ex['ocr_at_gt_box']}"
        )

# Save structured summary for Day 3 planning and final report
summary = {
    "split": "dev",
    "total_disagreements": total_err,
    "overall_counts": dict(overall_counts),
    "by_field": {f: dict(by_field_cat[f]) for f in CHOSEN_FIELDS},
    "sample_examples": dict(examples_by_cat),
}
SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"\nSaved error analysis summary -> {SUMMARY_OUT}")