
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
# # 01 — Development Set Exploration (INV-CDIP, 200 Dev Documents Only)
#
# Strict split discipline: this notebook loads IDs exclusively via `load_split("dev")`.
# Test annotations are never accessed.

# %%
import json
from collections import Counter, defaultdict
from pathlib import Path

import pypdfium2 as pdfium
from src.split import load_split

dev_info = load_split("dev")
dev_ids = dev_info["ids"]
print(f"Loaded {len(dev_ids)} DEV IDs | manifest={dev_info['manifest_sha256'][:12]} | commit={dev_info['git_commit'][:8]}")

PDF_DIR = Path("data/raw/pdfs")
INV_CDIP_DIR = Path("data/raw/inv-cdip")

# Locate annotation directory automatically
anno_candidates = [
    INV_CDIP_DIR / "annotation",
    INV_CDIP_DIR / "annotations",
    INV_CDIP_DIR / "data" / "annotation",
]
ANNO_DIR = next((p for p in anno_candidates if p.exists()), None)
print("Annotation directory found:", ANNO_DIR)

if ANNO_DIR is None:
    print("Subdirectories in data/raw/inv-cdip:", [p.name for p in INV_CDIP_DIR.iterdir()])
    raise SystemExit("Could not locate annotation directory — check folder listing above.")

# %% [markdown]
# ## 1. Annotation Structure, Label Names, & Field Presence (Dev Only)

# %%
missing_annos = []
top_keys_counter = Counter()
field_keys_counter = Counter()
label_doc_counts = Counter()
label_total_counts = Counter()
multi_occurrence_docs = Counter()
sample_values = defaultdict(list)
bbox_stats = {"max_x": 0, "max_y": 0, "min_x": 1e9, "min_y": 1e9}
scale_ratios = []

for doc_id in dev_ids:
    anno_path = ANNO_DIR / f"{doc_id}.json"
    if not anno_path.exists():
        missing_annos.append(doc_id)
        continue

    data = json.loads(anno_path.read_text(encoding="utf-8"))
    for k in data.keys():
        top_keys_counter[k] += 1

    per_doc_labels = Counter()
    max_x_doc, max_y_doc = 0.0, 0.0

    for item in data.get("Fields", []):
        for k in item.keys():
            field_keys_counter[k] += 1
        val = item.get("value", {})
        label = val.get("label")
        tag = val.get("tag")
        bbox = val.get("bbox")

        if label is not None:
            per_doc_labels[label] += 1
            label_total_counts[label] += 1
            if len(sample_values[label]) < 6:
                sample_values[label].append((doc_id, tag))

        if isinstance(bbox, dict):
            xs = [bbox.get("xmin", 0), bbox.get("xmax", 0)]
            ys = [bbox.get("ymin", 0), bbox.get("ymax", 0)]
            bbox_stats["min_x"] = min(bbox_stats["min_x"], min(xs))
            bbox_stats["min_y"] = min(bbox_stats["min_y"], min(ys))
            bbox_stats["max_x"] = max(bbox_stats["max_x"], max(xs))
            bbox_stats["max_y"] = max(bbox_stats["max_y"], max(ys))
            max_x_doc = max(max_x_doc, max(xs))
            max_y_doc = max(max_y_doc, max(ys))

    for lbl, cnt in per_doc_labels.items():
        label_doc_counts[lbl] += 1
        if cnt > 1:
            multi_occurrence_docs[lbl] += 1

    # Compare max bbox coordinate against PDF page-1 size at 200 DPI (scale=200/72)
    if max_x_doc > 0 and len(scale_ratios) < 20:
        pdf = pdfium.PdfDocument(str(PDF_DIR / f"{doc_id}.pdf"))
        page = pdf[0]
        w_72, h_72 = page.get_size()
        w_200, h_200 = w_72 * (200 / 72), h_72 * (200 / 72)
        pdf.close()
        scale_ratios.append({
            "doc_id": doc_id,
            "max_x_gt": round(max_x_doc, 1),
            "max_y_gt": round(max_y_doc, 1),
            "w_72": round(w_72, 1),
            "h_72": round(h_72, 1),
            "w_200": round(w_200, 1),
            "h_200": round(h_200, 1),
        })

print(f"\nMissing dev annotation files: {len(missing_annos)}")
print("Top-level JSON keys:", dict(top_keys_counter))
print("Item keys inside Fields:", dict(field_keys_counter))

# %% [markdown]
# ## 2. Exact Label Names, Presence Rates, & Raw Value Examples

# %%
print("\n=== LABEL DISTRIBUTION ACROSS 200 DEV DOCS ===")
for lbl, doc_cnt in label_doc_counts.most_common():
    tot = label_total_counts[lbl]
    multi = multi_occurrence_docs[lbl]
    pct = 100.0 * doc_cnt / len(dev_ids)
    print(f"  {lbl!r:25s} | docs={doc_cnt:3d}/200 ({pct:5.1f}%) | total_entries={tot:3d} | multi_occ_docs={multi}")

print("\n=== SAMPLE RAW VALUES PER LABEL ===")
for lbl, pairs in sorted(sample_values.items()):
    print(f"\n  [{lbl}]")
    for doc_id, tag in pairs:
        print(f"    - {doc_id}: {tag!r}")

# %% [markdown]
# ## 3. Bounding-Box Coordinate Scale & One Sample Dev Annotation Schema

# %%
print("\n=== BBOX RANGE ACROSS DEV ===")
print(bbox_stats)

print("\n=== GT MAX COORDS VS PDF PAGE-1 SIZE (72 DPI vs 200 DPI) — FIRST 8 DOCS ===")
for row in scale_ratios[:8]:
    print(
        f"  {row['doc_id']}: GT max=({row['max_x_gt']}, {row['max_y_gt']}) | "
        f"72dpi=({row['w_72']}, {row['h_72']}) | 200dpi=({row['w_200']}, {row['h_200']})"
    )

# Print full structure of the first dev annotation (1 doc only)
first_anno = json.loads((ANNO_DIR / f"{dev_ids[0]}.json").read_text(encoding="utf-8"))
print(f"\n=== SAMPLE DEV ANNOTATION ({dev_ids[0]}) ===")
print(json.dumps(first_anno, indent=2)[:1500])