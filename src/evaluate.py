import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path

from src.normalize import CANONICAL_TO_GT_LABEL, CHOSEN_FIELDS, canonicalize_for_eval
from src.split import load_split

ANNO_DIR = Path("data/raw/inv-cdip/annotation")


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def rescale_box(box: list[float], src_w: int, src_h: int, dst_w: int, dst_h: int) -> list[float]:
    sx = dst_w / max(src_w, 1)
    sy = dst_h / max(src_h, 1)
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def load_ground_truth(doc_ids: list[str]) -> dict[str, dict]:
    gt_by_doc = {}
    gt_label_to_canon = {v: k for k, v in CANONICAL_TO_GT_LABEL.items()}

    for doc_id in doc_ids:
        anno = json.loads((ANNO_DIR / f"{doc_id}.json").read_text(encoding="utf-8"))
        dims = ast.literal_eval(anno["image_dims"])  # [H, W, C]
        gt_h, gt_w = int(dims[0]), int(dims[1])

        fields = {}
        for item in anno.get("Fields", []):
            val = item.get("value", {})
            raw_label = val.get("label")
            if raw_label not in gt_label_to_canon:
                continue
            canon_field = gt_label_to_canon[raw_label]
            raw_text = val.get("tag")
            norm_text = canonicalize_for_eval(canon_field, raw_text)
            if norm_text is None and raw_text:
                norm_text = raw_text.strip().upper()
            bbox = val["bbox"]
            fields[canon_field] = {
                "raw": raw_text,
                "norm": norm_text,
                "page": 1,  # INV-CDIP ground-truth boxes are annotated on page 1
                "box": [float(bbox["xmin"]), float(bbox["ymin"]), float(bbox["xmax"]), float(bbox["ymax"])],
            }
        gt_by_doc[doc_id] = {"width": gt_w, "height": gt_h, "fields": fields}

    return gt_by_doc


def load_extractions(path: Path) -> dict[str, dict]:
    records = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[rec["id"]] = rec
    return records


def load_proposals(path: Path) -> dict[tuple[str, str], list[dict]]:
    grouped = defaultdict(list)
    if not path.exists():
        return grouped
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            grouped[(rec["doc_id"], rec["field"])].append(rec)
    return grouped


def prf1(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def evaluate_run(split: str, run_dir: Path, iou_threshold: float, report_prefix: str):
    split_info = load_split(split)
    doc_ids = split_info["ids"]

    gt_by_doc = load_ground_truth(doc_ids)
    extractions = load_extractions(run_dir / "extractions.jsonl")
    proposals = load_proposals(run_dir / "proposals.jsonl")

    run_meta_path = run_dir / "run_meta.json"
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.exists() else {}

    val_counts = {f: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for f in CHOSEN_FIELDS}
    joint_counts = {f: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for f in CHOSEN_FIELDS}
    disagreements = []

    for doc_id in doc_ids:
        gt_doc = gt_by_doc[doc_id]
        gt_w, gt_h = gt_doc["width"], gt_doc["height"]
        ext = extractions.get(doc_id)
        pred_fields = ext["fields"] if ext else {f: None for f in CHOSEN_FIELDS}

        for field in CHOSEN_FIELDS:
            gt_entry = gt_doc["fields"].get(field)
            gt_norm = gt_entry["norm"] if gt_entry else None
            pred_raw = pred_fields.get(field)
            pred_norm = canonicalize_for_eval(field, pred_raw)

            # Pick the top proposal matching the resolved extraction value
            field_props = proposals.get((doc_id, field), [])
            matched_prop = None
            if pred_norm is not None:
                for p in field_props:
                    if canonicalize_for_eval(field, p["value"]) == pred_norm:
                        matched_prop = p
                        break
                if matched_prop is None and field_props:
                    matched_prop = field_props[0]

            # 1. Value-only scoring
            if gt_norm is None and pred_norm is None:
                val_counts[field]["tn"] += 1
                joint_counts[field]["tn"] += 1
                continue

            if gt_norm is None and pred_norm is not None:
                val_counts[field]["fp"] += 1
                joint_counts[field]["fp"] += 1
                disagreements.append({
                    "doc_id": doc_id,
                    "field": field,
                    "type": "false_positive_absent_gt",
                    "gt_raw": None,
                    "gt_norm": None,
                    "pred_raw": pred_raw,
                    "pred_norm": pred_norm,
                    "pred_page": matched_prop["page"] if matched_prop else None,
                    "pred_box": matched_prop["box"] if matched_prop else None,
                    "iou": None,
                })
                continue

            if gt_norm is not None and pred_norm is None:
                val_counts[field]["fn"] += 1
                joint_counts[field]["fn"] += 1
                disagreements.append({
                    "doc_id": doc_id,
                    "field": field,
                    "type": "false_negative_missed",
                    "gt_raw": gt_entry["raw"],
                    "gt_norm": gt_norm,
                    "gt_box": gt_entry["box"],
                    "pred_raw": None,
                    "pred_norm": None,
                    "iou": 0.0,
                })
                continue

            # Both GT and Pred are present
            value_match = (pred_norm == gt_norm)
            iou = 0.0
            page_match = False
            pred_box_rescaled = None
            if matched_prop is not None:
                page_match = (matched_prop["page"] == gt_entry["page"])
                pred_box_rescaled = rescale_box(
                    matched_prop["box"],
                    matched_prop["page_width"],
                    matched_prop["page_height"],
                    gt_w,
                    gt_h,
                )
                if page_match:
                    iou = round(compute_iou(pred_box_rescaled, gt_entry["box"]), 4)

            if value_match:
                val_counts[field]["tp"] += 1
            else:
                val_counts[field]["fp"] += 1
                val_counts[field]["fn"] += 1

            joint_match = value_match and page_match and (iou >= iou_threshold)
            if joint_match:
                joint_counts[field]["tp"] += 1
            else:
                joint_counts[field]["fp"] += 1
                joint_counts[field]["fn"] += 1
                err_type = "value_ok_bad_box" if value_match else ("box_ok_bad_value" if (page_match and iou >= iou_threshold) else "wrong_value_and_box")
                disagreements.append({
                    "doc_id": doc_id,
                    "field": field,
                    "type": err_type,
                    "gt_raw": gt_entry["raw"],
                    "gt_norm": gt_norm,
                    "gt_box": gt_entry["box"],
                    "pred_raw": pred_raw,
                    "pred_norm": pred_norm,
                    "pred_page": matched_prop["page"] if matched_prop else None,
                    "pred_box": [round(x, 1) for x in pred_box_rescaled] if pred_box_rescaled else None,
                    "iou": iou,
                })

    def summarize(counts_map: dict) -> dict:
        per_field = {f: {**prf1(c["tp"], c["fp"], c["fn"]), "tn": c["tn"]} for f, c in counts_map.items()}
        micro_tp = sum(c["tp"] for c in counts_map.values())
        micro_fp = sum(c["fp"] for c in counts_map.values())
        micro_fn = sum(c["fn"] for c in counts_map.values())
        macro_p = round(sum(m["precision"] for m in per_field.values()) / len(CHOSEN_FIELDS), 4)
        macro_r = round(sum(m["recall"] for m in per_field.values()) / len(CHOSEN_FIELDS), 4)
        macro_f1 = round(sum(m["f1"] for m in per_field.values()) / len(CHOSEN_FIELDS), 4)
        return {
            "per_field": per_field,
            "micro": prf1(micro_tp, micro_fp, micro_fn),
            "macro": {"precision": macro_p, "recall": macro_r, "f1": macro_f1},
        }

    report = {
        "split": split,
        "run_dir": str(run_dir),
        "docs_evaluated": len(doc_ids),
        "iou_threshold": iou_threshold,
        "manifest_sha256": split_info["manifest_sha256"],
        "git_commit": split_info["git_commit"],
        "run_meta": run_meta,
        "value_only": summarize(val_counts),
        "joint_value_and_location": summarize(joint_counts),
        "total_disagreements": len(disagreements),
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / f"{report_prefix}_metrics.json"
    disagree_path = reports_dir / f"{report_prefix}_disagreements.jsonl"

    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with disagree_path.open("w", encoding="utf-8") as f:
        for d in disagreements:
            f.write(json.dumps(d) + "\n")

    print(f"\n=== EVALUATION SUMMARY: {report_prefix} ({split}, N={len(doc_ids)}, IoU>={iou_threshold}) ===")
    header = f"{'Field':16s} | {'Val P':>6s} {'Val R':>6s} {'Val F1':>7s} | {'Jnt P':>6s} {'Jnt R':>6s} {'Jnt F1':>7s} | {'TP/FP/FN (Val)':>14s}"
    print(header)
    print("-" * len(header))
    for f in CHOSEN_FIELDS:
        vm = report["value_only"]["per_field"][f]
        jm = report["joint_value_and_location"]["per_field"][f]
        counts_str = f"{vm['tp']}/{vm['fp']}/{vm['fn']}"
        print(
            f"{f:16s} | {vm['precision']:6.3f} {vm['recall']:6.3f} {vm['f1']:7.3f} | "
            f"{jm['precision']:6.3f} {jm['recall']:6.3f} {jm['f1']:7.3f} | {counts_str:>14s}"
        )
    print("-" * len(header))
    for agg in ("macro", "micro"):
        vm = report["value_only"][agg]
        jm = report["joint_value_and_location"][agg]
        print(
            f"{agg.upper():16s} | {vm['precision']:6.3f} {vm['recall']:6.3f} {vm['f1']:7.3f} | "
            f"{jm['precision']:6.3f} {jm['recall']:6.3f} {jm['f1']:7.3f} |"
        )
    print(f"\nSaved metrics -> {metrics_path}")
    print(f"Saved {len(disagreements)} disagreements -> {disagree_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate extraction predictions against INV-CDIP ground truth.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report-prefix", type=str, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    args = parser.parse_args()
    evaluate_run(args.split, args.run_dir, args.iou_threshold, args.report_prefix)


if __name__ == "__main__":
    main()