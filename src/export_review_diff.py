import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import jsonschema

from src.evaluate import compute_iou
from src.normalize import canonicalize_for_eval

EXPORT_SCHEMA_PATH = Path("schemas/label_studio_export.schema.json")
CHANGE_SCHEMA_PATH = Path("schemas/review_change.schema.json")


def ls_pct_to_pixel_box(val: dict, w: int, h: int) -> list[float]:
    x1 = (val["x"] / 100.0) * w
    y1 = (val["y"] / 100.0) * h
    x2 = x1 + (val["width"] / 100.0) * w
    y2 = y1 + (val["height"] / 100.0) * h
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def extract_reviewed_regions(annotation: dict, w: int, h: int) -> list[dict]:
    """Merges linked rectanglelabels + textarea items sharing a region id."""
    by_id: dict[str, dict] = {}
    for item in annotation.get("result", []):
        rid = item.get("id")
        if not rid:
            continue
        entry = by_id.setdefault(rid, {"id": rid, "field": None, "value": "", "box": None})
        val = item.get("value", {})
        if item.get("type") == "rectanglelabels":
            labels = val.get("rectanglelabels") or []
            if labels:
                entry["field"] = labels[0]
            entry["box"] = ls_pct_to_pixel_box(val, w, h)
        elif item.get("type") == "textarea":
            texts = val.get("text") or []
            if texts:
                entry["value"] = str(texts[0]).strip()
            if entry["box"] is None and "x" in val:
                entry["box"] = ls_pct_to_pixel_box(val, w, h)

    return [r for r in by_id.values() if r["field"] is not None and r["box"] is not None]


def main():
    parser = argparse.ArgumentParser(description="Diff Label Studio reviewed export against original proposals.")
    parser.add_argument("--export-json", type=Path, default=Path("artifacts/label_studio/reviewed_export.json"))
    parser.add_argument("--proposals", type=Path, default=Path("artifacts/dev/final/proposals.jsonl"))
    parser.add_argument("--out-changelog", type=Path, default=Path("artifacts/label_studio/review_changelog.jsonl"))
    parser.add_argument("--out-summary", type=Path, default=Path("artifacts/label_studio/review_summary.json"))
    args = parser.parse_args()

    exported = json.loads(args.export_json.read_text(encoding="utf-8"))
    export_schema = json.loads(EXPORT_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=exported, schema=export_schema)

    proposals_by_key: dict[tuple[str, int], list[dict]] = defaultdict(list)
    with args.proposals.open("r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            proposals_by_key[(p["doc_id"], p["page"])].append(p)

    change_schema = json.loads(CHANGE_SCHEMA_PATH.read_text(encoding="utf-8"))
    changes: list[dict] = []
    action_counts = Counter()
    by_field = defaultdict(Counter)
    reviewed_tasks = 0

    for task in exported:
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not annotations:
            continue
        reviewed_tasks += 1
        # Use latest annotation if edited multiple times
        ann = annotations[-1]
        data = task["data"]
        doc_id = data["doc_id"]
        page = int(data["page"])
        pw = int(data["page_width"])
        ph = int(data["page_height"])
        task_id = int(task["id"])
        updated_at = ann.get("updated_at")

        orig_props = proposals_by_key.get((doc_id, page), [])
        reviewed_regs = extract_reviewed_regions(ann, pw, ph)

        matched_orig_ids: set[str] = set()
        matched_reg_ids: set[str] = set()

        # Pass 1: exact region ID match (Label Studio preserves prediction region IDs)
        orig_by_id = {p["proposal_id"]: p for p in orig_props}
        pairs: list[tuple[dict, dict]] = []
        for reg in reviewed_regs:
            if reg["id"] in orig_by_id:
                pairs.append((orig_by_id[reg["id"]], reg))
                matched_orig_ids.add(reg["id"])
                matched_reg_ids.add(reg["id"])

        # Pass 2: fallback greedy IoU matching for same-field regions if IDs were regenerated
        unmatched_orig = [p for p in orig_props if p["proposal_id"] not in matched_orig_ids]
        unmatched_reg = [r for r in reviewed_regs if r["id"] not in matched_reg_ids]
        for p in unmatched_orig:
            best_r = None
            best_iou = 0.25
            for r in unmatched_reg:
                if r["id"] in matched_reg_ids or r["field"] != p["field"]:
                    continue
                iou = compute_iou(p["box"], r["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_r = r
            if best_r is not None:
                pairs.append((p, best_r))
                matched_orig_ids.add(p["proposal_id"])
                matched_reg_ids.add(best_r["id"])

        # Classify matched pairs as accepted vs. corrected
        for p, r in pairs:
            iou = round(compute_iou(p["box"], r["box"]), 4)
            same_field = p["field"] == r["field"]
            same_val = canonicalize_for_eval(r["field"], p["value"]) == canonicalize_for_eval(r["field"], r["value"])
            box_unchanged = iou >= 0.90

            action = "accepted" if (same_field and same_val and box_unchanged) else "corrected"
            rec = {
                "task_id": task_id,
                "doc_id": doc_id,
                "page": page,
                "field": r["field"],
                "proposal_id": p["proposal_id"],
                "action": action,
                "before": {"value": p["value"], "box": p["box"]},
                "after": {"value": r["value"], "box": r["box"]},
                "iou_before_after": iou,
                "updated_at": updated_at,
            }
            jsonschema.validate(instance=rec, schema=change_schema)
            changes.append(rec)
            action_counts[action] += 1
            by_field[r["field"]][action] += 1

        # Remaining unmatched original proposals -> rejected
        for p in orig_props:
            if p["proposal_id"] in matched_orig_ids:
                continue
            rec = {
                "task_id": task_id,
                "doc_id": doc_id,
                "page": page,
                "field": p["field"],
                "proposal_id": p["proposal_id"],
                "action": "rejected",
                "before": {"value": p["value"], "box": p["box"]},
                "after": None,
                "iou_before_after": None,
                "updated_at": updated_at,
            }
            jsonschema.validate(instance=rec, schema=change_schema)
            changes.append(rec)
            action_counts["rejected"] += 1
            by_field[p["field"]]["rejected"] += 1

        # Remaining unmatched reviewed regions -> added
        for r in reviewed_regs:
            if r["id"] in matched_reg_ids:
                continue
            rec = {
                "task_id": task_id,
                "doc_id": doc_id,
                "page": page,
                "field": r["field"],
                "proposal_id": None,
                "action": "added",
                "before": None,
                "after": {"value": r["value"], "box": r["box"]},
                "iou_before_after": None,
                "updated_at": updated_at,
            }
            jsonschema.validate(instance=rec, schema=change_schema)
            changes.append(rec)
            action_counts["added"] += 1
            by_field[r["field"]]["added"] += 1

    args.out_changelog.parent.mkdir(parents=True, exist_ok=True)
    with args.out_changelog.open("w", encoding="utf-8") as f:
        for rec in changes:
            f.write(json.dumps(rec) + "\n")

    summary = {
        "reviewed_tasks": reviewed_tasks,
        "total_change_records": len(changes),
        "action_counts": dict(action_counts),
        "by_field": {k: dict(v) for k, v in sorted(by_field.items())},
    }
    args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Exported {len(changes)} review change records across {reviewed_tasks} reviewed tasks -> {args.out_changelog}")
    print(f"Action summary: {dict(action_counts)}")
    for field, counts in sorted(by_field.items()):
        print(f"  {field:15s}: {dict(counts)}")


if __name__ == "__main__":
    main()