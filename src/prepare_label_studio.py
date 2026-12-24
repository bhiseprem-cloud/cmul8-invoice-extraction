import argparse
import json
from collections import defaultdict
from pathlib import Path

import jsonschema
import pypdfium2 as pdfium

from src.ocr_baseline import RENDER_DPI
from src.split import load_split

PDF_DIR = Path("data/raw/pdfs")
LS_IMAGES_DIR = Path("data/raw/ls_images/pages")
IMPORT_SCHEMA_PATH = Path("schemas/label_studio_import.schema.json")


def pixel_box_to_ls_pct(box: list[float], w: int, h: int) -> dict:
    x1, y1, x2, y2 = box
    return {
        "x": round((x1 / w) * 100.0, 4),
        "y": round((y1 / h) * 100.0, 4),
        "width": round(((x2 - x1) / w) * 100.0, 4),
        "height": round(((y2 - y1) / h) * 100.0, 4),
    }


def render_page_png(doc_id: str, page_1idx: int) -> tuple[Path, int, int]:
    LS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = LS_IMAGES_DIR / f"{doc_id}_p{page_1idx}.png"
    pdf = pdfium.PdfDocument(str(PDF_DIR / f"{doc_id}.pdf"))
    try:
        page = pdf[page_1idx - 1]
        bitmap = page.render(scale=RENDER_DPI / 72.0)
        pil_img = bitmap.to_pil()
        w, h = pil_img.size
        if not out_png.exists():
            pil_img.save(out_png)
        return out_png, w, h
    finally:
        pdf.close()


def get_pdf_page_count(doc_id: str) -> int:
    pdf = pdfium.PdfDocument(str(PDF_DIR / f"{doc_id}.pdf"))
    try:
        return len(pdf)
    finally:
        pdf.close()


def select_review_docs(
    dev_ids: list[str],
    extractions: dict[str, dict],
    proposals_by_doc: dict[str, list[dict]],
    max_docs: int = 15,
) -> list[tuple[str, str]]:
    """Selects a diverse dev review batch prioritizing low-confidence, missing core fields, and multi-page docs."""
    low_conf = []
    missing_core = []
    multi_page = []
    clean_checks = []

    for doc_id in dev_ids:
        ext = extractions.get(doc_id)
        if not ext:
            continue
        fields = ext["fields"]
        props = proposals_by_doc.get(doc_id, [])
        n_pages = get_pdf_page_count(doc_id)
        min_conf = min((p["confidence"] for p in props if p.get("confidence") is not None), default=0.0)

        if fields.get("invoice_number") is None or fields.get("invoice_date") is None:
            missing_core.append((min_conf, doc_id, "missing_core_field"))
        elif n_pages > 1:
            multi_page.append((min_conf, doc_id, f"multi_page_{n_pages}p"))
        elif min_conf < 0.78:
            low_conf.append((min_conf, doc_id, f"low_confidence_{min_conf:.2f}"))
        else:
            clean_checks.append((min_conf, doc_id, "high_confidence_audit"))

    low_conf.sort()
    missing_core.sort()
    multi_page.sort()
    clean_checks.sort(reverse=True)

    selected: list[tuple[str, str]] = []
    seen: set[str] = set()
    quotas = [
        (missing_core, 5),
        (low_conf, 5),
        (multi_page, 3),
        (clean_checks, 2),
    ]
    for bucket, quota in quotas:
        for _, doc_id, reason in bucket:
            if len(selected) >= max_docs:
                break
            if doc_id not in seen and sum(1 for _, r in selected if r == reason or reason.startswith(r.split("_")[0])) < quota:
                seen.add(doc_id)
                selected.append((doc_id, reason))

    # Top up if any bucket had fewer than its quota
    for bucket in (low_conf, missing_core, multi_page, clean_checks):
        for _, doc_id, reason in bucket:
            if len(selected) >= max_docs:
                break
            if doc_id not in seen:
                seen.add(doc_id)
                selected.append((doc_id, reason))

    return selected[:max_docs]


def main():
    parser = argparse.ArgumentParser(description="Build Label Studio import tasks from dev proposals.")
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/dev/final"))
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/label_studio/import_tasks.json"))
    parser.add_argument("--max-docs", type=int, default=15)
    args = parser.parse_args()

    split_info = load_split("dev")
    dev_ids = split_info["ids"]

    extractions = {}
    with (args.run_dir / "extractions.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            extractions[rec["id"]] = rec

    proposals_by_doc: dict[str, list[dict]] = defaultdict(list)
    with (args.run_dir / "proposals.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            proposals_by_doc[p["doc_id"]].append(p)

    selected = select_review_docs(dev_ids, extractions, proposals_by_doc, max_docs=args.max_docs)
    tasks = []

    for doc_id, reason in selected:
        props = proposals_by_doc.get(doc_id, [])
        # Always include page 1, plus any other page that has a proposal (cap at page 2 for review speed)
        pages_to_review = sorted({1, *(p["page"] for p in props if p["page"] <= 2)})

        for page_num in pages_to_review:
            _, pw, ph = render_page_png(doc_id, page_num)
            page_props = [p for p in props if p["page"] == page_num]

            result = []
            confs = []
            model_version = "unknown"
            for p in page_props:
                model_version = p["model_version"]
                region_id = p["proposal_id"]
                pct = pixel_box_to_ls_pct(p["box"], pw, ph)
                if p.get("confidence") is not None:
                    confs.append(p["confidence"])

                # Linked RectangleLabels + per-region TextArea sharing the exact same region `id`
                result.append({
                    "id": region_id,
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "original_width": pw,
                    "original_height": ph,
                    "image_rotation": 0,
                    "value": {
                        **pct,
                        "rotation": 0,
                        "rectanglelabels": [p["field"]],
                    },
                })
                result.append({
                    "id": region_id,
                    "from_name": "transcription",
                    "to_name": "image",
                    "type": "textarea",
                    "original_width": pw,
                    "original_height": ph,
                    "image_rotation": 0,
                    "value": {
                        **pct,
                        "rotation": 0,
                        "text": [p["value"]],
                    },
                })

            tasks.append({
                "data": {
                    "image": f"/data/local-files/?d=pages/{doc_id}_p{page_num}.png",
                    "doc_id": doc_id,
                    "page": page_num,
                    "page_width": pw,
                    "page_height": ph,
                    "selection_reason": reason,
                },
                "predictions": [
                    {
                        "model_version": model_version,
                        "score": round(sum(confs) / len(confs), 4) if confs else 0.0,
                        "result": result,
                    }
                ],
            })

    schema = json.loads(IMPORT_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=tasks, schema=schema)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")

    print(f"Prepared {len(tasks)} Label Studio tasks across {len(selected)} dev documents -> {args.out_json}")
    for doc_id, reason in selected:
        n_p = len(proposals_by_doc.get(doc_id, []))
        print(f"  - {doc_id} | reason={reason} | proposals={n_p}")


if __name__ == "__main__":
    main()