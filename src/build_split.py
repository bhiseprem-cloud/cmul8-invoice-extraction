import json
import random
import statistics
from collections import deque
from pathlib import Path

import imagehash
import pypdfium2 as pdfium
from PIL import ImageStat
from tqdm import tqdm

SEED = 42
DEV_COUNT = 200
TEST_COUNT = 150
PHASH_THRESHOLD = 8  # Hamming distance <= 8 groups near-duplicate templates together

PDF_DIR = Path("data/raw/pdfs")
MANIFEST_OUT = Path("data/split_manifest.json")


def extract_visual_metadata(pdf_path: Path) -> dict:
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        page_count = len(pdf)
        img = pdf[0].render(scale=1.0).to_pil()
    finally:
        pdf.close()

    gray = img.convert("L")
    contrast = round(ImageStat.Stat(gray).stddev[0], 2)
    phash = imagehash.phash(gray)
    return {
        "doc_id": pdf_path.stem,
        "page_count": page_count,
        "is_multipage": page_count > 1,
        "page1_size": [img.width, img.height],
        "contrast_std": contrast,
        "phash": phash,
    }


def cluster_by_phash(meta_by_id: dict[str, dict], threshold: int) -> list[list[str]]:
    """Order-independent connected-components clustering by page-1 phash distance."""
    ids = sorted(meta_by_id.keys())
    adj = {doc_id: [] for doc_id in ids}
    for i, id_a in enumerate(ids):
        h_a = meta_by_id[id_a]["phash"]
        for id_b in ids[i + 1 :]:
            if (h_a - meta_by_id[id_b]["phash"]) <= threshold:
                adj[id_a].append(id_b)
                adj[id_b].append(id_a)

    visited = set()
    clusters = []
    for doc_id in ids:
        if doc_id in visited:
            continue
        comp = []
        q = deque([doc_id])
        visited.add(doc_id)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        clusters.append(sorted(comp))
    return clusters


def assign_proportional(cluster: list[str], dev_ids: list[str], test_ids: list[str]):
    can_dev = len(dev_ids) + len(cluster) <= DEV_COUNT
    can_test = len(test_ids) + len(cluster) <= TEST_COUNT
    if can_dev and can_test:
        if (len(dev_ids) / DEV_COUNT) <= (len(test_ids) / TEST_COUNT):
            dev_ids.extend(cluster)
        else:
            test_ids.extend(cluster)
    elif can_dev:
        dev_ids.extend(cluster)
    elif can_test:
        test_ids.extend(cluster)
    else:
        raise RuntimeError(f"Cluster of size {len(cluster)} could not fit either split.")


def summarize_split(ids: list[str], meta_by_id: dict[str, dict]) -> dict:
    pages = [meta_by_id[d]["page_count"] for d in ids]
    contrasts = [meta_by_id[d]["contrast_std"] for d in ids]
    return {
        "count": len(ids),
        "single_page_count": sum(1 for p in pages if p == 1),
        "multi_page_count": sum(1 for p in pages if p > 1),
        "max_pages": max(pages),
        "median_contrast_std": round(statistics.median(contrasts), 2),
    }


def main():
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    assert len(pdf_files) == 350, f"Expected 350 PDFs in {PDF_DIR}, found {len(pdf_files)}"

    meta_by_id = {}
    for pdf_path in tqdm(pdf_files, desc="Scanning page-1 metadata"):
        m = extract_visual_metadata(pdf_path)
        meta_by_id[m["doc_id"]] = m

    # 1. Group duplicates / near-duplicates together before splitting
    clusters = cluster_by_phash(meta_by_id, PHASH_THRESHOLD)
    multi_doc_clusters = [c for c in clusters if len(c) > 1]
    singletons = [c[0] for c in clusters if len(c) == 1]

    # Compute scan-contrast tercile cutoffs across all 350 docs (no labels used)
    all_contrasts = sorted(m["contrast_std"] for m in meta_by_id.values())
    q1 = all_contrasts[len(all_contrasts) // 3]
    q2 = all_contrasts[(2 * len(all_contrasts)) // 3]

    def contrast_bucket(doc_id: str) -> str:
        c = meta_by_id[doc_id]["contrast_std"]
        return "low" if c <= q1 else ("mid" if c <= q2 else "high")

    rng = random.Random(SEED)
    rng.shuffle(multi_doc_clusters)
    multi_doc_clusters.sort(key=len, reverse=True)

    dev_ids: list[str] = []
    test_ids: list[str] = []

    # 2. Assign multi-doc clusters first so near-duplicates never split across dev/test
    for cluster in multi_doc_clusters:
        assign_proportional(cluster, dev_ids, test_ids)

    # 3. Assign singletons stratified by (is_multipage, scan-contrast bucket)
    strata: dict[tuple[bool, str], list[str]] = {}
    for doc_id in singletons:
        key = (meta_by_id[doc_id]["is_multipage"], contrast_bucket(doc_id))
        strata.setdefault(key, []).append(doc_id)

    for key in sorted(strata.keys()):
        group = strata[key]
        rng.shuffle(group)
        for doc_id in group:
            assign_proportional([doc_id], dev_ids, test_ids)

    dev_ids.sort()
    test_ids.sort()

    # Final integrity assertions
    assert len(dev_ids) == DEV_COUNT, f"Expected {DEV_COUNT} dev IDs, got {len(dev_ids)}"
    assert len(test_ids) == TEST_COUNT, f"Expected {TEST_COUNT} test IDs, got {len(test_ids)}"
    assert set(dev_ids).isdisjoint(set(test_ids)), "Overlap detected between dev and test!"

    manifest = {
        "dataset": "INV-CDIP (350 labeled documents)",
        "seed": SEED,
        "grouping_method": (
            f"Connected-components clustering on page-1 perceptual hash (imagehash.phash), "
            f"Hamming distance <= {PHASH_THRESHOLD}. No ground-truth annotations inspected."
        ),
        "selection_method": (
            "Near-duplicate clusters assigned intact first using proportional 200/150 fill; "
            "remaining singletons stratified by (single-page vs. multi-page, page-1 grayscale contrast tercile) "
            "to balance layout complexity and scan quality across dev and test."
        ),
        "cluster_stats": {
            "total_clusters": len(clusters),
            "multi_doc_clusters": len(multi_doc_clusters),
            "docs_in_multi_doc_clusters": sum(len(c) for c in multi_doc_clusters),
            "largest_cluster_size": max(len(c) for c in clusters),
            "multi_doc_cluster_members": multi_doc_clusters,
        },
        "coverage_summary": {
            "dev": summarize_split(dev_ids, meta_by_id),
            "test": summarize_split(test_ids, meta_by_id),
        },
        "dev_ids": dev_ids,
        "test_ids": test_ids,
    }

    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved frozen manifest to {MANIFEST_OUT}")
    print("Cluster stats:", json.dumps({k: v for k, v in manifest["cluster_stats"].items() if k != "multi_doc_cluster_members"}, indent=2))
    print("Coverage summary:", json.dumps(manifest["coverage_summary"], indent=2))


if __name__ == "__main__":
    main()