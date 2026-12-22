import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pypdfium2 as pdfium
import requests
from tqdm import tqdm

IDS_FILE = Path("data/raw/inv-cdip/test_set.txt")
PDF_DIR = Path("data/raw/pdfs")
META_OUT = Path("data/raw/download_metadata.json")
URL_ROOT = "https://ucsf-idl-dataset.s3.us-east-1.amazonaws.com"


def build_pdf_url(doc_id: str) -> str:
    prefix = "/".join(doc_id[:4])
    return f"{URL_ROOT}/{prefix}/{doc_id}/{doc_id}.pdf"


def download_one(doc_id: str, retries: int = 3) -> dict:
    url = build_pdf_url(doc_id)
    out_path = PDF_DIR / f"{doc_id}.pdf"
    record = {
        "id": doc_id,
        "filename": f"{doc_id}.pdf",
        "fileurl": url,
        "status": "ok",
        "page_count": None,
        "error": None,
    }

    if not (out_path.exists() and out_path.stat().st_size > 100):
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                resp = requests.get(
                    url,
                    timeout=30,
                    headers={"User-Agent": "cmul8-invoice-assignment/1.0"},
                )
                resp.raise_for_status()
                if not resp.content.startswith(b"%PDF"):
                    raise ValueError(f"Non-PDF response (first bytes: {resp.content[:20]!r})")
                out_path.write_bytes(resp.content)
                last_err = None
                break
            except Exception as exc:
                last_err = str(exc)
                time.sleep(attempt * 1.5)
        if last_err:
            record["status"] = "failed"
            record["error"] = last_err
            return record

    try:
        pdf = pdfium.PdfDocument(str(out_path))
        record["page_count"] = len(pdf)
        pdf.close()
    except Exception as exc:
        record["status"] = "corrupt_pdf"
        record["error"] = str(exc)

    return record


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids = [line.strip() for line in IDS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Found {len(doc_ids)} labeled document IDs in {IDS_FILE}")

    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(download_one, doc_id): doc_id for doc_id in doc_ids}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading PDFs"):
            results.append(fut.result())

    results.sort(key=lambda r: r["id"])
    META_OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    ok = sum(1 for r in results if r["status"] == "ok")
    failed = [r for r in results if r["status"] != "ok"]
    print(f"\nDone: {ok}/{len(results)} PDFs ready in {PDF_DIR}")
    if failed:
        print(f"Failed ({len(failed)}):")
        for r in failed[:10]:
            print(f"  - {r['id']}: {r['error']}")


if __name__ == "__main__":
    main()