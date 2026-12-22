import hashlib
import json
import subprocess
from pathlib import Path

MANIFEST_PATH = Path("data/split_manifest.json")


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "uncommitted"


def load_split(split: str) -> dict:
    assert split in {"dev", "test"}, f"Invalid split: {split!r}. Must be 'dev' or 'test'."
    raw_bytes = MANIFEST_PATH.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))

    dev_ids = data["dev_ids"]
    test_ids = data["test_ids"]

    assert len(dev_ids) == 200, f"Expected 200 dev IDs, got {len(dev_ids)}"
    assert len(test_ids) == 150, f"Expected 150 test IDs, got {len(test_ids)}"
    assert len(set(dev_ids)) == 200, "Duplicate IDs found in dev_ids"
    assert len(set(test_ids)) == 150, "Duplicate IDs found in test_ids"
    assert set(dev_ids).isdisjoint(set(test_ids)), "Overlap detected between dev_ids and test_ids"
    assert len(set(dev_ids) | set(test_ids)) == 350, "Split does not cover all 350 documents"

    return {
        "split": split,
        "ids": dev_ids if split == "dev" else test_ids,
        "manifest_path": str(MANIFEST_PATH),
        "manifest_sha256": manifest_sha256,
        "git_commit": get_git_commit(),
    }


if __name__ == "__main__":
    for name in ("dev", "test"):
        info = load_split(name)
        print(f"[{name}] count={len(info['ids'])} sha256={info['manifest_sha256'][:12]} commit={info['git_commit'][:8]}")