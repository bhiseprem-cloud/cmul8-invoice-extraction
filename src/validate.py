import json
import sys
from pathlib import Path
from jsonschema import validate


def validate_jsonl(data_path: Path, schema_path: Path):
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    count = 0
    with data_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                validate(instance=record, schema=schema)
            except Exception as exc:
                raise SystemExit(f"Validation failed at {data_path}:{line_num}: {exc}")
            count += 1
    print(f"OK: {count} records in {data_path} passed {schema_path.name}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: uv run python -m src.validate <data.jsonl> <schema.json>")
    validate_jsonl(Path(sys.argv[1]), Path(sys.argv[2]))