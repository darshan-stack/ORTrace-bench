#!/usr/bin/env python3
"""Generate a report with ortrace_bench and validate it against the JSON Schema."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import jsonschema


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", required=True, help="Path to ortrace_bench binary")
    parser.add_argument("--schema", required=True, help="Path to report.schema.json")
    parser.add_argument("--model", required=True, help="Path to a tiny ONNX model")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "report.json"
        subprocess.run(
            [
                args.bench,
                "--model", args.model,
                "--ep", "cpu",
                "--warmup", "1",
                "--runs", "2",
                "--export", str(report_path),
            ],
            check=True,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))

    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(report)
    print("OK: generated report validates against", args.schema)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
