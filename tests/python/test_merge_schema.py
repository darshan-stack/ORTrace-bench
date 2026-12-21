"""Validate a merged real report against schema/report.schema.json."""

import json
import tempfile
import unittest
from pathlib import Path

import jsonschema

from quantizer_py.merge import calibration_entry, merge_into_report

ROOT = Path(__file__).resolve().parents[2]


class MergeSchemaTest(unittest.TestCase):
    def test_merged_real_report_matches_schema(self):
        schema = json.loads((ROOT / "schema" / "report.schema.json").read_text())
        diagnosis = json.loads((ROOT / "docs" / "results" / "diagnose.json").read_text())
        report_path = ROOT / "docs" / "results" / "mobilenetv2_cpu_run1.json"
        entry = calibration_entry(
            "MinMax", diagnosis["sample_count"], None, diagnosis["avg_sqnr_db"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "merged.json"
            merged = merge_into_report(str(report_path), diagnosis, [entry], str(out))
            on_disk = json.loads(out.read_text())
        self.assertEqual(merged, on_disk)
        jsonschema.Draft202012Validator(schema).validate(on_disk)
        self.assertEqual(on_disk["calibration_comparison"][0]["sample_count"], 100)

    def test_accuracy_and_provenance_notes_merge_and_validate(self):
        schema = json.loads((ROOT / "schema" / "report.schema.json").read_text())
        diagnosis = json.loads((ROOT / "docs" / "results" / "diagnose.json").read_text())
        accuracy = json.loads((ROOT / "docs" / "results" / "accuracy_fp32.json").read_text())
        comparison = json.loads(
            (ROOT / "docs" / "results" / "calibration_comparison.json").read_text()
        )
        report_path = ROOT / "docs" / "results" / "mobilenetv2_cpu_run1.json"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "merged.json"
            merged = merge_into_report(
                str(report_path), diagnosis, comparison, str(out),
                accuracy=accuracy, provenance_notes="real calibration images",
            )
        jsonschema.Draft202012Validator(schema).validate(merged)
        self.assertEqual(merged["accuracy"]["samples"], 500)
        self.assertEqual(merged["provenance"]["is_synthetic"], True)
        self.assertEqual(merged["provenance"]["notes"], "real calibration images")


if __name__ == "__main__":
    unittest.main()
