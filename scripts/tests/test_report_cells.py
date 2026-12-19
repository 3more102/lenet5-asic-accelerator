import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

REPORTER = Path(__file__).resolve().parents[1] / "report_cells.py"


class GenericNetlistReport(unittest.TestCase):
    def run_report(self, *designs):
        with TemporaryDirectory() as work:
            files = []
            for i, design in enumerate(designs):
                path = Path(work) / f"block-{i}.json"
                path.write_text(json.dumps(design), encoding="utf-8")
                files.append(str(path))
            return subprocess.run([sys.executable, str(REPORTER), *files], check=False,
                                  capture_output=True, text=True)

    def test_missing_or_incomplete_design_cannot_report_success(self):
        for design in ({}, {"modules": {}}, {"modules": {"actual": {"netnames": {}}}},
                       {"modules": {"actual": {"cells": {}, "netnames": []}}}):
            with self.subTest(design=design):
                result = self.run_report(design)
                self.assertEqual(result.returncode, 1)
                self.assertIn("block-0.json", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_real_zero_counts_and_mixed_inputs(self):
        valid = {"modules": {"actual": {"cells": {}, "netnames": {}}}}
        result = self.run_report(valid)
        self.assertEqual(result.returncode, 0)
        self.assertIn("| `actual` | 0 | 0 |", result.stdout)
        result = self.run_report({}, valid)
        self.assertEqual(result.returncode, 1)
        self.assertIn("| `actual` | 0 | 0 |", result.stdout)
        self.assertIn("block-0.json", result.stderr)
