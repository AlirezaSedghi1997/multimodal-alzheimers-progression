"""Aggregate-release regressions; standard library only, no governed data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('aggregate_verifier', ROOT / 'analyses/prognostic_value_20261127/verify.py')
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class AggregateReleaseTests(unittest.TestCase):
    def test_current_package_reconciles(self):
        self.assertEqual(CHECK.verify()['contrasts'], 9)

    def test_nested_outcomes_rejected(self):
        with self.assertRaisesRegex(ValueError, 'ROW_LEVEL_FIELD'):
            CHECK.scan({'outer': [{'censoring_reference': [{'event': True, 'time_days': 100}]}]})

    def test_local_path_rejected(self):
        with self.assertRaisesRegex(ValueError, 'LOCAL_PATH'):
            CHECK.scan({'source': 'H:/study/private/file.csv'})

    def test_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.json'
            p.write_text('{"ibs": NaN}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'NONFINITE_JSON'):
                CHECK.load(p)

    def test_aggregate_counts_allowed(self):
        CHECK.scan({'n': 1059, 'events3': 104, 'folds': [{'fold': 1, 'n': 212}]})

    def test_broader_correction_preserves_qualification(self):
        d = CHECK.load(CHECK.ROOT / 'tables/review/screening_tau_performance.json')
        self.assertGreater(d['delta_uno_intervals']['9'][0], 0)
        self.assertLessEqual(d['delta_uno_intervals']['18'][0], 0)


if __name__ == '__main__':
    unittest.main()
