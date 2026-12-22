"""Regression checks for false passes in numerical evidence accounting."""
import importlib.util
import pathlib
import unittest

path = pathlib.Path(__file__).resolve().parents[2] / 'scripts/numerical-matrix.py'
spec = importlib.util.spec_from_file_location('numerical_matrix', path)
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)


class NumericalEvidenceTests(unittest.TestCase):
    def fixture(self):
        rows = [{'type': 'config'}]
        for fixture in ('original132', 'short', 'varied'):
            rows.append({'type': 'fixture', 'name': fixture})
            for scenario in sorted(matrix.SCENARIOS):
                for chunk in (1, 2, 4, 8, 16, 32, 64):
                    rows.append(dict(type='comparison', fixture=fixture, scenario=scenario,
                                     chunk=chunk, max_abs=0, max_relative=0, mean_abs=0,
                                     cosine=1, top5_overlap=1, same_chunk_max_abs=0, **{'pass': True}))
        rows.append(dict(type='summary', comparisons=168, failures=0, **{'pass': True}))
        return rows

    def test_complete_pass(self):
        self.assertTrue(matrix.validate(self.fixture(), 0)['pass'])

    def test_missing_or_duplicate_comparison(self):
        for duplicate in (False, True):
            rows = self.fixture()
            rows.pop(2)
            if duplicate:
                rows.insert(2, rows[2].copy())
            with self.assertRaises(ValueError):
                matrix.validate(rows, 0)

    def test_nonfinite_metric(self):
        rows = self.fixture()
        rows[2]['max_abs'] = float('nan')
        with self.assertRaises(ValueError):
            matrix.validate(rows, 0)

    def test_threshold_cannot_be_relabeled(self):
        rows = self.fixture()
        rows[2]['max_abs'] = 1e-3
        with self.assertRaises(ValueError):
            matrix.validate(rows, 0)

    def test_failure_requires_nonzero_exit(self):
        rows = self.fixture()
        rows[2].update(max_abs=.88, **{'pass': False})
        rows[-1].update(failures=1, **{'pass': False})
        self.assertEqual(matrix.validate(rows, 1)['failures'], 1)
        with self.assertRaises(ValueError):
            matrix.validate(rows, 0)

    def test_runtime_error_is_not_numerical_failure(self):
        with self.assertRaises(ValueError):
            matrix.validate(self.fixture(), 2)
        with self.assertRaises(ValueError):
            matrix.validate(self.fixture()[:-1], 1)


if __name__ == '__main__':
    unittest.main()
