import importlib.util
import pathlib
import unittest

path = pathlib.Path(__file__).resolve().parents[2]/'scripts/analyze-replay-trace.py'
spec = importlib.util.spec_from_file_location('replay_trace', path)
trace = importlib.util.module_from_spec(spec); spec.loader.exec_module(trace)


class TraceTests(unittest.TestCase):
    def row(self, op, value, shape=None):
        return dict(name='Qcur-0', op=op, values=[value], shape=shape or [1,1,1,1])

    def test_duplicate_names_do_not_compare_rope_to_projection(self):
        a = [self.row('MUL_MAT', 1), self.row('ROPE', 9)]
        rows = trace.compare(a, a)
        self.assertEqual([r['max_abs'] for r in rows], [0,0])

    def test_repeated_operation_uses_occurrence(self):
        a = [self.row('RMS_NORM', 1), self.row('RMS_NORM', 9)]
        rows = trace.compare(a, a)
        self.assertEqual([r['max_abs'] for r in rows], [0,0])

    def test_changed_layout_not_flattened_as_equal(self):
        rows = trace.compare([self.row('VIEW',1)], [self.row('VIEW',1,[1,1,2,1])])
        self.assertEqual(rows[0]['status'], 'different_layout')

    def test_nonfinite_trace_is_not_zero_error(self):
        rows = trace.compare([self.row('SOFT_MAX',None)], [self.row('SOFT_MAX',None)])
        self.assertNotIn('max_abs',rows[0])


if __name__ == '__main__':
    unittest.main()
