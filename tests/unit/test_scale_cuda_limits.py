#!/usr/bin/env python3
"""host_limits() reads container CPU and memory limits (cgroup v1 and v2) instead of whole-host values."""
import pathlib, sys, tempfile, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]/'bench'))
from scale_cuda import host_limits  # noqa: E402

GB = 10**9

def fake(files):
    d = tempfile.TemporaryDirectory()
    for rel, text in files.items():
        f = pathlib.Path(d.name)/rel; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(text)
    return d

class HostLimits(unittest.TestCase):
    def check(self, files, want):
        with fake(files) as d:
            self.assertEqual(host_limits(d, cpus=128, ram=1000*GB), want)

    def test_no_cgroup_files_uses_machine(self):
        self.check({}, (128, 1000*GB))

    def test_cgroup_v2_limits(self):
        self.check({'sys/fs/cgroup/cpu.max': '1600000 100000\n', 'sys/fs/cgroup/memory.max': str(62*GB)}, (16, 62*GB))

    def test_cgroup_v2_unlimited(self):
        self.check({'sys/fs/cgroup/cpu.max': 'max 100000\n', 'sys/fs/cgroup/memory.max': 'max\n'}, (128, 1000*GB))

    def test_cgroup_v2_fractional_cpus_round_down(self):
        self.check({'sys/fs/cgroup/cpu.max': '750000 100000\n'}, (7, 1000*GB))

    def test_cgroup_v1_limits(self):
        self.check({'sys/fs/cgroup/cpu/cpu.cfs_quota_us': '800000\n', 'sys/fs/cgroup/cpu/cpu.cfs_period_us': '100000\n',
                    'sys/fs/cgroup/memory/memory.limit_in_bytes': str(31*GB)}, (8, 31*GB))

    def test_cgroup_v1_unlimited(self):
        self.check({'sys/fs/cgroup/cpu/cpu.cfs_quota_us': '-1\n', 'sys/fs/cgroup/cpu/cpu.cfs_period_us': '100000\n',
                    'sys/fs/cgroup/memory/memory.limit_in_bytes': '9223372036854771712\n'}, (128, 1000*GB))

    def test_never_above_machine(self):
        self.check({'sys/fs/cgroup/cpu.max': '25600000 100000\n', 'sys/fs/cgroup/memory.max': str(4000*GB)}, (128, 1000*GB))

    def test_real_host_runs(self):
        c, r = host_limits()
        self.assertGreaterEqual(c, 1); self.assertGreater(r, 0)

if __name__ == '__main__':
    unittest.main()
