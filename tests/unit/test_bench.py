import importlib.util,pathlib,random,unittest
p=pathlib.Path(__file__).resolve().parents[2]/'bench/run.py';spec=importlib.util.spec_from_file_location('bench',p);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
class BenchmarkTests(unittest.TestCase):
 def test_seeded_workloads(self):
  for w in ['unique','shared','skewed','shift']:self.assertEqual(b.workload(w,4,random.Random(42)),b.workload(w,4,random.Random(42)))
 def test_percentile(self):self.assertEqual(b.percentile([4,1,3,2],.5),2);self.assertIsNone(b.percentile([],.99))
 def test_failure_accounting(self):
  r=[{'success':True,'status':200,'output_tokens':3,'prompt_tokens':8,'reused_tokens':4,'ttft_ms':10,'tpot_ms':2,'queue_ms':1},{'success':False,'status':429}]
  s=b.summary(r,2,100,10);self.assertEqual(s['rejection_rate'],.5);self.assertEqual(s['goodput_requests_per_s'],.5);self.assertEqual(s['cache_hit_token_ratio'],.5)
 def test_unmeasured_reuse_is_not_zero(self):
  rows=[{'success':True,'status':200,'output_tokens':3,'prompt_tokens':8,'ttft_ms':10,'tpot_ms':2,'reused_tokens':None}]
  self.assertIsNone(b.summary(rows,1,100,10)['cache_hit_token_ratio'])
if __name__=='__main__':unittest.main()
