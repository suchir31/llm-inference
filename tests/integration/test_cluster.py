"""Process-level integration tests; no third-party Python packages required."""
import concurrent.futures,json,os,pathlib,signal,subprocess,time,unittest,urllib.error,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[2]
BUILD=ROOT/os.environ.get('CLUSTER_BUILD','build')
def request(url,data=None,headers=None):
    req=urllib.request.Request(url,json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json',**(headers or {})})
    return urllib.request.urlopen(req,timeout=10)
def wait(url):
    for _ in range(200):
        try:
            with request(url) as r:return json.load(r)
        except Exception:time.sleep(.05)
    raise RuntimeError('timeout '+url)
class ClusterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.procs=[];cls.logs=[];cls.base='http://127.0.0.1:18080';cls.workers=[]
        cls.logdir=ROOT/'bench/results/integration-logs';cls.logdir.mkdir(parents=True,exist_ok=True)
        for i in range(3):cls.workers.append(cls.start_worker(i))
        urls=','.join('http://127.0.0.1:'+str(19001+i) for i in range(3))
        cls.launch([str(BUILD/'gateway'),'-listen','127.0.0.1:18080','-workers',urls,'-policy','round-robin'])
        wait(cls.base+'/readyz')
    @classmethod
    def launch(cls,cmd):
        f=(cls.logdir/('process-'+str(len(cls.procs))+'.log')).open('w');cls.logs.append(f);p=subprocess.Popen(cmd,stdout=f,stderr=f);cls.procs.append(p);return p
    @classmethod
    def start_worker(cls,i):
        p=cls.launch([str(BUILD/'worker'),'--port',str(19001+i),'--tick-ms','3']);wait('http://127.0.0.1:'+str(19001+i)+'/readyz');return p
    @classmethod
    def tearDownClass(cls):
        for p in cls.procs:
            if p.poll() is None:p.terminate()
        for p in cls.procs:
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for f in cls.logs:f.close()
    def body(self,stream=False,tokens=8):return {'model':'cluster-model','messages':[{'role':'user','content':'Shared prefix ' * 10+'世界'}],'max_tokens':tokens,'stream':stream}
    def test_01_nonstream_usage(self):
        with request(self.base+'/v1/chat/completions',self.body()) as r:
            x=json.load(r);self.assertEqual(x['usage']['completion_tokens'],8);self.assertEqual(x['choices'][0]['finish_reason'],'length');self.assertEqual(len(x['choices'][0]['message']['content']),8)
    def test_02_sse(self):
        with request(self.base+'/v1/chat/completions',self.body(True)) as r:
            text=r.read().decode();self.assertTrue(text.endswith('data: [DONE]\n\n'));self.assertEqual(text.count('chat.completion.chunk'),9)
    def test_03_concurrent(self):
        def one(i):
            with request(self.base+'/v1/chat/completions',self.body(),{'X-Tenant-ID':str(i)}) as r:return json.load(r)['usage']['completion_tokens']
        with concurrent.futures.ThreadPoolExecutor(8) as pool:self.assertEqual(list(pool.map(one,range(16))),[8]*16)
    def test_04_validation_and_context(self):
        for body in [{},dict(self.body(),top_p=.5),dict(self.body(),max_tokens=8192)]:
            with self.assertRaises(urllib.error.HTTPError) as e:request(self.base+'/v1/chat/completions',body)
            self.assertEqual(e.exception.code,400)
    def test_05_disconnect_reclaims(self):
        r=request(self.base+'/v1/chat/completions',self.body(True,1000));r.readline();r.close();time.sleep(.4)
        for port in range(19001,19004):
            with request('http://127.0.0.1:'+str(port)+'/healthz') as r:self.assertEqual(json.load(r)['active'],0)
    def test_06_deadline(self):
        with self.assertRaises(urllib.error.HTTPError) as e:request(self.base+'/v1/chat/completions',self.body(False,1000),{'X-Timeout-Ms':'30'})
        self.assertIn(e.exception.code,(503,504));time.sleep(.1)
    def test_07_cache_reuse(self):
        hits=[]
        for _ in range(9):
            with request(self.base+'/v1/chat/completions',self.body()) as r:hits.append(int(r.headers['X-Reused-Tokens']));r.read()
        self.assertGreater(max(hits),0)
    def test_08_restart_generation(self):
        with request('http://127.0.0.1:19001/healthz') as r:old=json.load(r)['generation']
        self.workers[0].kill();self.workers[0].wait();time.sleep(3.2)
        with request(self.base+'/v1/chat/completions',self.body()) as r:self.assertEqual(r.status,200);r.read()
        self.workers[0]=self.start_worker(0)
        with request('http://127.0.0.1:19001/healthz') as r:self.assertNotEqual(old,json.load(r)['generation'])
        time.sleep(1.2)
    def test_09_worker_midstream_failure(self):
        # Direct worker stream makes target deterministic; Go no-splice semantics are unit-tested.
        with request('http://127.0.0.1:19002/tokenize',{'messages':self.body()['messages']}) as r:tokens=json.load(r)['tokens']
        r=request('http://127.0.0.1:19002/generate',{'fingerprint':'fake-v1','tokens':tokens,'max_tokens':1000})
        first=r.readline();self.assertIn(b'token',first);self.workers[1].kill();self.workers[1].wait()
        try:remaining=r.read()
        except Exception:remaining=b''
        r.close();self.assertNotIn(b'"type":"done"',remaining)
        self.workers[1]=self.start_worker(1);time.sleep(1.2)
    def test_10_drain(self):
        with request('http://127.0.0.1:19003/drain',{}) as r:r.read()
        with self.assertRaises(urllib.error.HTTPError) as e:request('http://127.0.0.1:19003/readyz')
        self.assertEqual(e.exception.code,503)
        self.workers[2].terminate();self.workers[2].wait(timeout=8);self.workers[2]=self.start_worker(2)
if __name__=='__main__':unittest.main(verbosity=2)
