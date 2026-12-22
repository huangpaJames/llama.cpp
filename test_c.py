import tempfile, unittest
from pathlib import Path
from predict import predict_time
from summarize import compare, collect
from sweep_cpu import save, HEAD, parse

class TestC(unittest.TestCase):
    def test_time(self):
        self.assertAlmostEqual(predict_time(512,128,512,32),5)
        for bad in (0,None,"","nan","inf",-1):
            self.assertIsNone(predict_time(512,128,512,bad))
    def test_pg(self):
        r = dict(n_prompt=512,n_gen=128,n_batch=512,n_ubatch=512,n_threads=4,
                 n_gpu_layers=0,avg_ns=5000000000,stddev_ns=20000000,samples_ns=[1]*5)
        self.assertEqual(parse([r],512,128,True,{})["pg_ms"],5000)
        self.assertRaises(ValueError,parse,[r,r],512,128,True,{})
    def test_groups(self):
        a = dict(device_id="A01",experiment="A3",phase="verify",role="baseline",
                 prompt_tokens="512",gen_tokens="128",pg_ms="6000")
        b = dict(a,role="selected",pg_ms="5000")
        self.assertAlmostEqual(compare(a,b),1.2)
        self.assertRaises(ValueError,compare,a,dict(b,device_id="C01"))
        self.assertRaises(ValueError,compare,b,b)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"test.csv"
            save(path,[dict(run_id="x",phase="pilot")]*2,HEAD)
            self.assertRaises(ValueError,collect,[path])
