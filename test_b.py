import unittest
from unittest.mock import patch
from eval_quality import change, extract
from sweep_batch import model

class TestB(unittest.TestCase):
    def test_ratio(self):
        self.assertEqual(change(10.2,10),2)
        self.assertRaises(ValueError,change,10,None)
    def test_log(self):
        self.assertRaises(ValueError,extract,"[1] 8.1")
        log = "over 8 chunks, n_ctx=512, batch_size=512\nFinal estimate: PPL = 9.25 +/- 0.2"
        self.assertEqual(extract(log),9.25)
        self.assertRaises(ValueError,extract,log.replace("8 chunks","7 chunks"))
    def test_hash(self):
        record = dict(quant="Q4_K_M",filename="q4.gguf",model_sha256="a"*64)
        with patch("sweep_batch.read",return_value=[record]), patch("sweep_batch.sha",return_value="b"*64):
            self.assertRaises(ValueError,model,"Q4_K_M")

class BenchTest(unittest.TestCase):
    def setUp(self):
        self.config = dict(threads=4, ngl=99, batch=512, ubatch=512)
        self.pp = dict(n_threads=4, n_gpu_layers=99, n_batch=512, n_ubatch=512,
                       n_prompt=512, n_gen=0, samples_ns=[1000000]*5,
                       avg_ts=512000, stddev_ts=0)
        self.tg = dict(self.pp, n_prompt=0, n_gen=128, avg_ts=128000)

    def test_segments(self):
        from sweep_batch import parse
        values = parse([self.tg, self.pp], 512, 128, False, self.config)
        self.assertEqual(values["pp_tps"], 512000)
        self.assertEqual(values["tg_tps"], 128000)
        self.assertNotIn("pg_ms", values)

    def test_wrong_configuration(self):
        from sweep_batch import parse
        for change in (dict(n_depth=1), dict(n_threads=8), dict(n_ubatch=256),
                       dict(samples_ns=[1]*4), dict(samples_ns=[0]*5),
                       dict(avg_ts=float("nan")), dict(stddev_ts=-1)):
            with self.subTest(change=change):
                self.assertRaises(ValueError, parse, [self.pp, dict(self.tg, **change)],
                                  512, 128, False, self.config)

    def test_default_ubatch(self):
        from sweep_batch import parse
        config = dict(self.config, batch=2048, ubatch=None)
        pp = dict(self.pp, n_batch=2048, n_prompt=2048, n_ubatch=1024)
        values = parse([pp], 2048, 0, False, config)
        self.assertEqual(values["ubatch"], 1024)
        self.assertNotIn("tg_tps", values)
        self.assertRaises(ValueError, parse, [pp, pp], 2048, 0, False, config)

    def test_append_template(self):
        from tempfile import TemporaryDirectory
        from sweep_batch import HEAD, Path, save, read
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"performance.csv"
            p.write_text(",".join(HEAD), encoding="utf-8-sig")
            save(p, [dict(run_id="B01")], HEAD, True)
            self.assertEqual(read(p)[0]["run_id"], "B01")
            self.assertRaises(ValueError, save, p, [], HEAD[::-1], True)

    def test_ppl_invalid(self):
        log = "over 12 chunks, n_ctx=512, batch_size=512\nFinal estimate: PPL = 8.7"
        for invalid in (log + log, log.replace("512", "256"), log.replace("8.7", "0")):
            self.assertRaises(ValueError, extract, invalid)
