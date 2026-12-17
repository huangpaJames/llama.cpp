"""Synthetic screening fixtures; optional real integration via main.py CLI."""
import tempfile
import unittest
from pathlib import Path

import main


class Screening(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.text = "a"*64
        self.models, self.q, self.logs, self.rows = {}, {}, {}, []
        for i, name in enumerate(("F16", "Q8_0", "Q4_K_M")):
            rid = "fake-"+str(i)
            digest = str(i)*64
            self.models[name] = dict(model_sha256=digest)
            self.q[name] = dict(run_id=rid, model_sha256=digest, status="ok", ctx_tokens="512",
                                text_sha256=self.text, ppl_change_pct=[0, 5, 5.1][i])
            log = self.root/"raw"/rid/"test.log"
            log.parent.mkdir(parents=True)
            log.write_bytes(b"synthetic")
            self.logs[rid] = dict(tokens=4096, blocks=8, backend="CPU", phase="synthetic",
                                  log=log.name, log_sha256=main.m3.sha(log))
            self.rows.append(dict(run_id=rid, phase="synthetic", quant=name, owner="A",
                                  device_id="A01", model_sha256=digest, backend="CUDA",
                                  role="candidate", status="ok", predicted_ms=30-i,
                                  vram_delta_mib=[4097,4096,1024][i]))

    def choose(self):
        return main.screen("synthetic", self.rows, self.models, self.q, self.text,
                           self.logs, self.root, synthetic=True)

    def test_limits(self):
        self.assertEqual(self.choose()["eligible"], ["fake-1"])
        self.rows[1]["role"] = "baseline"
        self.assertIsNone(self.choose()["selected"])

    def test_bad_evidence(self):
        for obj, key, value in [(self.logs["fake-0"], "phase", "pilot"),
                                (self.logs["fake-0"], "log_sha256", "f"*64),
                                (self.logs["fake-1"], "blocks", 7),
                                (self.logs["fake-1"], "tokens", 4095),
                                (self.logs["fake-1"], "backend", "CUDA"),
                                (self.q["F16"], "ctx_tokens", "128"),
                                (self.q["Q8_0"], "text_sha256", "b"*64),
                                (self.q["F16"], "status", "failed"),
                                (self.rows[1], "model_sha256", "d"*64),
                                (self.rows[0], "phase", "pilot")]:
            with self.subTest(key=key):
                old, obj[key] = obj[key], value
                with self.assertRaises(ValueError):
                    self.choose()
                obj[key] = old

    def test_scope(self):
        for scope in ("standalone", "pilot"):
            with self.assertRaises(ValueError):
                main.screen(scope, [], {}, {}, "", {}, self.root)

    def test_conversion(self):
        row = dict(run_id="fixture", owner="A", device_id="A01", phase="formal", status="ok",
                   prompt_tokens=512, gen_tokens=128, reps=5, pp_tps=200, tg_tps=100, pg_ms=2000)
        result = main.predict(row, lambda *args: 1.5)
        self.assertEqual((result["predicted_ms"], result["ape_pct"]), (1500, 25))
        with self.assertRaises(ValueError):
            main.predict(row, lambda *args: None)

