import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import runner


def record(p, n, ts):
    return dict(build_commit="96ffc6887", backends="CPU", n_threads=4, n_gpu_layers=0,
                n_batch=512, n_ubatch=512, n_depth=0, n_prompt=p, n_gen=n,
                avg_ts=ts, stddev_ts=1, avg_ns=7123456789, stddev_ns=1200000,
                samples_ns=[100]*5, samples_ts=[ts]*5)


class Pilot(unittest.TestCase):
    def setUp(self):
        self.split = [record(0, 128, 20), record(512, 0, 300)]
        self.pg = [record(512, 128, 80)]

    def test_flags(self):
        for backend, layers in (("CPU", "0"), ("CUDA", "99")):
            a, b = runner.commands("exe", "model", backend)
            common = f"exe -m model -ngl {layers} -t 4 -b 512 -ub 512 "
            if backend == "CUDA":
                common += "-v "
            self.assertEqual(a, (common + "-p 512 -n 128 -r 5 -o json").split())
            self.assertEqual(b, (common + "-p 0 -n 0 -pg 512,128 -r 5 -o json").split())

    def test_measured(self):
        m = runner.metrics(self.split, self.pg, "CPU")
        self.assertEqual((m["pp_tps"], m["tg_tps"]), (300, 20))
        self.assertEqual((m["pg_ms"], m["pg_sd_ms"]), (7123.456789, 1.2))

    def test_reject(self):
        for changes in (dict(n_gen=0), dict(samples_ns=[1]), dict(n_threads=8),
                        dict(build_commit="1234567"), dict(backends="CUDA"), dict(avg_ts=float("nan"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runner.metrics(self.split, [dict(self.pg[0], **changes)], "CPU")

    def test_offload(self):
        buf = "load_tensors: CUDA0 model buffer size = 1550.00 MiB"
        msg = "load_tensors: offloaded 29/29 layers to GPU"
        self.assertEqual(runner.check_offload(msg + " " + buf)["layers"], ["29/29"])
        for log in (buf, msg, msg + buf.replace("CUDA0", "CPU"), msg.replace("29/", "0/") + buf,
                    "failed to initialize CUDA " + msg + buf):
            with self.assertRaises(ValueError):
                runner.check_offload(log)

    def test_cuda(self):
        for row in self.split + self.pg:
            row.update(backends="CUDA", n_gpu_layers=99, gpu_info="GPU")
        self.assertEqual(runner.metrics(self.split, self.pg, "CUDA")["ngl"], 99)
        self.pg[0]["gpu_info"] = ""
        with self.assertRaises(ValueError):
            runner.metrics(self.split, self.pg, "CUDA")

    def test_archive(self):
        def fake(cmd, stdout, stderr, check):
            if "oom" in cmd:
                stderr.write(b"out of memory")
                raise subprocess.CalledProcessError(1, cmd)
            stdout.write(json.dumps(self.pg if "-pg" in cmd else self.split).encode())

        with tempfile.TemporaryDirectory() as d, patch("runner.subprocess.run", fake), \
                patch("runner.SHA", hashlib.sha256(b"x").hexdigest()):
            data = Path(d)
            (data / "templates").mkdir()
            template = Path(__file__).resolve().parents[2] / "qwen3-course-data/templates/performance.csv"
            (data / "templates/performance.csv").write_bytes(template.read_bytes())
            model = data / "test model"
            model.write_bytes(b"x")
            self.assertEqual(runner.run(data, "A01-001", "CPU", "bench", model)["status"], "ok")
            for name in ("split.json", "split.log", "pg.json", "pg.log", "commands.json"):
                self.assertTrue((data / "raw/A01-001" / name).is_file())
            with self.assertRaises(ValueError):
                runner.run(data, "A01-001", "CPU", "bench", model)
            self.assertEqual(runner.run(data, "A01-002", "CPU", "oom", model)["status"], "oom")
            model.write_bytes(b"wrong")
            self.assertEqual(runner.run(data, "A01-003", "CPU", "bench", model)["status"], "error")
            self.assertEqual(len((data / "results/A/performance.csv").read_text().splitlines()), 4)


if __name__ == "__main__":
    unittest.main()

