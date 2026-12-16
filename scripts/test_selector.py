"""Synthetic M2 tests. No hardware or formal measurements required."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import gpu_monitor
import gpu_sweep
import runner
from select_config import demo, select_config


class SelectorTests(unittest.TestCase):
    def choose(self, **changes):
        row = dict(demo()[0], **changes)
        return select_config([row], synthetic=True)["selected"]

    def test_limits_inclusive(self):
        self.assertEqual(self.choose(), "fake-ok")
        self.assertIsNone(self.choose(vram_delta_mib=4096.001))
        self.assertIsNone(self.choose(ppl_change_pct=5.001))
        self.assertTrue(self.choose(ppl_change_pct=-1, vram_delta_mib=0))

    def test_missing_and_nonfinite(self):
        for field in ("predicted_ms", "vram_delta_mib", "ppl_change_pct"):
            for value in (None, "", "nan", float("inf"), True, "bad"):
                with self.subTest(field=field, value=value):
                    self.assertIsNone(self.choose(**{field: value}))
        for changes in (dict(predicted_ms=0), dict(predicted_ms=-1),
                        dict(vram_delta_mib=-1), dict(ppl_change_pct=-100)):
            self.assertIsNone(self.choose(**changes))

    def test_cpu_exemption(self):
        self.assertTrue(self.choose(backend="CPU", vram_delta_mib=None))
        self.assertIsNone(self.choose(backend="CPU", ppl_change_pct=None))

    def test_separation(self):
        self.assertIsNone(select_config(demo())["selected"])
        for changes in (dict(phase="pilot"), dict(phase="verify"), dict(owner="B"),
                        dict(device_id="C01"), dict(status="oom"), dict(status="error"),
                        dict(backend="unknown")):
            self.assertIsNone(self.choose(**changes))
        pilot = dict(demo()[0], phase="pilot")
        self.assertIn("phase", select_config([pilot])["rejected"]["fake-ok"])

    def test_empty_and_no_solution(self):
        self.assertIsNone(select_config([])["selected"])
        self.assertIsNone(select_config(demo(), 0, 0, synthetic=True)["selected"])

    def test_invalid_inputs(self):
        for bad in (-1, "nan", None, True):
            with self.assertRaises(ValueError):
                select_config([], bad)
            with self.assertRaises(ValueError):
                select_config([], max_ppl_pct=bad)
        for rows in ([{}], [None], demo()*2):
            with self.assertRaises(ValueError):
                select_config(rows)

    def test_tie_and_ranking(self):
        rows = demo() + [dict(demo()[0], run_id="fake-aaa", predicted_ms="120")]
        for batch in (rows, rows[::-1]):
            result = select_config(batch, synthetic=True)
            self.assertEqual(result["eligible"], ["fake-aaa", "fake-ok", "fake-cpu"])
            self.assertEqual(result["selected"], "fake-aaa")


class InstrumentationTests(unittest.TestCase):
    def test_samples(self):
        lines = [f"t,GPU-test,name,driver,{m},8192,75,52,N/A,P2" for m in (100, 110, 185, 160)]
        data = gpu_monitor.summarize(lines, 2)
        self.assertEqual(data["delta_mib"], 80)
        self.assertIsNone(data["peak_power_w"])
        self.assertEqual(data["peak_util_pct"], 75)
        for boundary in (0, 4):
            with self.assertRaises(ValueError):
                gpu_monitor.summarize(lines, boundary)
        for bad in ("", lines[0].replace("100", "nan"), lines[0].replace("GPU-test", "GPU-other")):
            with self.assertRaises(ValueError):
                gpu_monitor.summarize(lines + [bad], 2)

    def test_sweep_guards(self):
        for layers in ([], [0], [7, 7], [29]):
            with self.assertRaises(ValueError):
                gpu_sweep.sweep(1, layers)
        with TemporaryDirectory() as folder, patch.object(gpu_sweep, "DATA", Path(folder)):
            dest = Path(folder) / "results/A/performance.csv"
            dest.parent.mkdir(parents=True)
            dest.write_text("run_id\nA01-002\n")
            with self.assertRaises(FileExistsError):
                gpu_sweep.sweep(1, [7, 14])
            self.assertFalse((Path(folder) / "raw").exists())

    def test_commands(self):
        for n in (7, 14, 21, 99):
            for cmd in runner.commands("bench", "model", "CUDA", ngl=n):
                self.assertEqual(cmd[cmd.index("-ngl")+1], str(n))

    def test_wrong_layers(self):
        def read(path):
            if path.name == "gpu.json":
                return {"gpu": "GPU"}
            return {"layers": ["14/29"]}
        with patch.object(gpu_sweep, "read", read):
            records = [[dict(build_number=13361, gpu_info="GPU")]]
            gpu_sweep.verify(Path("."), records, 14)
            with self.assertRaises(ValueError):
                gpu_sweep.verify(Path("."), records, 99)


if __name__ == "__main__":
    unittest.main()

