"""Offline M3 contract tests with synthetic inputs."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import m3
import runner
from test_runner import record


class Contract(unittest.TestCase):
    def test_scope(self):
        args = SimpleNamespace(standalone=False, rehearsal=False, check_quality=False)
        self.assertEqual(m3.scope_for(args), "team")
        args.standalone = True
        self.assertEqual(m3.scope_for(args), "standalone")
        args.check_quality = True
        with self.assertRaises(ValueError):
            m3.scope_for(args)
        args.rehearsal = True
        args.check_quality = False
        with self.assertRaises(ValueError):
            m3.scope_for(args)
        args.standalone = False
        self.assertEqual(m3.scope_for(args), "pilot")

    def test_standalone_collision_before_bench(self):
        args = SimpleNamespace(standalone=True, rehearsal=False, check_quality=False,
                               start=6, groups=["A3"], weights=Path("."))
        with tempfile.TemporaryDirectory() as tmp, patch.object(m3, "DATA", Path(tmp)), \
                patch.object(m3, "sha",return_value="abc"), patch.object(m3, "models",return_value={}), \
                patch.object(m3.gpu_sweep, "read",return_value={"revision":m3.REV,"source":"Qwen/Qwen3-1.7B"}), \
                patch.object(m3.gpu_sweep, "preflight") as preflight:
            (Path(tmp)/"raw/A01-006").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,"collision"):
                m3.main(args)
            preflight.assert_not_called()

    def test_standalone_excludes_pilot(self):
        from plot_m3 import plot
        row = dict(phase="pilot",device_id="A01",status="ok",reps=5,prompt_tokens=512,
                   gen_tokens=128,experiment="A1")
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            plot(dict(scope="standalone",phase="formal",runs=[row]),Path(tmp))

    def test_matrix(self):
        self.assertEqual(len(m3.PLAN), 8)
        self.assertEqual([n for a,q,n in m3.PLAN if a == "A1"], [0,7,14,21,99])
        self.assertEqual({q for a,q,n in m3.PLAN if n == 99}, set(m3.FILES))

    def test_default_only_load(self):
        split, pg = m3.commands("bench","q4.gguf",None)
        self.assertEqual(split, "bench -m q4.gguf -p 512 -n 128 -r 5 -o json".split())
        self.assertEqual(pg, "bench -m q4.gguf -p 0 -n 0 -pg 512,128 -r 5 -o json".split())

    def test_default_actual_parameters(self):
        rows = [record(512,0,1),record(0,128,1),record(512,128,1)]
        for r in rows:
            r.update(n_batch=2048,n_threads=6,n_gpu_layers=-1,backends="CUDA",gpu_info="GPU")
        self.assertEqual(runner.metrics(rows[:2],rows[2:],"CUDA",ngl=None)["batch"],2048)
        with self.assertRaises(ValueError):
            runner.metrics(rows[:2],rows[2:],"CUDA")
        rows[2]["n_threads"] = 4
        with self.assertRaises(ValueError):
            runner.metrics(rows[:2],rows[2:],"CUDA",ngl=None)

    def test_early_q4_only(self):
        with patch("m3.table", return_value=[{"quant":"Q4_K_M"}]), patch("m3.check_file"):
            m3.models(None, Path("."), {m3.Q4})
            with self.assertRaises(ValueError):
                m3.models(None, Path("."), set(m3.FILES))

    def test_reject_pointer_or_bad_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"q4.gguf"
            p.write_bytes(b"version https://git-lfs.github.com/spec/v1")
            row = dict(source_revision=m3.REV,filename=p.name,size_mib=1000,model_sha256="0"*64)
            with self.assertRaisesRegex(ValueError,"size"):
                m3.check_file(p,m3.Q4,row)
            row["size_mib"] = p.stat().st_size/2**20
            with self.assertRaisesRegex(ValueError,"SHA256"):
                m3.check_file(p,m3.Q4,row)

    def test_bad_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"quality.csv"
            p.write_text("quant,ppl\n")
            with self.assertRaises(ValueError):
                m3.table(p,"quality.csv")

    def test_quality_contract(self):
        rows = [dict(quant=q, model_sha256=str(i)*64, size_mib="10", ppl="20",
                     ppl_change_pct="0", text_sha256="d"*64, device_id="B01",
                     ctx_tokens="512", status="ok", run_id=str(i)) for i,q in enumerate(m3.FILES)]
        models = {r["quant"]:r.copy() for r in rows}
        with patch("m3.table",return_value=rows):
            self.assertEqual(set(m3.quality(None,models)),set(m3.FILES))
            for key,bad in [("ctx_tokens","128"),("ppl","nan"),("status","oom"),
                            ("text_sha256","c"*64),("ppl_change_pct","3"),("model_sha256","a"*64)]:
                with self.subTest(key=key), patch.dict(rows[0], {key:bad}), self.assertRaises(ValueError):
                    m3.quality(None,models)


if __name__ == "__main__":
    unittest.main()
