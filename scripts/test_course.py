"""Synthetic decision boundaries, no benchmark calls."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import course as c


class TestCourse(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(config=k, ms=t, mib=2000) for k, t in zip(c.KNOBS, [101, 100, 102])]

    def test_pending(self):
        choice, reason = c.decide(self.rows, 4096, 5, 5)
        self.assertEqual(choice, "threads4")
        self.assertIn("pending", reason)

    def test_noise(self):
        self.rows[1]["ms"] = 100.1
        self.assertEqual(c.decide(self.rows, 4096, 5, 1)[0], "default")

    def test_memory(self):
        self.rows[1]["mib"] = 4096
        self.assertEqual(c.decide(self.rows, 4096, 5, 1)[0], "default")
        self.assertEqual(c.decide(self.rows, 2000, 5, 1)[0], "none")

    def test_quality(self):
        self.assertEqual(c.decide(self.rows, 4096, 5, 5.01)[0], "none")

    def test_no_default(self):
        self.assertRaises(ValueError, c.decide, self.rows[1:], 4096, 5, 1)

    def test_invalid(self):
        for bad in [float("nan"), float("inf"), -1, 0]:
            self.assertRaises(ValueError, c.limits, bad, 1)
            self.rows[1]["ms"] = bad
            self.assertRaises(ValueError, c.decide, self.rows, 4096, 5, 1)

    def test_device_workload(self):
        for dev, p, n in [("other", 512, 128), ("A01", 256, 128), ("A01", 512, 32)]:
            args = SimpleNamespace(device=dev, prompt=p, gen=n)
            self.assertRaises(ValueError, c.replay, None, args, 1, None)

    def test_build(self):
        args = SimpleNamespace(work=Path.cwd(), mode="plan", version="other", budget=1, max_ppl=1)
        self.assertRaises(ValueError, c.execute, args)

    def test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin = c.hashlib.sha256(b"").hexdigest()
            c.check_tree(root, pin)
            (root/"quality.csv").write_text("changed")
            self.assertRaises(ValueError, c.check_tree, root, pin)

    def test_commands(self):
        r = c.commands("bench", "a model", 512, 128)
        self.assertEqual(r["default"], ["bench", "-m", "a model", "-p", "0", "-n", "0",
                                       "-pg", "512,128", "-r", "5", "-o", "json"])
        self.assertEqual(r["threads4"], r["default"] + ["-t", "4"])
        self.assertEqual(r["ub1024"], r["default"] + ["-ub", "1024"])
        self.assertRaises(ValueError, c.commands, "a", "b", 0, 1)


class TestLive(unittest.TestCase):
    """Synthetic branches only, no performance evidence."""

    def pairs(self):
        return [dict(config="default" if x=="A" else "threads4",
                     ms=110 if x=="A" else 100, mib=2000) for x in "ABBAABBAAB"]

    def test_pass(self):
        r = c.paired(self.pairs(), "threads4", 4096)
        self.assertEqual((r["choice"], r["wins"]), ("threads4", 5))

    def test_three_wins(self):
        rows = self.pairs()
        rows[1]["ms"] = rows[2]["ms"] = 111
        r = c.paired(rows, "threads4", 4096)
        self.assertGreater(r["ratio"], 1.01)
        self.assertEqual(r["choice"], "default")

    def test_small_gain(self):
        rows = self.pairs()
        for row in rows:
            if row["config"]=="threads4":
                row["ms"]=109.5
        self.assertEqual(c.paired(rows,"threads4",4096)["choice"], "default")

    def test_paired_budget(self):
        r = self.pairs()
        r[1]["mib"] = 4096
        self.assertEqual(c.paired(r,"threads4",4096)["choice"], "default")
        r[0]["mib"] = 4096
        self.assertEqual(c.paired(r,"threads4",4096)["choice"], "none")

    def test_bad_order(self):
        self.assertRaises(ValueError,c.paired,self.pairs()[:-1],"threads4",4096)
        self.assertRaises(ValueError,c.paired,self.pairs()[::-1],"threads4",4096)

    def test_idle(self):
        rows = [["time","0","0"]]*5
        c.idle(rows)
        for bad in ["21","[Unknown Error]"]:
            self.assertRaises(ValueError,c.idle,rows+[["time","0",bad]])

    def test_unsupported(self):
        self.assertRaises(ValueError,c.machine,dict(system="Windows",gpu=[]))

    def test_wrong_knob(self):
        row=dict(config="threads4",params=dict(n_threads=8))
        self.assertRaises(ValueError,c.validate_knob,row,dict(n_threads=14))

    def test_write_once(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"out.json"
            c.save(p, {"before":1})
            self.assertRaises(FileExistsError,c.save,p,{})
            self.assertEqual(c.load(p),{"before":1})

    def test_synthetic_verify_pipeline(self):
        from unittest.mock import patch
        from contextlib import ExitStack
        import types
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root=Path(temp)
            model=root/"fixture"
            model.write_bytes(b"synthetic")
            a=types.SimpleNamespace(work=root,output="screen",calibration=None,device="test",
                                    mode="calibrate",start=1,budget=4096,max_ppl=5)
            plan=dict(mode=a.mode,status="fixture",cwd=str(root),change_pct=1,
                      argv=c.commands("fake","fixture",512,128),model_sha256=c.digest(model),
                      quality="synthetic")
            def synthetic(folder,cmd,k,ctx,runner):
                return dict(id=folder.name,config=k,params=dict(n_threads=4 if k=="threads4" else 14,
                            n_ubatch=1024 if k=="ub1024" else 512),mib=2000,
                            ms=100 if k=="threads4" else 110)
            for name in ["machine","power","probe","measure"]:
                stack.enter_context(patch.object(c,name,return_value={}))
            stack.enter_context(patch.object(c,"parse_live",side_effect=synthetic))
            stack.enter_context(patch.object(c,"os",types.SimpleNamespace(name="nt")))
            self.assertEqual(c.live(a,plan,{})["choice"],"threads4")
            a.mode="verify"
            a.calibration="screen"
            a.output="pairs"
            self.assertRaises(ValueError,c.live,a,plan,{})
            a.start=4
            picks=c.live(a,plan,{})
            self.assertEqual((len(picks["rows"]),picks["wins"]),(10,5))
            self.assertRaises(ValueError,c.live,a,plan,{})

import unittest.mock

class TestCPU(unittest.TestCase):
    def rows(self):
        return [dict(config=k,ms=t,mib=None,params=dict(n_threads=h))
                for k,t,h in [("default",110,8),("threads4",100,4)]]

    def test_no_nvidia(self):
        with unittest.mock.patch.object(c.subprocess,"check_output",side_effect=AssertionError):
            self.assertNotIn("gpu",c.probe(True))

    def test_unsupported_quality(self):
        a=SimpleNamespace(accept_supplement=False)
        self.assertRaises(ValueError,c.cpu_plan,a,{},None,None,None,{})

    def test_cpu_screen(self):
        self.assertEqual(c.cpu_screen(self.rows())[0],"threads4")

    def test_cpu_default_is_four(self):
        rows=self.rows()
        rows[0]["params"]["n_threads"]=4
        self.assertEqual(c.cpu_screen(rows)[0],"default")

    def test_missing_default(self):
        self.assertRaises(ValueError,c.cpu_screen,self.rows()[1:])

    def test_memory_not_zero(self):
        rows=self.rows()
        rows[0]["mib"]=0
        self.assertRaises(ValueError,c.cpu_screen,rows)

    def test_cpu_pairs(self):
        rows=[self.rows()[int(x=="B")] for x in "ABBAABBAAB"]
        self.assertEqual(c.paired(rows,"threads4",None,True)["wins"],5)
        rows[1]["ms"]=180
        self.assertEqual(c.paired(rows,"threads4",None,True)["choice"],"default")

    def test_cpu_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/"llama-bench.exe"
            exe.write_bytes(b"fake")
            a=SimpleNamespace(accept_supplement=True,prompt=64,gen=8,candidate="threads4",cpu_pin=None)
            self.assertRaises(ValueError,c.cpu_plan,a,{},exe,None,None,{})

