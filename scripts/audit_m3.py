"""Recompute an A01 batch from the raw measurements before accepting the charts."""
import argparse
import json
import math
import statistics
from pathlib import Path

import gpu_monitor
import m3
import runner


def require(test, message):
    if not test:
        raise ValueError(message)


def audit(batch):
    report = json.loads(batch.read_bytes())
    root = batch.parents[2]
    table = m3.table(batch.parent/report.get("csv","performance.csv"), "performance.csv")
    rows = {r["run_id"]:r for r in table}
    require(len(rows) == len(table), "Duplicate CSV IDs")
    require(report["phase"] in ("pilot", "formal"), "Bad phase")
    require(report["runs"], "No results")
    standalone = report.get("scope") == "standalone"
    if standalone:
        require(report["phase"] == "formal" and report["cross_group_quality"] is False, "Scope mismatch")
        require(report["csv"] == "standalone-performance.csv", "Wrong standalone CSV")
        manifest = batch.parent/report["env"]["manifest_copy"]
        require(m3.sha(manifest) == report["manifest_sha256"], "Manifest hash mismatch")
        models = {m["quant"]:m for m in m3.table(manifest, "models.csv")}
        require(len({r["run_id"] for r in report["runs"]}) == len(report["runs"]), "Repeated run")
    for r in report["runs"]:
        rid = r["run_id"]
        folder = root/"raw"/rid

        def read(name):
            return json.loads((folder/name).read_bytes())

        require(r == read("result.json") and r["status"] == "ok" and r["phase"] == report["phase"], rid)
        require(all(str(r.get(k, "")) == v for k,v in rows[rid].items()), rid+" CSV")
        model = read("model.json")
        require(model["model_sha256"].lower() == r["model_sha256"] and model["source_revision"] == m3.REV,
                rid+" model")
        n = None if r["experiment"] == "A3" else r["ngl"]
        cmds = read("commands.json")
        require(cmds == list(m3.commands(cmds[0][0], cmds[0][2], n)), rid+" argv")
        split, pg = read("split.json"), read("pg.json")
        if standalone:
            require(model == models[r["quant"]], rid+" manifest row")
            require((r["experiment"],r["quant"],n) in m3.PLAN or
                    (r["experiment"],r["quant"],n) == ("A2",m3.Q4,99), rid+" experiment")
            for item in split + pg:
                require(item["backends"] == r["backend"] and
                        Path(item["model_filename"]).name == model["filename"], rid+" backend/model")
                require((r["backend"] == "CUDA") == bool(item["gpu_info"]), rid+" device")
            if n is None:
                require(read("probe-command.json") == cmds[0]+["-v"], rid+" probe command")
                info = runner.check_offload((folder/"probe.log").read_text(errors="replace"))
                require(info == read("probe-offload.json") and set(info["layers"]) == {"29/29"},
                        rid+" default GPU probe")
                runner.metrics(read("probe.json"), pg, "CUDA", ngl=None)
                require(r["vram_delta_mib"] >= min(info["cuda_model_mib"]), rid+" default VRAM")
        metrics = runner.metrics(split, pg, r["backend"], ngl=n)
        require(all(r[k] == v for k,v in metrics.items()), rid+" metrics")
        for s in split + pg:
            p, g = s["n_prompt"], s["n_gen"]
            require(s["build_number"] == 13361, rid+" build")
            key, sd = ("pg_ms","pg_sd_ms") if p*g else ("pp_tps","pp_sd") if p else ("tg_tps","tg_sd")
            values = [x/1e6 if p*g else (p+g)*1e9/x for x in s["samples_ns"]]
            for k, op in [(key, statistics.mean), (sd, statistics.stdev)]:
                require(math.isclose(r[k], op(values), abs_tol=1e-5), rid+" "+k)
        if r["backend"] == "CUDA":
            gpu = read("gpu.json")
            trace = gpu_monitor.summarize((folder/"gpu.csv").read_text().splitlines(), gpu["idle_count"])
            require(trace["delta_mib"] == r["vram_delta_mib"] > 0, rid+" memory")
            if n is not None:
                for stage in ("split","pg"):
                    log = (folder/(stage+".log")).read_text(encoding="utf-8", errors="replace")
                    require(runner.check_offload(log) == read(stage+"-offload.json"), rid+" offload")
                m3.gpu_sweep.verify(folder, [split,pg], n)
        print(rid, r["phase"], r["experiment"], r["quant"], "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch",type=Path)
    audit(parser.parse_args().batch)
