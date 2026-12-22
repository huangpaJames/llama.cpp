"""A01 M3. Team, independent A01 performance, or isolated rehearsal."""
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import gpu_monitor
import gpu_sweep
import runner

DATA = Path("qwen3-course-data")
LOCAL = Path("m3-local")
B = DATA / "results/B"
CPU = Path("build-m1-host/bin/llama-bench.exe")
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
FILES = {"Q4_K_M": ("q4.gguf", 15), "F16": ("f16.gguf", 1), "Q8_0": ("q8.gguf", 7)}
Q4 = "Q4_K_M"
PLAN = [("A1", Q4, n) for n in (0, 7, 14, 21, 99)] + [
    ("A3", Q4, None), ("A2", "F16", 99), ("A2", "Q8_0", 99)]
HEX = re.compile("[a-f0-9]{64}")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(path, template):
    header = (DATA / "templates" / template).read_text(encoding="utf-8-sig").strip().split(",")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != header:
            raise ValueError(f"Bad header: {path}")
        rows = list(reader)
    if any(None in r or None in r.values() for r in rows):
        raise ValueError(f"Bad row: {path}")
    return rows


def check_file(path, quant, row):
    import gguf
    if row["source_revision"] != REV or row["filename"] != FILES[quant][0]:
        raise ValueError("Revision or filename mismatch")
    if not math.isclose(path.stat().st_size / 2**20, float(row["size_mib"]), rel_tol=0, abs_tol=0.000001):
        raise ValueError("File size mismatch")
    if sha(path) != row["model_sha256"].lower():
        raise ValueError("SHA256 mismatch")
    model = gguf.GGUFReader(str(path))
    for field, expected in [("general.architecture", "qwen3"), ("qwen3.block_count", 28),
                            ("qwen3.embedding_length", 2048), ("general.file_type", FILES[quant][1])]:
        if model.fields[field].contents() != expected:
            raise ValueError(f"Unexpected {field} in {path}")
    # b13361 can store the tied LM head explicitly. Count its matrix once.
    tensors = {t.name:t.n_elements for t in model.tensors}
    head = tensors.get("output.weight", 0)
    if (len(tensors) != len(model.tensors) or head not in (0, 151936*2048)
            or tensors.get("token_embd.weight") != 151936*2048
            or sum(tensors.values())-head != 1720574976):
        raise ValueError(f"Unexpected tensor count or size: {path}")


def models(manifest, weights, needed):
    rows = table(manifest, "models.csv")
    by_q = {r["quant"]: r for r in rows}
    if len(by_q) != len(rows) or not needed <= by_q.keys() or not by_q.keys() <= FILES.keys():
        raise ValueError("Missing, duplicate or unknown model")
    for q in needed:
        check_file(weights / FILES[q][0], q, by_q[q])
    return by_q


def quality(path, manifest):
    rows = table(path, "quality.csv")
    q = {r["quant"]: r for r in rows}
    if len(rows) != 3 or set(q) != set(FILES) or len({r["text_sha256"] for r in rows}) != 1:
        raise ValueError("Need a single complete quality set")
    if len({r["run_id"] for r in rows}) != 3 or len({r["device_id"] for r in rows}) != 1:
        raise ValueError("Duplicate run or mixed devices")
    base = float(q["F16"]["ppl"])
    for name, r in q.items():
        ppl = float(r["ppl"])
        if (not r["run_id"] or not r["device_id"] or not HEX.fullmatch(r["text_sha256"].lower())
                or r["status"] != "ok" or r["ctx_tokens"] != "512"
                or r["model_sha256"].lower() != manifest[name]["model_sha256"].lower()
                or not math.isclose(float(r["size_mib"]), float(manifest[name]["size_mib"]), abs_tol=1e-6)
                or not math.isfinite(ppl) or ppl <= 0 or not math.isfinite(base) or base <= 0
                or not math.isclose(float(r["ppl_change_pct"]), (ppl/base-1)*100, abs_tol=1e-6)):
            raise ValueError(f"Bad quality row: {name}")
    return q


def commands(exe, path, n):
    if n is None:
        for load in (["-p", "512", "-n", "128"], ["-p", "0", "-n", "0", "-pg", "512,128"]):
            yield [str(exe), "-m", str(path), *load, "-r", "5", "-o", "json"]
    else:
        yield from runner.commands(exe, path, "CUDA" if n else "CPU", ngl=n)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def measure(raw, run_id, spec, path, model, pilot):
    experiment, quant, n = spec
    cuda = n != 0
    backend = "CUDA" if cuda else "CPU"
    exe = gpu_sweep.BENCH if cuda else CPU
    cmds = list(commands(exe, path, n))
    raw.mkdir(parents=True)
    save(raw/"commands.json", cmds)
    save(raw/"model.json", model)
    row = dict(run_id=run_id, phase="pilot" if pilot else "formal", owner="A", device_id="A01",
               experiment=experiment, role="baseline" if n in (0, None) else "candidate",
               quant=quant, model_sha256=model["model_sha256"].lower(), backend=backend,
               prompt_tokens=512, gen_tokens=128, reps=5, status="error")
    records = []
    try:
        if sha(path) != row["model_sha256"]:
            raise ValueError("Model changed")
        with (gpu_monitor.monitor if cuda else runner.monitor)(raw, row):
            for stage, cmd in zip(("split", "pg"), cmds):
                log = raw / (stage + ".log")
                out = raw / (stage + ".json")
                with out.open("wb") as f, log.open("wb") as e:
                    subprocess.run(cmd, stdout=f, stderr=e, check=True, timeout=1200)
                if cuda and n is not None:
                    save(raw/(stage+"-offload.json"), runner.check_offload(log.read_text(errors="replace")))
                records.append(json.loads(out.read_bytes()))
        if cuda and n is not None:
            gpu_sweep.verify(raw, records, n)
        if cuda:
            gpu = gpu_sweep.read(raw/"gpu.json")
            if gpu["delta_mib"] <= 0 or any(r["gpu_info"] != gpu["gpu"] for rs in records for r in rs):
                raise ValueError("Missing CUDA activity")
        if any(r["build_number"] != 13361 for rs in records for r in rs):
            raise ValueError("Unexpected build number")
        if any(r["backends"] != backend or Path(r["model_filename"]).name != path.name
               or (not cuda and r.get("gpu_info")) for group in records for r in group):
            raise ValueError("Unexpected backend or file")
        row.update(runner.metrics(*records, backend, ngl=n))
        if n is None:
            # Log-only diagnostic, kept outside timing and memory samples.
            probe = cmds[0] + ["-v"]
            save(raw/"probe-command.json", probe)
            with (raw/"probe.json").open("wb") as out, (raw/"probe.log").open("wb") as err:
                subprocess.run(probe, stdout=out, stderr=err, timeout=300, check=True)
            info = runner.check_offload((raw/"probe.log").read_text(errors="replace"))
            save(raw/"probe-offload.json", info)
            runner.metrics(gpu_sweep.read(raw/"probe.json"), records[1], backend, ngl=None)
            if set(info["layers"]) != {"29/29"} or gpu["delta_mib"] < min(info["cuda_model_mib"]):
                raise ValueError("Default Q4 GPU offload not confirmed")
        row["status"] = "ok"
    except Exception as exc:
        (raw/"runner.log").write_text(repr(exc), encoding="utf-8")
        if any(re.search(rb"out of memory|failed to allocate|cudaErrorMemoryAllocation", p.read_bytes(), re.I)
               for p in raw.glob("*.log")):
            row["status"] = "oom"
    save(raw/"result.json", row)
    return row


def scope_for(args):
    if args.check_quality and (args.standalone or args.rehearsal):
        raise ValueError("Only team mode may use B quality data")
    if args.standalone and args.rehearsal:
        raise ValueError("Select one scope")
    return "standalone" if args.standalone else "pilot" if args.rehearsal else "team"


def main(args):
    scope = scope_for(args)
    plan = [p for p in PLAN if p[0] in args.groups]
    if "A2" in args.groups and "A1" not in args.groups:
        plan.append(("A2", Q4, 99))
    pilot = args.rehearsal
    manifest = LOCAL/"candidate.csv" if scope != "team" else B/"models.csv"
    root = LOCAL/"rehearsal" if pilot else DATA
    fingerprint = sha(manifest)
    if args.standalone:
        source = gpu_sweep.read(LOCAL/"build.json")
        if source["revision"] != REV or source["source"] != "Qwen/Qwen3-1.7B":
            raise ValueError("Invalid local source")
    checked = models(manifest, args.weights, {p[1] for p in plan})
    print("Verified", manifest, sorted(checked), flush=True)
    if args.check_quality:
        quality(B/"quality.csv", checked)
        print("Quality schema, model keys and PPL ratios verified")
    if args.start is None:
        return 0
    if args.start <= 0:
        raise ValueError("Positive start required")
    ids = [f"A01-{args.start+i:03d}" for i in range(len(plan))]
    for base in (DATA, LOCAL/"rehearsal"):
        for alternate in (base/"results/A").glob("standalone-performance*.csv"):
            if any(r["run_id"] in ids for r in table(alternate, "performance.csv")):
                raise ValueError("Run ID collision")
        target = base/"results/A/performance.csv"
        used = {r["run_id"] for r in table(target, "performance.csv")} if target.exists() else set()
        if any(i in used or (base/"raw"/i).exists() for i in ids):
            raise ValueError("Run ID collision")
    env = gpu_sweep.preflight()
    if "A1" in args.groups:
        env["cpu_exe_sha256"] = sha(CPU)
    dest = root/"results/A"/("standalone-performance.csv" if args.standalone else "performance.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    summary = dest.with_name(f"m3-{ids[0]}.json")
    if summary.exists():
        raise FileExistsError(summary)
    if sha(manifest) != fingerprint:
        raise ValueError("Manifest changed")
    if args.standalone:
        local_copy = dest.with_name(f"models-{ids[0]}.csv")
        with local_copy.open("xb") as f:
            f.write(manifest.read_bytes())
        env["local_build"] = source
        env["manifest_copy"] = local_copy.name
    report = dict(scope=scope, cross_group_quality=False, csv=dest.name, phase="pilot" if pilot else "formal", manifest=str(manifest),
                  manifest_sha256=sha(manifest), env=env, runs=[])
    save(summary, report)
    fields = (DATA/"templates/performance.csv").read_text(encoding="utf-8-sig").strip().split(",")
    for rid, spec in zip(ids, plan):
        quant = spec[1]
        result = measure(root/"raw"/rid, rid, spec, args.weights/FILES[quant][0], checked[quant], pilot)
        with dest.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not f.tell():
                writer.writeheader()
            writer.writerow(result)
        report["runs"].append(result)
        save(summary, report)
        print(json.dumps(result), flush=True)
    if any(r["status"] != "ok" for r in report["runs"]):
        return 1
    from plot_m3 import plot
    plot(report, root/"figures/A")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=LOCAL/"weights")
    p.add_argument("--groups", nargs="+", choices=("A1", "A2", "A3"), default=["A1","A2","A3"])
    p.add_argument("--start", type=int, help="omit for input validation only")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--standalone", action="store_true", help="A01 local models, performance only")
    mode.add_argument("--rehearsal", action="store_true", help="isolated candidate pilots only")
    p.add_argument("--check-quality", action="store_true")
    try:
        raise SystemExit(main(p.parse_args()))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        p.error(str(e))
