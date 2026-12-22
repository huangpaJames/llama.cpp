"""Serial official Q8 pilots. Run from qwen3-course with Python 3.11+."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import gpu_monitor
import runner

DATA = Path("qwen3-course-data")
BENCH = Path("official-b13361-cu124/verified/llama-bench.exe")
MODEL = Path("Qwen3-1.7B-Q8_0.gguf")


def read(path):
    return json.loads(path.read_bytes())


def verify(raw, records, ngl):
    gpu = read(raw / "gpu.json")
    for group in records:
        for r in group:
            if r["build_number"] != 13361 or r["gpu_info"] != gpu["gpu"]:
                raise ValueError("Build or GPU mismatch")
    for stage in ("split", "pg"):
        info = read(raw / (stage + "-offload.json"))
        if set(info["layers"]) != {f"{min(ngl, 29)}/29"}:
            raise ValueError("Actual offload does not match Qwen3-1.7B request")


def preflight():
    reference = read(DATA / "raw/A01-003/provenance.json")
    files = {}
    for name, digest in reference["sha256"].items():
        if Path(name).parent != BENCH.parent:
            continue
        with open(name, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed M1 binary: {name}")
        files[name] = digest
    if BENCH.as_posix() not in files or len(files) < 5:
        raise ValueError("Missing M1 checksums")
    devices = subprocess.check_output([str(BENCH), "--list-devices"], stderr=subprocess.STDOUT)
    if b"CUDA0:" not in devices:
        raise RuntimeError(devices.decode(errors="replace"))
    return dict(source=reference["source"], kind=reference["kind"], sha256=files,
                devices=devices.decode(errors="replace"))


def sweep(start, layers):
    if start < 1 or not layers or len(set(layers)) != len(layers) or not set(layers) <= {7, 14, 21, 99}:
        raise ValueError("Use a positive start and distinct pilot layers from 7 14 21 99")
    ids = [f"A01-{i:03d}" for i in range(start, start+len(layers))]
    with (DATA / "results/A/performance.csv").open(encoding="utf-8-sig") as f:
        existing = {r["run_id"] for r in csv.DictReader(f)}
    dest = DATA / "results/A" / f"sweep-{ids[0]}.json"
    if dest.exists() or any(i in existing or (DATA / "raw" / i).exists() for i in ids):
        raise FileExistsError("Choose unused run IDs for the entire sweep")
    report = dict(phase="pilot", model=MODEL.name, requested=layers, runs=[], **preflight())
    dest.write_text(json.dumps(report, indent=2))
    for run_id, ngl in zip(ids, layers):
        result = runner.run(DATA, run_id, "CUDA", BENCH, MODEL, ngl=ngl,
                            sampler=gpu_monitor.monitor, verify=verify)
        raw = DATA / "raw" / run_id
        entry = dict(run_id=run_id, requested_ngl=ngl, evidence=f"raw/{run_id}",
                     status=result["status"])
        if result["status"] == "ok":
            entry["actual_layers"] = read(raw / "split-offload.json")["layers"][0]
            for key in ("pp_tps", "tg_tps", "pg_ms", "vram_delta_mib"):
                entry[key] = result[key]
        report["runs"].append(entry)
        dest.write_text(json.dumps(report, indent=2))
        print(json.dumps(entry), flush=True)
    return all(r["status"] == "ok" for r in report["runs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=[14, 99])
    args = parser.parse_args()
    raise SystemExit(0 if sweep(args.start, args.layers) else 1)

