"""A01 official Q8 pilot only. Run from qwen3-course."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

SHA = "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a"
COMMIT = "96ffc6887ffc1661383339799b5ec9133230cc09"


def commands(exe, model, backend, *, ngl=99):
    common = [str(exe), "-m", str(model), "-ngl", str(ngl) if backend == "CUDA" else "0",
              "-t", "4", "-b", "512", "-ub", "512"]
    if backend == "CUDA":
        common.append("-v")
    for load in (["-p", "512", "-n", "128"], ["-p", "0", "-n", "0", "-pg", "512,128"]):
        yield common + load + ["-r", "5", "-o", "json"]


def check_offload(log):
    if "failed to initialize cuda" in log.lower():
        raise ValueError("CUDA init failed, excluding CPU fallback")
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    buffers = re.findall(r"CUDA(\d+)\s+model buffer size\s*=\s*([\d.]+) MiB", log)
    if not layers or any(not 0 < int(n) <= int(total) for n, total in layers):
        raise ValueError("No confirmed GPU layer offload")
    if not any(dev == "0" and float(mib) > 0 for dev, mib in buffers):
        raise ValueError("No confirmed CUDA0 model buffer")
    return {"layers": [f"{n}/{total}" for n, total in layers],
            "cuda_model_mib": [float(mib) for dev, mib in buffers if dev == "0"]}


def metrics(split, pg, backend, *, ngl=99):
    if len(split) != 2 or len(pg) != 1:
        raise ValueError("Expected two split records and one PG")
    rows = {(r["n_prompt"], r["n_gen"]): r for r in split}
    pp, tg = rows[512, 0], rows[0, 128]
    both = pg[0]
    if (both["n_prompt"], both["n_gen"]) != (512, 128):
        raise ValueError("Missing measured PG")
    default_config = None
    for r in (pp, tg, both):
        commit = r["build_commit"]
        if len(commit) < 7 or not COMMIT.startswith(commit):
            raise ValueError("Unexpected build")
        if ("CUDA" in r["backends"].upper()) != (backend == "CUDA") or (
                backend == "CUDA" and not r.get("gpu_info")):
            raise ValueError("Wrong backend")
        config = [r[k] for k in ("n_threads", "n_gpu_layers", "n_batch", "n_ubatch", "n_depth")]
        if ngl is None:
            if default_config is None:
                default_config = config
            if config != default_config or config[-1] != 0 or min(config[0], config[2], config[3]) <= 0:
                raise ValueError("Inconsistent default config")
        elif config != [4, ngl if backend == "CUDA" else 0, 512, 512, 0]:
            raise ValueError(f"Unexpected config {config}")
        for key in ("samples_ns", "samples_ts"):
            if len(r[key]) != 5 or not all(math.isfinite(x) and x > 0 for x in r[key]):
                raise ValueError("Invalid samples")
        for key in ("avg_ns", "avg_ts", "stddev_ns", "stddev_ts"):
            if not math.isfinite(r[key]) or r[key] < 0 or (key.startswith("avg") and not r[key]):
                raise ValueError(key)
    return dict(threads=pp["n_threads"], ngl=pp["n_gpu_layers"], batch=pp["n_batch"],
                ubatch=pp["n_ubatch"], pp_tps=pp["avg_ts"], pp_sd=pp["stddev_ts"],
                tg_tps=tg["avg_ts"], tg_sd=tg["stddev_ts"],
                pg_ms=both["avg_ns"]/1e6, pg_sd_ms=both["stddev_ns"]/1e6)


@contextmanager
def monitor(raw, row):
    if row["backend"] == "CPU":
        yield
        return
    path = raw / "vram.csv"
    with path.open("wb") as out, (raw / "vram.log").open("wb") as log:
        try:
            proc = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used",
                                     "--format=csv,noheader,nounits", "-lms", "200"],
                                    stdout=out, stderr=log)
        except OSError as exc:
            log.write(str(exc).encode())
            yield
            return
        try:
            time.sleep(5)
            boundary = len(path.read_bytes().splitlines())
            (raw / "idle_count.txt").write_text(str(boundary))
            yield
        finally:
            proc.terminate()
            proc.wait()
    try:
        samples = [int(s.split(",")[-1]) for s in path.read_text().splitlines()]
        if boundary and len(samples) > boundary:
            row["vram_delta_mib"] = max(samples[boundary:]) - statistics.mean(samples[:boundary])
    except ValueError:
        pass


def run(data, run_id, backend, exe, model, *, ngl=99, sampler=monitor, verify=None):
    if not re.fullmatch(r"A01-[0-9]+", run_id):
        raise ValueError("Use A01-001 etc.")
    fields = (data / "templates/performance.csv").read_text(encoding="utf-8-sig").strip().split(",")
    dest = data / "results/A/performance.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size:
        with dest.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fields or any(r["run_id"] == run_id for r in reader):
                raise ValueError("Header mismatch or duplicate run ID")
    raw = data / "raw" / run_id
    raw.mkdir(parents=True)
    row = dict(run_id=run_id, phase="pilot", owner="A", device_id="A01", experiment="A1",
               role="baseline" if backend == "CPU" else "candidate", quant="Q8_0",
               backend=backend, prompt_tokens=512, gen_tokens=128, reps=5, status="error")
    cmds = list(commands(exe, model, backend, ngl=ngl))
    (raw / "commands.json").write_text(json.dumps(cmds, indent=2), encoding="utf-8")
    try:
        with model.open("rb") as f:
            row["model_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        if row["model_sha256"] != SHA:
            raise ValueError("Official Q8 SHA256 mismatch")
        records = []
        with sampler(raw, row):
            for name, cmd in zip(("split", "pg"), cmds):
                path = raw / (name + ".json")
                with path.open("wb") as out, path.with_suffix(".log").open("wb") as log:
                    subprocess.run(cmd, check=True, stdout=out, stderr=log)
                if backend == "CUDA":
                    info = check_offload(path.with_suffix(".log").read_text(encoding="utf-8", errors="replace"))
                    (raw / (name + "-offload.json")).write_text(json.dumps(info, indent=2))
                records.append(json.loads(path.read_bytes()))
        if verify is not None:
            verify(raw, records, ngl)
        row.update(metrics(*records, backend, ngl=ngl))
        row["status"] = "ok"
    except Exception as exc:
        (raw / "runner.log").write_text(repr(exc), encoding="utf-8")
        if any(re.search(rb"out of memory|failed to allocate|cudaErrorMemoryAllocation",
                         p.read_bytes(), re.I) for p in raw.glob("*.log")):
            row["status"] = "oom"
    (raw / "result.json").write_text(json.dumps(row, indent=2))
    with dest.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--backend", choices=["CPU", "CUDA"], required=True)
    parser.add_argument("--data", type=Path, default=Path("qwen3-course-data"))
    parser.add_argument("--model", type=Path, default=Path("Qwen3-1.7B-Q8_0.gguf"))
    parser.add_argument("--bench", type=Path)
    args = parser.parse_args()
    folder = "host" if args.backend == "CPU" else "gpu"
    bench = args.bench or Path(f"build-m1-{folder}/bin/llama-bench.exe")
    result = run(args.data, args.run_id, args.backend, bench, args.model)
    print(json.dumps(result))
    raise SystemExit(result["status"] != "ok")

