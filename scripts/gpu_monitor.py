"""A01 GPU0 telemetry. The delta is for the whole card, not one process."""
import csv
import json
import math
import statistics
import subprocess
import time
from contextlib import contextmanager

FIELDS = ("timestamp,uuid,name,driver_version,memory.used,memory.total,"
          "utilization.gpu,temperature.gpu,power.draw,pstate")
COMMAND = ["nvidia-smi", "-i", "0", "--query-gpu=" + FIELDS,
           "--format=csv,noheader,nounits", "-lms", "200"]


def summarize(lines, boundary):
    rows = list(csv.reader(lines, skipinitialspace=True))
    if not 0 < boundary < len(rows) or any(len(r) != 10 for r in rows):
        raise ValueError("Incomplete GPU trace")
    if len({r[1] for r in rows}) != 1 or not rows[0][1].startswith("GPU-"):
        raise ValueError("GPU identity changed or missing")
    used = [float(r[4]) for r in rows]
    if any(not math.isfinite(x) or x < 0 for x in used):
        raise ValueError("Bad memory sample")
    idle = statistics.mean(used[:boundary])
    peak = max(used[boundary:])
    result = dict(uuid=rows[0][1], gpu=rows[0][2], driver=rows[0][3],
                  idle_count=boundary, active_count=len(rows)-boundary,
                  idle_mean_mib=idle, peak_mib=peak, delta_mib=peak-idle)
    for col, name in [(6, "util_pct"), (7, "temperature_c"), (8, "power_w")]:
        values = []
        for row in rows[boundary:]:
            try:
                value = float(row[col])
            except ValueError:
                continue
            if math.isfinite(value):
                values.append(value)
        result["peak_" + name] = max(values, default=None)
    return result


@contextmanager
def monitor(raw, row):
    path = raw / "gpu.csv"
    meta = dict(command=COMMAND, fields=FIELDS.split(","), interval_ms=200, idle_seconds=5)
    with path.open("wb") as out, (raw / "gpu.log").open("wb") as err:
        proc = subprocess.Popen(COMMAND, stdout=out, stderr=err)
        try:
            time.sleep(5)
            boundary = path.read_bytes().count(b"\n")
            meta["idle_count"] = boundary
            if proc.poll() is not None or not boundary:
                raise RuntimeError("GPU sampler failed during baseline")
            yield
        finally:
            stopped = proc.poll() is not None
            if not stopped:
                proc.terminate()
            proc.wait()
            try:
                if stopped:
                    raise ValueError("GPU sampler exited early")
                meta.update(summarize(path.read_text().splitlines(), meta["idle_count"]))
                row["vram_delta_mib"] = meta["delta_mib"]
            except (ValueError, KeyError, csv.Error) as exc:
                meta["error"] = str(exc)
            (raw / "gpu.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if "error" in meta:
        raise ValueError(meta["error"])

