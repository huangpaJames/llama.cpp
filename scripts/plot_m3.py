"""Plot a single homogeneous M3 batch. Never mix formal and pilot rows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(rows, labels, title, file, phase):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.set_facecolor("#f6f8fb")
    fig.suptitle(title + "    |    " + ("PILOT  ·  LOCAL REBUILD" if phase == "pilot" else "A01 ONLY" if phase == "standalone" else "FORMAL"),
                 color="#193751", weight="bold", fontsize=16)
    for ax, (key, sd, label) in zip(axes.flat, [
            ("pp_tps","pp_sd","PP512  ·  tokens/s"), ("tg_tps","tg_sd","TG128  ·  tokens/s"),
            ("pg_ms","pg_sd_ms","Measured PG512+128  ·  ms"), ("vram_delta_mib",None,"GPU memory delta  ·  MiB")]):
        ax.set_title(label, loc="left", color="#193751")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee5ea")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-.6, len(labels)-.4)
        top = 0
        for i, r in enumerate(rows):
            if key not in r:
                ax.text(i, .05, "N/A", transform=ax.get_xaxis_transform(), ha="center")
                continue
            value, err = r[key], r[sd] if sd else 0
            color = "#798c9b" if r["backend"] == "CPU" else "#087e83"
            ax.bar(i, value, .58, color=color, yerr=err if sd else None, capsize=4, ecolor="#193751")
            ax.annotate(f"{value:,.1f}", (i, value+err), xytext=(0,5), textcoords="offset points",
                        ha="center", color="#193751", fontsize=9)
            top = max(top, value+err)
        ax.set_ylim(0, max(top*1.28,1))
    fig.supxlabel("A01   /   b13361   /   mean ± SD (n=5)   /   memory: sampled peak minus idle mean",
                  color="#47596b", fontsize=10)
    fig.savefig(file, dpi=150)
    plt.close(fig)


def plot(report, folder):
    rows, phase = report["runs"], report["phase"]
    if phase not in ("formal","pilot") or not rows or any(
            r["phase"] != phase or r["device_id"] != "A01" or r["status"] != "ok"
            or r["reps"] != 5 or r["prompt_tokens"] != 512 or r["gen_tokens"] != 128
            for r in rows):
        raise ValueError("Mixed or failed batch")
    fixed = [r for r in rows if r["experiment"] in ("A1","A2")]
    folder.mkdir(parents=True, exist_ok=True)
    if report.get("scope") == "standalone":
        if phase != "formal":
            raise ValueError("No pilot rows in standalone reports")
        phase = "standalone"
    prefix = "pilot-" if phase == "pilot" else "standalone-" if phase == "standalone" else ""
    if any(r["experiment"] == "A1" for r in fixed):
        data = sorted([r for r in fixed if r["experiment"] == "A1"], key=lambda r:r["ngl"])
        if [r["ngl"] for r in data] != [0,7,14,21,99] or len({r["model_sha256"] for r in data}) != 1:
            raise ValueError("Incomplete offload series")
        render(data, ["CPU","7","14","21","99 (29 actual)"], "Q4_K_M  /  requested GPU layers",
               folder/(prefix+"offload.png"), phase)
    if any(r["experiment"] == "A2" for r in fixed):
        by_quant = {r["quant"]:r for r in fixed if r["ngl"] == 99 and r["backend"] == "CUDA"}
        names = ["F16","Q8_0","Q4_K_M"]
        render([by_quant[q] for q in names], names, "CUDA  /  99 requested layers",
               folder/(prefix+"precision.png"), phase)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=Path)
    a = p.parse_args()
    plot(json.loads(a.batch.read_bytes()), a.batch.parents[2]/"figures/A")
