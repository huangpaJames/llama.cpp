"""Rebuild local candidates using the recipe of B's a26c714e. Never writes results/B."""
import csv
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

from m3 import LOCAL, REV, FILES, check_file, sha, save

SHARDS = ["169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
          "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"]
HF = LOCAL/"hf"
W = LOCAL/"weights"
QUANT = Path("official-b13361-cu124/verified/llama-quantize.exe")


def main():
    for i, digest in enumerate(SHARDS, 1):
        if sha(HF/f"model-{i:05d}-of-00002.safetensors") != digest:
            raise ValueError("Wrong source shard")
    if len(list(HF.glob("*.safetensors"))) != 2:
        raise ValueError("Unexpected source weights")
    if (LOCAL/"candidate.csv").exists() or any(W.glob("*.gguf")):
        raise FileExistsError("Refusing to overwrite existing weights")
    W.mkdir(exist_ok=True)
    cmds = [[sys.executable, "-B", "llama.cpp/convert_hf_to_gguf.py", str(HF),
             "--outtype", "f16", "--outfile", str(W/"f16.gguf")]]
    for q in ("Q4_K_M", "Q8_0"):
        cmds.append([str(QUANT), str(W/"f16.gguf"), str(W/FILES[q][0]), q])
    provenance = dict(recipe="a26c714e7070aefa9c169009dd89a4d76b867605:prepare_model.ps1",
                      source="Qwen/Qwen3-1.7B", revision=REV, phase="local-rebuild",
                      python=sys.version, commands=cmds, quantizer_sha256=sha(QUANT),
                      dependencies={p: importlib.metadata.version(p) for p in
                                    ("torch","numpy","transformers","tokenizers","safetensors")},
                      inputs={p.name:sha(p) for p in HF.iterdir() if p.is_file()})
    save(LOCAL/"build.json", provenance)
    rows = []
    for quant, cmd in zip(("F16", "Q4_K_M", "Q8_0"), cmds):
        print("Building", quant, flush=True)
        with (LOCAL/f"{quant}.log").open("wb") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        path = W/FILES[quant][0]
        row = dict(quant=quant, filename=path.name, model_sha256=sha(path),
                   size_mib=f"{path.stat().st_size/2**20:.6f}", source_revision=REV)
        check_file(path, quant, row)
        print(json.dumps(row), flush=True)
        rows.append(row)
    with (LOCAL/"candidate.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
