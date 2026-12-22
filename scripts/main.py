"""Audit A's measured batch, call C's pinned predictor and optionally screen team candidates."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import m3
from audit_m3 import audit, require
from select_config import number, select_config

C = "9382e7b1f812650a6b8e54f447a884981a40d86f"
BLOB = "05965afecc12c7855ca7664684d607a6db0bd11b"


def predictor():
    source = subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[1]),
                                      "show", C + ":predict.py"])
    digest = hashlib.sha1(b"blob %d\0" % len(source) + source).hexdigest()
    require(digest == BLOB, "Unexpected C predict.py blob")
    namespace = {}
    exec(compile(source, C + ":predict.py", "exec"), namespace)
    return namespace["predict_time"]


def predict(row, fn):
    rid = row["run_id"]
    require((row["owner"], row["device_id"], row["phase"], row["status"]) ==
            ("A", "A01", "formal", "ok"), rid + " requires successful formal A01 data")
    require((row["prompt_tokens"], row["gen_tokens"], row["reps"]) == (512, 128, 5),
            rid + " wrong workload")
    seconds = fn(512, 128, number(row["pp_tps"]), number(row["tg_tps"]))
    actual = number(row["pg_ms"])
    require(seconds is not None and actual > 0, rid + " invalid PP/TG or PG")
    ms = number(seconds * 1000)
    return dict(row, predicted_ms=ms, ape_pct=number(abs(ms-actual)/actual*100))


def screen(scope, rows, manifest, quality, text_hash, reviewed, root, *, synthetic=False):
    phase = "synthetic" if synthetic else "formal"
    require(scope == ("synthetic" if synthetic else "team"), "Team screening excludes standalone/pilot")
    require(set(quality) == set(manifest) == set(m3.FILES), "Incomplete quality set")
    require(len({m["model_sha256"].lower() for m in manifest.values()}) == 3, "Repeated model")
    require(re.fullmatch("[a-f0-9]{64}", text_hash), "Bad eval digest")
    backends = set()
    for quant, q in quality.items():
        rid = q["run_id"]
        require(re.fullmatch(r"[A-Za-z0-9_-]+", rid) and "pilot" not in rid.lower(), "Bad quality ID")
        evidence = reviewed[rid]
        require(evidence["phase"] == phase and q["status"] == "ok" and q["ctx_tokens"] == "512"
                and q["text_sha256"].lower() == text_hash
                and q["model_sha256"].lower() == manifest[quant]["model_sha256"].lower(),
                rid + " quality phase, model, context or corpus mismatch")
        require(isinstance(evidence["tokens"], int) and isinstance(evidence["blocks"], int)
                and evidence["tokens"] >= 4096 and evidence["blocks"] >= 8
                and evidence["blocks"] <= evidence["tokens"] // 512, rid + " insufficient eval")
        backends.add(evidence["backend"].strip())
        log = (root/"raw"/rid/evidence["log"]).resolve()
        require(log.is_relative_to((root/"raw"/rid).resolve()) and log.stat().st_size > 0
                and m3.sha(log) == evidence["log_sha256"], rid + " raw log mismatch")
    require(len(backends) == 1 and "" not in backends, "Mixed or missing backend")
    candidates = []
    for row in rows:
        require(row["phase"] == phase, "Mixed performance phases")
        q = quality[row["quant"]]
        require(row["model_sha256"].lower() == q["model_sha256"].lower(), row["run_id"]+" model mismatch")
        if row["role"] == "candidate":
            candidates.append(dict(row, ppl_change_pct=q["ppl_change_pct"]))
    require(candidates, "No measured candidates")
    return select_config(candidates, synthetic=synthetic)


def run(batch, review=None):
    report = json.loads(batch.read_bytes())
    scope = report["scope"]
    require(scope in ("standalone", "team") and report["phase"] == "formal", "No pilots")
    if review:
        require(scope == "team" and batch.parent.resolve() == (m3.DATA/"results/A").resolve()
                and report["csv"] == "performance.csv", "Team batch required for screening")
    audit(batch)
    fn = predictor()
    rows = [predict(r, fn) for r in report["runs"]]
    result = dict(scope=scope, batch=batch.name, batch_sha256=m3.sha(batch), predictor_commit=C,
                  predictor_blob=BLOB, rows=rows, mape_pct=sum(r["ape_pct"] for r in rows)/len(rows),
                  independent_retest=False)
    if review:
        path = m3.B/"models.csv"
        require(m3.sha(path) == report["manifest_sha256"], "B manifest changed")
        models = m3.table(path, "models.csv")
        require(len(models) == 3, "Need three B models")
        manifest = {m["quant"]:m for m in models}
        quality = m3.quality(m3.B/"quality.csv", manifest)
        text_hash = m3.sha(m3.DATA/"inputs/eval.txt")
        review_data = json.loads(review.read_text(encoding="utf-8-sig"))
        require(review_data["quality_sha256"] == m3.sha(m3.B/"quality.csv")
                and review_data["eval_sha256"] == text_hash, "Review does not cover this quality set")
        result.update(eval_sha256=text_hash, review_sha256=m3.sha(review),
                      quality_sha256=m3.sha(m3.B/"quality.csv"),
                      screening=screen(scope, rows, manifest, quality, text_hash,
                                       review_data["runs"], m3.DATA))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("--review", type=Path, help="A's reviewed formal B raw log index (team only)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    try:
        result = run(args.batch, args.review)
        if args.out:
            with args.out.open("x", encoding="utf-8") as f:
                json.dump(result, f, indent=2, allow_nan=False)
        for r in result["rows"]:
            print(r["run_id"], "%.3f %.3f %.3f" % (r["predicted_ms"], r["pg_ms"], r["ape_pct"]))
        print("MAPE %", result["mape_pct"], result.get("screening", "prediction only"))
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.error(f"Check inputs or pinned C dependency: {exc}")

