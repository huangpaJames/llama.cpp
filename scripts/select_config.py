"""Rank pre-scored A01 configurations without loading quality or predictor modules."""
import argparse
import json
import math
from pathlib import Path


def number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        raise ValueError("Expected a finite number")
    try:
        x = float(value)
    except (ValueError, OverflowError):
        raise ValueError("Expected a finite number") from None
    if not math.isfinite(x):
        raise ValueError("Expected a finite number")
    return x


def select_config(rows, budget_mib=4096, max_ppl_pct=5, *, synthetic=False):
    """Return the fastest eligible run ID and a reason for every exclusion."""
    budget, limit = number(budget_mib), number(max_ppl_pct)
    if min(budget, limit) < 0:
        raise ValueError("Limits must be nonnegative")
    phase = "synthetic" if synthetic else "formal"
    seen, ranked, rejected = set(), [], {}
    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("Each candidate must be an object")
        key = r.get("run_id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("Missing or duplicate run_id")
        seen.add(key)
        reasons = [field for field, expect in (("phase", phase), ("owner", "A"),
                   ("device_id", "A01"), ("status", "ok")) if r.get(field) != expect]
        fields = ["predicted_ms", "ppl_change_pct"]
        if r.get("backend") == "CUDA":
            fields.append("vram_delta_mib")
        elif r.get("backend") != "CPU":
            reasons.append("backend")
        values = {}
        for field in fields:
            try:
                values[field] = number(r.get(field))
            except ValueError:
                reasons.append(field)
        if values.get("predicted_ms", 1) <= 0:
            reasons.append("nonpositive_time")
        if not -100 < values.get("ppl_change_pct", 0) <= limit:
            reasons.append("quality")
        if not 0 <= values.get("vram_delta_mib", 0) <= budget:
            reasons.append("memory")
        if reasons:
            rejected[key] = reasons
        else:
            ranked.append((values["predicted_ms"], key))
    ordered = [key for _, key in sorted(ranked)]
    return dict(phase=phase, selected=ordered[0] if ordered else None,
                eligible=ordered, rejected=rejected)


def demo():
    base = dict(phase="synthetic", owner="A", device_id="A01", status="ok",
                backend="CUDA", predicted_ms=120, ppl_change_pct=5, vram_delta_mib=4096)
    return [dict(base, run_id="fake-ok"),
            dict(base, run_id="fake-memory", predicted_ms=80, vram_delta_mib=4097),
            dict(base, run_id="fake-quality", predicted_ms=70, ppl_change_pct=5.1),
            dict(base, run_id="fake-cpu", backend="CPU", vram_delta_mib=None, predicted_ms=500)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Built-in synthetic data only")
    mode.add_argument("--input", type=Path, help="JSON array of pre-scored formal rows")
    parser.add_argument("--budget-mib", type=float, default=4096)
    parser.add_argument("--max-ppl-pct", type=float, default=5)
    args = parser.parse_args()
    try:
        rows = demo() if args.demo else json.loads(args.input.read_bytes())
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON array")
        result = select_config(rows, args.budget_mib, args.max_ppl_pct, synthetic=args.demo)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["selected"] else 1)

