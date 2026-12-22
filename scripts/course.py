"""Local CUDA calibration and pinned A01 evidence replay. Python 3.11+."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
import platform
import runpy
import statistics
import subprocess
from pathlib import Path

SOURCES = dict(course="96ffc6887ffc1661383339799b5ec9133230cc09",
               runner="f3e3d2d65792ee93e1f3c93154eb06968e7778bf",
               quant="aea5ed464612be558a18d827cbe7b6340f413701",
               cpu="9382e7b1f812650a6b8e54f447a884981a40d86f",
               models="c819694ab577084dbc91deef6d8edb8838e9a057",
               data="bcc5feb77278213476ba21035a5b476dd83409ac")
PINS = {
    "scripts/runner.py": "6e340c9c10cb41d4874cf220a1bb63fbf9e2540672983e87030ee0f5c3276ebc",
    "scripts/select_config.py": "a7c6bcd3852eae538a8f1e07b8ab3a1314d11e624600bf3869ea0fca17111838",
    "sweep_batch.py": "f2d3ad37b589c8cc409ba4f46a9b556010ad7c9848d262155de406dc62494a8f",
    "predict.py": "4be54789c6e7c70e4aa8b760c8cdde67ec162f9fc734b2f6b1496cbd6057bc8c",
}
MANIFEST = "087d78e342730d16a11cd932417e2f3973045da92e9116a0925f21ed3e810905"
TREES = {"014": "604d7bc7efe48761819f4d8569880c48ccd768fd2b9d84191f3424930ec0690f",
         "033": "5d4258b158e59331aa407403777e7de1b7db4492b082b1e1ad40ad11e93a4e79"}
KNOBS = {"default": [], "threads4": ["-t", "4"], "ub1024": ["-ub", "1024"]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def check_tree(root, pin):
    h = hashlib.sha256()
    for p in sorted(root.rglob("*"), key=lambda x: x.as_posix()):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + bytes.fromhex(digest(p)))
    require(h.hexdigest() == pin, f"{root.name}: missing or modified evidence, check line endings")


def probe():
    info = dict(cpu=platform.processor() or platform.machine(), logical=os.cpu_count(),
                ram_mib=None, gpu=[], system=platform.system())
    if os.name == "nt":
        import ctypes
        import winreg
        buf = (ctypes.c_ulonglong * 8)()
        buf[0] = ctypes.sizeof(buf)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
            info["ram_mib"] = buf[1] // 2**20
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            info["cpu"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    elif "SC_PHYS_PAGES" in os.sysconf_names:
        info["ram_mib"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2**20
    fields = "name,driver_version,compute_cap,memory.total,memory.free,utilization.gpu"
    try:
        text = subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields,
                                        "--format=csv,noheader,nounits"], text=True,
                                       stderr=subprocess.DEVNULL, timeout=10)
        info["gpu"] = [dict(zip(fields.split(","), row, strict=True))
                       for row in csv.reader(text.splitlines(), skipinitialspace=True)]
    except (OSError, subprocess.SubprocessError, ValueError):
        info["gpu_status"] = "NVIDIA telemetry unavailable"
    return info


def limits(budget, limit):
    require(math.isfinite(budget) and budget > 0 and math.isfinite(limit) and limit >= 0,
            "invalid MiB or PPL threshold")


def decide(rows, budget, limit, change, configs=None):
    limits(budget, limit)
    require(math.isfinite(change) and change > -100, "invalid PPL change")
    require([r["config"] for r in rows] == (configs or list(KNOBS)), "missing default or incomplete scan")
    require(all(0 < r[k] < math.inf for r in rows for k in ("ms", "mib")), "invalid measurement")
    if change > limit:
        return "none", "quality exceeds limit"
    if rows[0]["mib"] >= budget:
        return "none", "default outside strict memory budget"
    eligible = [r for r in rows[1:] if r["mib"] < budget and rows[0]["ms"]/r["ms"] >= 1.01]
    if not eligible:
        return "default", "no eligible ratio >= 1.01"
    return min(eligible, key=lambda r: r["ms"])["config"], "pending independent paired verification"


def commands(exe, model, p, n):
    require(min(p, n) > 0, "positive prompt and generation required")
    base = [str(exe), "-m", str(model), "-p", "0", "-n", "0", "-pg", f"{p},{n}",
            "-r", "5", "-o", "json"]
    return {key: base + flags for key, flags in KNOBS.items()}


def replay(raw, args, change, runner):
    require(args.device == "A01" and args.prompt in (512, 2048) and args.gen == 128,
            "only A01 history for 512/2048 + 128 available")
    probe_log = (raw/"probe/pg.log").read_text(encoding="utf8")
    require(set(runner["check_offload"](probe_log)["layers"]) == {"29/29"}, "offload")
    rows = []
    start = 33 if args.prompt == 512 else 46
    for i, config in enumerate(KNOBS):
        path = raw/f"A01-{start+i:03d}"
        cmd = load(path/"command.json")
        require(cmd == commands(cmd[0], cmd[2], args.prompt, args.gen)[config], "command")
        a, = load(path/"pg.json")
        g = load(path/"gpu.json")
        require((a["build_number"], a["build_commit"], a["backends"], a["n_prompt"], a["n_gen"])
                == (13361, SOURCES["course"][:9], "CUDA", args.prompt, args.gen), "build/workload")
        require(a["gpu_info"] == g["gpu"] and a["model_filename"] == cmd[2]
                and a["model_type"].endswith("Q8_0"), "hardware/model")
        identity = [a[k] for k in ("cpu_info", "gpu_info", "model_size")] + [g["driver"]]
        if not i:
            machine = identity
        require(identity == machine, "mixed machine")
        require((a["n_threads"], a["n_batch"], a["n_ubatch"], a["n_gpu_layers"]) ==
                (4 if i == 1 else 14, 2048, 1024 if i == 2 else 512, -1), "resolved settings")
        x = [v / 1e6 for v in a["samples_ns"]]
        require(len(x) == 5 and min(x) > 0, "five PG samples required")
        with (path/"gpu.csv").open() as f:
            mem = [float(row[4]) for row in csv.reader(f)]
        j = g["idle_count"]
        delta = max(mem[j:]) - statistics.mean(mem[:j])
        require(delta == g["delta_mib"], "VRAM")
        rows.append(dict(run=path.name, config=config, ms=statistics.mean(x),
                         sd=statistics.stdev(x), mib=delta))
        rows[-1]["ratio"] = rows[0]["ms"]/rows[-1]["ms"]
    choice, reason = decide(rows, args.budget, args.max_ppl, change)
    return dict(machine=machine, measured=rows, choice=choice, reason=reason, verified=False)


def reference(root, modules, quality):
    # Separate PP/TG validation on the historical M4 batch only.
    rows = modules["sweep_batch.py"]["read"](root/"results/A/performance.csv")
    predict = modules["predict.py"]["predict_time"]
    errors = []
    candidates = []
    for r in rows:
        q = quality[r["quant"]]
        require(r["model_sha256"] == q["model_sha256"] and r["device_id"] == "A01", "M4 join")
        ms = 1000 * predict(r["prompt_tokens"], r["gen_tokens"], r["pp_tps"], r["tg_tps"])
        errors.append(abs(ms / float(r["pg_ms"]) - 1) * 100)
        if r["role"] == "candidate":
            candidates.append(dict(r, predicted_ms=ms, ppl_change_pct=q["ppl_change_pct"]))
    pick = modules["scripts/select_config.py"]["select_config"](candidates)["selected"]
    require(pick == load(root/"selection.json")["screening"]["selected"], "M4 replay mismatch")
    return dict(original_limits_only=True, selected=pick, mape_pct=statistics.mean(errors))

def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def power():
    import ctypes
    buf = ctypes.create_string_buffer(12)
    require(ctypes.windll.kernel32.GetSystemPowerStatus(buf) and buf.raw[0] == 1, "AC required")
    scheme = subprocess.check_output(["powercfg", "/getactivescheme"]).decode(errors="replace")
    return dict(ac=True, scheme=scheme.strip().split("(")[-1].rstrip(")"))


def machine(info):
    require(info["system"] == "Windows" and len(info["gpu"]) == 1,
            "live runs require Windows with one visible NVIDIA GPU")
    card = info["gpu"][0]
    return dict(cpu=info["cpu"], logical=info["logical"], ram=info["ram_mib"],
                gpu=card["name"], driver=card["driver_version"], total=int(card["memory.total"]),
                capability=card["compute_cap"])


def idle(rows):
    use = [float(r[2]) for r in rows if r[2].strip().isdigit()]
    require(len(use) >= 5 and max(use) <= 20 and rows[-1][2].strip().isdigit()
            and max(float(r[1]) for r in rows) <= 256, "busy GPU or missing idle telemetry")


def trace(path):
    with path.open(encoding="utf8") as f:
        return list(csv.reader(f, skipinitialspace=True))


def measure(folder, cmd, host):
    save(folder/"command.json", cmd)
    require(power() == host["power"], "power changed")
    sample = ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,pstate", "-i", "0",
              "--format=csv,noheader,nounits", "-lms", "200"]
    gpu = folder/"gpu.csv"
    time.sleep(5)
    with gpu.open("xb") as out, (folder/"gpu.log").open("xb") as err:
        proc = subprocess.Popen(sample, stdout=out, stderr=err)
        try:
            time.sleep(5)
            before = trace(gpu)
            for _ in range(15):
                if before and before[-1][2].strip().isdigit() and sum(r[2].strip().isdigit() for r in before) >= 5:
                    break
                time.sleep(1)
                before = trace(gpu)
            save(folder/"monitor.json", dict(argv=sample, idle=len(before), power=power()))
            idle(before)
            require(proc.poll() is None, "sampler stopped")
            with (folder/"pg.json").open("xb") as stdout, (folder/"pg.log").open("xb") as stderr:
                subprocess.run(cmd, cwd=host["cwd"], check=True, stdout=stdout, stderr=stderr, timeout=240)
            require(proc.poll() is None, "sampler failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
    save(folder/"end.json", power())


def parse_live(folder, cmd, cfg, ctx, runner):
    require(load(folder/"command.json") == cmd, "command mismatch")
    monitor = load(folder/"monitor.json")
    require(load(folder/"end.json") == monitor["power"] == ctx["power"], "AC/scheme mismatch")
    gpu = trace(folder/"gpu.csv")
    j = monitor["idle"]
    idle(gpu[:j])
    require(len(gpu) >= j+3, "short GPU trace")
    mem = [float(row[1]) for row in gpu]
    require(all(0 <= v <= ctx["host"]["total"] for v in mem), "bad memory sample")
    delta = max(mem[j:]) - statistics.mean(mem[:j])
    require(delta > 0, "missing GPU allocation")
    log = (folder/"pg.log").read_text(encoding="utf8", errors="replace")
    require(set(runner["check_offload"](log)["layers"]) == {"29/29"}, "offload incomplete")
    a, = load(folder/"pg.json")
    require(a["build_number"] == 13361 and a["build_commit"] == SOURCES["course"][:9]
            and a["backends"] == "CUDA" and a["gpu_info"] == ctx["host"]["gpu"]
            and a["cpu_info"].strip() == ctx["host"]["cpu"], "wrong build, backend or device")
    require(Path(a["model_filename"]) == Path(cmd[2]) and a["model_type"].endswith("Q8_0")
            and [a["n_prompt"], a["n_gen"]] == ctx["pg"], "model/workload mismatch")
    samples = [v/1e6 for v in a["samples_ns"]]
    require(len(samples) == int(cmd[cmd.index("-r")+1])
            and all(0 < x < math.inf for x in samples), "invalid samples")
    params = {k: a[k] for k in ("n_threads", "n_batch", "n_ubatch", "n_gpu_layers", "flash_attn")}
    return dict(id=folder.name, config=cfg, ms=statistics.mean(samples), samples=samples,
                sd=statistics.stdev(samples) if len(samples)>1 else None, mib=delta, params=params)


def validate_knob(row, default):
    expected = default.copy()
    if row["config"] == "threads4":
        expected["n_threads"] = 4
    if row["config"] == "ub1024":
        expected["n_ubatch"] = 1024
    require(row["params"] == expected, "unexpected resolved parameters")


def paired(rows, candidate, budget):
    require(len(rows) == 10 and [r["config"] for r in rows] ==
            ["default" if x == "A" else candidate for x in "ABBAABBAAB"], "pair order")
    x, y = [[r["ms"] for r in rows if r["config"] == k] for k in ("default", candidate)]
    require(all(0 < r["ms"] < math.inf and 0 < r["mib"] < math.inf for r in rows), "bad pair")
    ratio = statistics.mean(x)/statistics.mean(y)
    wins = sum(a > b for a, b in zip(x,y))
    choice = candidate if ratio >= 1.01 and wins >= 4 else "default"
    reason = "paired pass" if choice == candidate else "failed ratio or wins"
    if any(r["mib"] >= budget for r in rows):
        choice = "none" if any(r["mib"] >= budget and r["config"] == "default" for r in rows) else "default"
        reason = "paired memory limit"
    return dict(choice=choice, reason=reason, ratio=ratio, wins=wins,
                default_minus_candidate_ms=[a-b for a,b in zip(x,y)],
                means=[statistics.mean(x),statistics.mean(y)], sd=[statistics.stdev(x),statistics.stdev(y)])


def live(a, plan, runner):
    require(a.output and a.start and a.start > 0 and re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,39}", a.device),
            "need --output, positive --start and a simple device label")
    root = (a.work/a.output).resolve()
    verify = a.mode == "verify"
    require(verify == bool(a.calibration), "--calibration only required for verify")
    require(os.name == "nt", "Windows CUDA only")
    here = machine(probe())
    ctx = dict(plan, host=here, power=power(), rule="ratio>=1.01 and 4/5 independent wins",
               warmup="llama-bench built-in per invocation", script_sha256=digest(Path(__file__)))
    ctx.pop("status")
    ctx.pop("mode")
    configs = list(ctx["argv"])
    require(len(configs) >= 2, "missing candidate")

    def command(k, paired_run):
        cmd = ctx["argv"][k].copy()
        if paired_run:
            cmd[cmd.index("-r")+1] = "1"
        return cmd

    def screen(rows):
        for row in rows:
            validate_knob(row, rows[0]["params"])
        return decide(rows, a.budget, a.max_ppl, ctx["change_pct"], configs)

    if verify:
        prev = (a.work/a.calibration).resolve(strict=True)
        source = load(prev/"plan.json")
        require(source["mode"] == "calibrate" and source["context"] == ctx, "calibration context changed")
        old = load(prev/"result.json")
        require(old["plan_sha256"] == digest(prev/"plan.json"), "calibration plan changed")
        prior = [parse_live(prev/rid, command(k, False), k, ctx, runner)
                 for rid,k in zip(source["ids"],configs,strict=True)]
        require(old["rows"] == prior, "calibration changed")
        winner, why = screen(prior)
        require(winner == old["choice"], "screen mismatch")
        if winner in ("none","default"):
            return dict(choice=winner, reason=why, status="no paired run required",
                        cwd=ctx["cwd"], argv=ctx["argv"].get(winner))
        order = ["default" if x == "A" else winner for x in "ABBAABBAAB"]
    else:
        order = configs
    ids = [f"{a.device}-{a.start+i:03d}" for i in range(len(order))]
    if verify:
        require(not set(ids).intersection(source["ids"]), "overlapping calibration IDs")
    require(not root.exists(), "output exists; choose new directory and IDs")
    root.mkdir(parents=True)
    save(root/"plan.json", dict(context=ctx, ids=ids, order=order, mode=a.mode,
                                parent_sha256=digest(prev/"result.json") if verify else None))
    rows = []
    try:
        for rid,k in zip(ids,order):
            folder = root/rid
            folder.mkdir()
            cmd = command(k, verify)
            measure(folder, cmd, ctx)
            row = parse_live(folder, cmd, k, ctx, runner)
            validate_knob(row, prior[0]["params"] if verify else (rows or [row])[0]["params"])
            rows.append(row)
            save(folder/"row.json", row)
        require(digest(Path(ctx["cwd"])/cmd[2]) == ctx["model_sha256"], "model changed")
        if verify:
            result = paired(rows, winner, a.budget)
        else:
            choice, why = screen(rows)
            result = dict(choice=choice, reason=why)
        result.update(rows=rows, paired=verify, cwd=ctx["cwd"], argv=ctx["argv"].get(result["choice"]),
                      quality=ctx["quality"], plan_sha256=digest(root/"plan.json"))
        save(root/"result.json", result)
        return result
    except Exception as exc:
        save(root/"failure.json", dict(id=rid, error=str(exc), completed=len(rows)))
        raise

def execute(a):
    require(a.work.is_dir(), "missing work directory")
    if a.mode == "probe":
        return probe()
    limits(a.budget, a.max_ppl)
    require(a.version == "b13361", "only b13361 is pinned")
    def locate(name):
        require(name, "missing required path")
        return (a.work / name).resolve(strict=True)
    base = locate(a.data)/"delivery"
    m4, scan = [base/f"A01-{n}" for n in TREES]
    for n in TREES:
        check_tree(base/f"A01-{n}", TREES[n])
    manifest = locate(a.manifest)
    require(digest(manifest) == MANIFEST, "need B A006 models.csv (exact Git bytes)")
    code = locate(a.code)
    for name, pin in PINS.items():
        require(digest(code/name) == pin, "unexpected module " + name)
    modules = {name: runpy.run_path(str(code/name)) for name in PINS}
    read = modules["sweep_batch.py"]["read"]
    hashes = {r["quant"]: r["model_sha256"] for r in read(manifest)}
    env = load(scan/"env.json")
    require(hashes == env["models"], "manifest mismatch")
    quality = {r["quant"]: r for r in read(m4/"quality.csv")}
    corpus = digest(m4/"inputs/eval.txt")
    for k, q in quality.items():
        require(q["text_sha256"] == corpus and q["model_sha256"] == hashes[k]
                and q["status"] == "ok" and q["ctx_tokens"] == "512", "quality mismatch")
    change = (float(quality["Q8_0"]["ppl"])/float(quality["F16"]["ppl"])-1)*100
    require(math.isclose(change, float(quality["Q8_0"]["ppl_change_pct"])), "PPL")
    out = dict(mode=a.mode, device=a.device, version=a.version, sources=SOURCES,
               manifest_sha256=MANIFEST, model_sha256=hashes["Q8_0"], text_sha256=corpus,
               quality="A supplement Civil Code, pending team acceptance", change_pct=change,
               strict_budget_mib=a.budget, max_ppl_pct=a.max_ppl, pg=[a.prompt, a.gen], reps=5,
               binary_sha256=env["env"]["sha256"])
    if a.mode == "replay":
        out.update(replay(scan/"raw", a, change, modules["scripts/runner.py"]))
        out["historical_M4_only"] = reference(m4, modules, quality)
    else:
        require(a.device and a.device.strip(), "explicit device label required")
        require(change <= a.max_ppl, "Q8 exceeds quality limit")
        exe, model = locate(a.bench), locate(a.model)
        require(exe.name == "llama-bench.exe", "expected official Windows binary")
        for path, h in out["binary_sha256"].items():
            require(digest(exe.parent/Path(path).name) == h, "unexpected binary or CUDA library")
        require(digest(model) == hashes["Q8_0"], "Q8 model mismatch")
        out.update(cwd=str(model.parent), argv=commands(exe, model.name, a.prompt, a.gen), status="unmeasured; verify CUDA and VRAM before selection")
        out["argv"] = {k: cmd + ["-v"] for k, cmd in out["argv"].items()
                       if k in ("default", a.candidate) or a.candidate == "both"}
        if a.mode in ("calibrate", "verify"):
            return live(a, out, modules["scripts/runner.py"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["probe", "plan", "replay", "calibrate", "verify"])
    p.add_argument("--work", type=Path, required=True)
    for name in ("manifest", "code", "data", "bench", "model", "device"):
        p.add_argument("--" + name)
    p.add_argument("--version", default="b13361")
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--gen", type=int, default=128)
    p.add_argument("--budget", type=float, default=4096)
    p.add_argument("--max-ppl", type=float, default=5)
    p.add_argument("--candidate", choices=["threads4","ub1024","both"], default="both")
    p.add_argument("--output")
    p.add_argument("--calibration")
    p.add_argument("--start", type=int)
    p.add_argument("--backend", choices=["CUDA"], default="CUDA", help="live CPU unsupported")
    a = p.parse_args()
    try:
        if a.mode == "replay":
            require(not a.bench and not a.model, "replay uses archived evidence only")
        print(json.dumps(execute(a), indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError, ArithmeticError, subprocess.SubprocessError, IndexError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()


