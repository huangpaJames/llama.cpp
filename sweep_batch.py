import os
import csv, hashlib, json, math, subprocess, sys, time
from datetime import datetime
from pathlib import Path

DATA = Path("../course-data")
OUT = DATA / "results/B"
W = Path(os.environ.get("B_WEIGHTS", "../weights"))
HEAD = "run_id,phase,owner,device_id,experiment,role,model_sha256,quant,backend,threads,ngl,batch,ubatch,prompt_tokens,gen_tokens,reps,pp_tps,pp_sd,tg_tps,tg_sd,pg_ms,pg_sd_ms,vram_delta_mib,status".split(",")
DEV = "B01"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save(path, rows, fields, append=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    old = append and path.exists() and path.stat().st_size > 0
    if old:
        with path.open(encoding="utf-8-sig", newline="") as f:
            if next(csv.reader(f)) != fields:
                raise ValueError("表头不一致，请检查 " + str(path))
        with path.open("rb") as f:
            f.seek(-1,2)
            needs_newline = f.read(1) not in (b"\r",b"\n")
        if needs_newline:
            with path.open("ab") as f:
                f.write(b"\n")
    with path.open("a" if old else "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields)
        if not old:
            writer.writeheader()
        writer.writerows(rows)

def model(q):
    rows = [r for r in read(DATA/"results/B/models.csv") if r["quant"] == q]
    if len(rows) != 1:
        raise ValueError("模型清单缺项或重复 " + q)
    r = rows[0]
    path = W / r["filename"]
    if sha(path) != r["model_sha256"].lower():
        raise ValueError("文件与清单哈希不符 " + str(path))
    return r, path

def folder(tag):
    rid = DEV + "-" + tag + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    d = DATA / "raw" / rid
    d.mkdir(parents=True)
    print(rid, flush=True)
    return d

def execute(d, cmd, name):
    (d/"command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
    start = time.time()
    with (d/name).open("wb") as out, (d/"stderr.log").open("wb") as err:
        code = subprocess.run(cmd, stdout=out, stderr=err).returncode
    end = time.time()
    (d/"meta.json").write_text(json.dumps(dict(start=start, end=end, exit=code)), encoding="utf-8")
    return code, start, end

def parse(rows, p, n, pg, expected):
    keys = [(p,n)] if pg else [(p,0)] + ([(0,n)] if n else [])
    if len(rows) != len(keys):
        raise ValueError("意外的负载记录数")
    out = {}
    for i,j in keys:
        matches = [r for r in rows if (r["n_prompt"],r["n_gen"]) == (i,j)]
        if len(matches) != 1:
            raise ValueError("找不到唯一的 PP、TG 或 PG 记录")
        r = matches[0]
        conf = dict(threads=r["n_threads"], ngl=r["n_gpu_layers"],
                    batch=r["n_batch"], ubatch=r["n_ubatch"])
        if any(v is not None and conf[k] != v for k,v in expected.items()):
            raise ValueError("参数或分段配置不一致")
        expected = conf
        if r.get("n_depth",0) != 0 or len(r["samples_ns"]) != 5:
            raise ValueError("深度或重复数不符")
        if any(not math.isfinite(v) or v <= 0 for v in r["samples_ns"]):
            raise ValueError("计时样本无效")
        out.update(conf)
        if pg:
            a,b = "pg_ms","pg_sd_ms"
            x,y = r["avg_ns"]/1e6, r["stddev_ns"]/1e6
        else:
            a,b = ("pp_tps","pp_sd") if i else ("tg_tps","tg_sd")
            x,y = r["avg_ts"],r["stddev_ts"]
        if not (math.isfinite(x) and x > 0 and math.isfinite(y) and y >= 0):
            raise ValueError("无效均值或标准差")
        out[a],out[b] = x,y
    return out

def measure(d, cmd, gpu):
    if not gpu:
        return execute(d, cmd, "bench.json")[0], ""
    smi = ["nvidia-smi","-i","0","--query-gpu=timestamp,memory.used",
           "--format=csv,noheader,nounits","-lms","200"]
    (d/"monitor.txt").write_text(subprocess.list2cmdline(smi), encoding="utf-8")
    with (d/"gpu.csv").open("wb") as log, (d/"gpu-error.log").open("wb") as err:
        proc = subprocess.Popen(smi, stdout=log, stderr=err)
        try:
            time.sleep(6)
            if proc.poll() is not None:
                raise RuntimeError("显存采样失败，检查 gpu-error.log")
            code,start,end = execute(d, cmd, "bench.json")
            time.sleep(0.4)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
    idle,active = [],[]
    for line in (d/"gpu.csv").read_text(errors="replace").splitlines():
        try:
            stamp,mib = line.split(",")
            t = datetime.strptime(stamp.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            val = float(mib)
        except ValueError:
            continue
        if start-5 <= t < start:
            idle.append(val)
        elif start <= t <= end:
            active.append(val)
    if len(idle) < 20 or not active or max(active) < sum(idle)/len(idle):
        print("显存采样不足或异常，留空，检查后另跑")
        return code, ""
    return code, round(max(active)-sum(idle)/len(idle), 3)

def run(exp, role, q, backend, t, b, ub, p, n, phase="formal", pg=False):
    r, path = model(q)
    gpu = backend == "CUDA"
    ngl = 99 if gpu else 0
    exe = "build-" + ("gpu" if gpu else "cpu") + "/bin/Release/llama-bench.exe"
    cmd = [exe,"-m",str(path),"-ngl",str(ngl),"-b",str(b),"-r","5","-o","json","-v"]
    if t is not None:
        cmd += ["-t",str(t)]
    if ub is not None:
        cmd += ["-ub",str(ub)]
    cmd += ["-p","0","-n","0","-pg",f"{p},{n}"] if pg else ["-p",str(p),"-n",str(n)]
    d = folder(exp)
    row = dict(run_id=d.name, phase=phase, owner="B", device_id=DEV,
               experiment=exp, role=role, model_sha256=r["model_sha256"],
               quant=q, backend=backend, prompt_tokens=p, gen_tokens=n, reps=5, status="error")
    try:
        code, vram = measure(d, cmd, gpu)
        if code:
            log = (d/"stderr.log").read_text(errors="replace").lower()
            if "out of memory" in log or "cudaerrormemoryallocation" in log:
                row["status"] = "oom"
            raise ValueError("工具退出码 " + str(code))
        data = json.loads((d/"bench.json").read_bytes())
        row.update(parse(data,p,n,pg,dict(threads=t,ngl=ngl,batch=b,ubatch=ub)))
        row.update(status="ok",vram_delta_mib=vram)
    except Exception as exc:
        print("失败", exc)
        (d/"error.txt").write_text(str(exc), encoding="utf-8")
    save(OUT/"performance.csv",[row],HEAD,True)
    print(row, flush=True)
    return row

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "B1" and len(sys.argv) == 3 and sys.argv[2] in ("CPU","CUDA"):
        for q in ("F16","Q8_0","Q4_K_M"):
            role = "baseline" if q == "F16" else "candidate"
            row = run("B1",role,q,sys.argv[2],4,512,512,512,128)
            if row["status"] != "ok":
                sys.exit("先解决失败项，再做完整对照")
    elif mode in ("B2","verify"):
        verify = mode == "verify"
        if verify and (len(sys.argv) != 3 or not sys.argv[2].isdigit()):
            sys.exit("verify 需要指定微批")
        values = [int(sys.argv[2])] if verify else [128,256,512,1024]
        if any(v not in (128,256,512,1024) for v in values):
            sys.exit("检查微批档位")
        failed = False
        for ub in [None] + values:
            role = "baseline" if ub is None else ("selected" if verify else "candidate")
            row = run("B2",role,"Q4_K_M","CUDA",4,2048,ub,2048,0,
                      "verify" if verify else "formal")
            failed |= row["status"] != "ok"
            if ub is None and row["status"] != "ok":
                sys.exit("先查默认组日志")
        if failed:
            sys.exit("存在失败配置，请检查 raw 日志")
    else:
        sys.exit("用法 B1 CUDA / B1 CPU / B2 / verify 选中值")
