import csv, hashlib, json, math, subprocess, sys, time
from datetime import datetime
from pathlib import Path

DATA = Path("../course-data")
OUT = DATA / "results/C"
W = Path("../weights")
HEAD = "run_id,phase,owner,device_id,experiment,role,model_sha256,quant,backend,threads,ngl,batch,ubatch,prompt_tokens,gen_tokens,reps,pp_tps,pp_sd,tg_tps,tg_sd,pg_ms,pg_sd_ms,vram_delta_mib,status".split(",")
DEV = "C01"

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
    return execute(d, cmd, "bench.json")[0], ""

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
    row = dict(run_id=d.name, phase=phase, owner="C", device_id=DEV,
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

from predict import predict_time

def estimate(r):
    return predict_time(r["prompt_tokens"],r["gen_tokens"],r.get("pp_tps"),r.get("tg_tps"))

def sweep(physical,logical,p=512):
    if not (1 <= physical <= logical and p in (512,2048)):
        sys.exit("核对物理核、逻辑线程与输入长度")
    def one(t,role,stage="formal",pg=False):
        return run("C2" if pg else "C1",role,"Q4_K_M","CPU",t,512,512,p,128,stage,pg)
    default = one(None,"baseline")
    if default["status"] != "ok":
        sys.exit("请检查默认组")
    candidates = [default]
    for t in sorted({1,2,4,physical,logical} - {default["threads"]}):
        if t <= logical:
            candidates.append(one(t,"candidate"))
    valid = [r for r in candidates if r["status"] == "ok" and estimate(r) is not None]
    if len(valid) != len(candidates):
        sys.exit("有失败项，请查日志，解决后另起一轮")
    best = min(valid,key=estimate)
    print("预测最佳线程",best["threads"],"预计秒数",estimate(best))
    check = {max(valid,key=lambda r:r[k])["threads"] for k in ("pp_tps","tg_tps")}
    for t in sorted(check):
        repeat = one(None if t == default["threads"] else t,"candidate","verify")
        if repeat["status"] != "ok":
            sys.exit("分段复测失败，先核对日志")
    pairs = []
    for source,role in [(default,"baseline"),(best,"selected")]:
        t = None if source is default else source["threads"]
        pg = one(t,role,"verify",True)
        if pg["status"] != "ok" or any(pg[k] != source[k] for k in
               ("threads","model_sha256","batch","ubatch","ngl","backend")):
            sys.exit("PG 失败或配置改变，不可配对")
        ms = 1000*estimate(source)
        pairs.append(dict(source_id=source["run_id"],pg_id=pg["run_id"],role=role,
                          threads=pg["threads"],pred_ms=ms,actual_ms=pg["pg_ms"],
                          error_pct=abs(ms-pg["pg_ms"])/pg["pg_ms"]*100))
    dest = OUT / ("validation-"+default["run_id"]+".csv")
    save(dest,pairs,list(pairs[0]))
    print(dest)
    if best is default:
        print("默认已是预测最快，两次 PG 仅检验波动")
    else:
        print("PG 加速比",pairs[0]["actual_ms"]/pairs[1]["actual_ms"])

if __name__ == "__main__":
    sweep(*map(int,sys.argv[1:]))
