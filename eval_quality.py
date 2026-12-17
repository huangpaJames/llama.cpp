import math, re, sys
from sweep_batch import OUT, DATA, W, DEV, model, sha, folder, execute, save

HEAD = "run_id,device_id,model_sha256,quant,size_mib,text_sha256,ctx_tokens,ppl,ppl_change_pct,status".split(",")

def extract(log):
    m = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.eE+-]+)",log,re.I)
    if len(m) != 1 or not math.isfinite(float(m[0])) or float(m[0]) <= 0:
        raise ValueError("没有唯一有效的最终 PPL")
    if not re.search(r"over\s+(\d+)\s+chunks,\s*n_ctx=512\b", log):
        raise ValueError("请人工核对分块与上下文日志")
    if int(re.search(r"over\s+(\d+)\s+chunks",log)[1]) < 8:
        raise ValueError("有效完整块不足 8 个")
    return float(m[0])

def change(x, base):
    if not base or base <= 0:
        raise ValueError("缺少 F16 基准")
    return round((x/base-1)*100, 8)

def main(backend, pilot=False):
    from tokenizers import Tokenizer
    if backend not in ("CPU","CUDA"):
        sys.exit("指定 CPU 或 CUDA")
    gpu = backend == "CUDA"
    exe = "build-" + ("gpu" if gpu else "cpu") + "/bin/Release/llama-perplexity.exe"
    text = DATA / "inputs" / ("pilot.txt" if pilot else "eval.txt")
    target = OUT / "pilot" if pilot else OUT
    h = sha(text)
    tok = Tokenizer.from_file(str(W/"hf/tokenizer.json"))
    count = len(tok.encode(text.read_text(encoding="utf-8"),add_special_tokens=False).ids)
    print("自检 token 数",count)
    if count < 4096:
        sys.exit("先补足自写文本")
    batch = folder("PPL-set")
    notes = [f"{DEV} {backend} | {text.name} | {count} tokens | SHA256 {h}"]
    rows,base = [],None
    for q in ("F16","Q8_0","Q4_K_M"):
        r,path = model(q)
        if sha(text) != h:
            sys.exit("文本已变，请整组重测")
        d = folder("PPL")
        row = dict(run_id=d.name,device_id=DEV,model_sha256=r["model_sha256"],
                   quant=q,size_mib=r["size_mib"],text_sha256=h,ctx_tokens=512,status="error")
        cmd = [exe,"-m",str(path),"-f",str(text),"-c","512","-ngl","99" if gpu else "0",
               "-t","4","-b","512","-ub","512"]
        code,_,_ = execute(d,cmd,"stdout.log")
        log = "\n".join((d/f).read_text(encoding="utf-8",errors="replace")
                        for f in ("stdout.log","stderr.log"))
        try:
            if code or sha(text) != h:
                if "out of memory" in log.lower():
                    row["status"] = "oom"
                raise ValueError("工具失败或文本变化")
            x = extract(log)
            chunks = re.search(r"over\s+(\d+)\s+chunks,\s*n_ctx=512\b", log)[1]
            notes.append(f"{d.name} {q} | {chunks} × 512")
            if q == "F16":
                base = x
            row.update(ppl=x,ppl_change_pct=change(x,base),status="ok")
        except ValueError as e:
            print(e)
            (d/"error.txt").write_text(str(e),encoding="utf-8")
        rows.append(row)
        save(batch/"quality.csv",rows,HEAD)
        if row["status"] != "ok":
            sys.exit("该轮未通过，失败记录在 raw，旧表不能当成本轮结果")
    save(target/"quality.csv",rows,HEAD)
    (target/"eval-notes.md").write_text("\n\n".join(notes), encoding="utf-8")
    print("本轮三行已生成",batch,backend,count,h)

if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--pilot"]):
        sys.exit("eval_quality.py CPU|CUDA [--pilot]")
    main(sys.argv[1], len(sys.argv) == 3)
