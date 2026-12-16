import csv, sys
from pathlib import Path
from sweep_cpu import read, save, HEAD, DATA, OUT
from predict import predict_time

def collect(paths):
    rows,seen = [],set()
    for path in paths:
        with path.open(encoding="utf-8-sig",newline="") as f:
            if next(csv.reader(f),None) != HEAD:
                raise ValueError("表头错误 " + str(path))
        for r in read(path):
            rid = r["run_id"]
            if not rid or rid in seen or None in r or None in r.values():
                raise ValueError("编号缺失、重复或错列 " + str(rid))
            seen.add(rid)
            if r["phase"] == "pilot" or r["status"] != "ok":
                print("排除",rid,r["phase"],r["status"])
                continue
            if r["phase"] not in ("formal","verify") or r["reps"] != "5":
                raise ValueError("检查阶段或重复数 " + rid)
            if r["pp_tps"] and r["tg_tps"]:
                s = predict_time(r["prompt_tokens"],r["gen_tokens"],r["pp_tps"],r["tg_tps"])
                if s is None:
                    raise ValueError("无效速度 " + rid)
                r["pred_ms"] = 1000*s
            elif not (r["pg_ms"] or (r["experiment"] == "B2" and r["pp_tps"])):
                raise ValueError("缺少分段或连续数据 " + rid)
            rows.append(r)
    keys = "device_id experiment prompt_tokens gen_tokens model_sha256 backend threads ngl batch ubatch phase run_id".split()
    return sorted(rows,key=lambda r:tuple(r[k] for k in keys))

def compare(base,new):
    for k in ("device_id","experiment","prompt_tokens","gen_tokens","phase"):
        if base[k] != new[k]:
            raise ValueError("不能跨设备、实验、负载或阶段比较")
    if (base["role"],new["role"],base["phase"]) != ("baseline","selected","verify"):
        raise ValueError("需要独立复测的一对基线与推荐记录")
    a,b = float(base["pg_ms"]),float(new["pg_ms"])
    if not (0 < a < float("inf") and 0 < b < float("inf")):
        raise ValueError("PG 耗时无效")
    return a/b

if __name__ == "__main__":
    owners = sys.argv[1:] or ["A","B","C"]
    rows = collect([DATA/"results"/o/"performance.csv" for o in owners])
    save(OUT/"summary.csv",rows,HEAD+["pred_ms"])
    print("已保留",len(rows),"行。按设备、实验和参数排列，未跨行平均。")
