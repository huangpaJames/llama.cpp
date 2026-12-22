# Q8 同精度配置助手（本机校准阶段）

Python 3.11+。probe 不需要项目数据。计划和回放要求原始 Git 字节，尤其不要让文本编辑器、PowerShell 重定向或 Git 换行转换改变 CSV、脚本和日志。所有相对参数路径均以 --work 为基准。请只使用受信目录，保留 JSON 在本机，plan 输出含本机路径。

## 当前隔离环境

在 qwen3-course 根目录用 PowerShell 运行

```powershell
$p='review-033/cli/scripts/course.py'
$opts=@('--work','.','--code','review-033/overlay','--data','publish-033','--manifest','review-033/cli/models.csv')
python -B $p probe --work .
python -B $p replay @opts --device A01
python -B $p replay @opts --device A01 --prompt 2048 --gen 128
python -B $p plan @opts --device local --version b13361 --budget 4096 --max-ppl 5 --bench official-b13361-cu124/verified/llama-bench.exe --model m3-local/weights/q8.gguf
python -B -m unittest discover -s review-033/cli/scripts
```

## 换机器准备

完整 SHA 见 course.py 的 SOURCES。--data 指向资料仓 bcc5feb 的导出根目录，含 delivery/A01-014 和 A01-033。--code 指向四个脚本的组合根目录。以下 Python 在已有两个仓库、具备相应对象的公共父目录执行，输出到全新 local-inputs。脚本和证据均按固定哈希核验。仓库访问权限和 Git 对象需预先具备，未提供模型下载。

```python
from pathlib import Path
from subprocess import check_output
out = Path("local-inputs")
out.mkdir()
def export(repo, ref, path, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(check_output(["git", "-C", repo, "show", ref + ":" + path]))
for ref, name in [("f3e3d2d65", "scripts/runner.py"), ("f3e3d2d65", "scripts/select_config.py"),
                  ("aea5ed464", "sweep_batch.py"), ("9382e7b1f", "predict.py")]:
    export("llama.cpp", ref, name, out/"code"/name)
repo = "qwen3-course-data"
export(repo, "c819694ab", "delivery/B01-20261220-A006/performance/results/B/models.csv", out/"models.csv")
paths = check_output(["git", "-C", repo, "ls-tree", "-r", "--name-only", "bcc5feb77",
                      "--", "delivery/A01-014", "delivery/A01-033"]).decode().splitlines()
for name in paths:
    export(repo, "bcc5feb77", name, out/"data"/name)
```

相应传入 --code local-inputs/code --data local-inputs/data --manifest local-inputs/models.csv，并更改入口路径。B 代码分支旧清单不适用。计划仅支持已固定的 Q8_0 模型及 Windows b13361 CUDA 12.4 程序和四个运行库摘要。程序不执行 benchmark，版本依据固定摘要。命令中的默认组不写调优项，两个候选分别只改 -t 或 -ub。显式设备标签由调用者提供，不能证明硬件一致。probe 读取 Windows CPU、内存和 NVIDIA 查询结果，GPU 信息缺失时不可据此声称 CUDA 可用。

## 判定边界

历史 replay 只允许 A01 的 512/2048 输入、128 生成。A01-033 的六组 PG 按纳秒样本重算均值和样本标准差，显存为整卡峰值减空闲均值。默认也须满足预算。显存严格小于预算，PPL 相对 F16 涨幅不超过给定百分比。质量仅用 A01-015《民法典》单语料补测，待团队认可。默认均值除候选均值至少 1.01 才进入待复验，否则保留默认。verified=false 表示没有独立配对结论。

historical_M4_only 只复核原 M4 阈值下的三方链路，不随本次预算变化。C 的预测秒乘 1000，以实测 PG 为误差分母，A 原选择器按预测值复核。A01-033 没有 PP/TG，不代填或跨机器推算。新机尚需独立校准，记录真实版本、设备、有效卸载、空闲、供电、显存及同负载五个样本，过筛后另取五对交替复测。实测入口见下节。


## 本机校准与独立复测

使用上文的 $p 和 $opts。在受信 Windows 环境、网电和单张 NVIDIA GPU 下运行。依赖 powercfg、nvidia-smi 和已核验的 CUDA 12.4 发布目录。仅支持 CUDA 实测；CPU 或多卡机器请勿使用本入口校准。计划和实测使用同一 --device 标签。不要用历史机器标签代替本机身份。模型文件名建议用 ASCII；程序以模型目录为 cwd，避免 b13361 将中文父目录写坏。仅使用受信的模型目录及完整发布包。只校验工具及四个主要 CUDA 文件，未逐个校验动态加载的其他 DLL。

```powershell
$live=@('--device','LOCAL','--bench','official-b13361-cu124/verified/llama-bench.exe','--model','m3-local/weights/q8.gguf','--candidate','threads4','--backend','CUDA','--version','b13361','--prompt','512','--gen','128','--budget','4096','--max-ppl','5')
python -B $p plan @opts @live
python -B $p calibrate @opts @live --output local-screen --start 101
python -B $p verify @opts @live --calibration local-screen --output local-pairs --start 103
```

示例编号只适用于全新 LOCAL 命名空间。先检查其他目录编号，程序只拒绝已有输出目录和同一校准的编号重叠。若用 both，需给校准预留三个编号。候选可选 threads4、ub1024、both。每进程启用内置预热和 -v 日志，校验真实 CUDA 29/29、实际参数、命令与 PG 样本。启动前等 5 秒，再采集至少 5 秒空闲，缺值时额外等最多 15 秒；有效占用至少 5 个，末项有效，均 ≤20%，显存 ≤256 MiB。显存预算针对实测峰值增量，不能防止瞬时超额。忙碌、断电、输出异常时中止，检查 failure.json 和已完成行，换新目录和编号重启，不复用旧样本。

verify 依赖原始校准目录和相同脚本、模型、设备描述、电源方案、驱动、阈值与参数。重复校验校准记录。没入选则只返回默认或无配置。入选则新进程每次 1 个样本，默认 A、候选 B，顺序 AB BA AB BA AB。均值比至少 1.01 且赢至少 4 对并满足预算才保留候选。设备比较不使用唯一标识，同型号机器仍需人工确认。原始结果含绝对路径，仅本机保留。result.json 的 cwd 和 argv 是重跑 PG 的目录和参数，校准入选仍待复测。仅在需要另行重测时运行下列命令，注意它会再次启动 benchmark。

```python
import json, subprocess
from pathlib import Path
r = json.loads(Path("local-screen/result.json").read_bytes())
if r["argv"]:
    subprocess.run(r["argv"], cwd=r["cwd"], check=True)
```
