# Qwen3-1.7B 量化与推理优化｜课程项目入口

《计算机组成与体系结构》题目（一）第4项。核心代码为 llama.cpp [b13361](https://github.com/ggml-org/llama.cpp/releases/tag/b13361) 的课程扩展。请在 [course 分支](https://github.com/huangpaJames/llama.cpp/tree/course) 阅读，master 保留上游代码。三人分支已于 2026-12-22 合入 course（基线 96ffc6887，整合提交 b68307447）；原贡献历史完整保留。

## 一分钟验收

- [资料总入口](https://github.com/huangpaJames/qwen3-course-data/tree/main)、[贡献记录](https://github.com/huangpaJames/qwen3-course-data/blob/main/contributions.md)、[来源](https://github.com/huangpaJames/qwen3-course-data/blob/main/sources.md)。
- [A 自动配置工具使用说明](scripts/COURSE.md)、[B 模型量化](README-B.md)、[C CPU 线程和预测](README-C.md)。
- 三组主要优化证据：A 同机 Q4 CPU 9179.38 ms → 全GPU 779.70 ms；B 同机 Q4 对 F16 解码吞吐约 2.71 倍、显存增量减少 59.5%；C 默认 8 → 4 线程连续 PG 耗时减少约 12.2%。这些是不同设备/基线的独立对照，不能串乘。
- 质量约束下 A 的 Q8 相对默认 Q4 更慢 44.96%；优化器在 Q8 的同精度新试验中未发现达到 1% 门槛的稳定收益，正确保留默认。不要将后端迁移、压缩或微小差异宣称为自动选参加速。
- A 方的单一《民法典》补测已于 2026-12-22 获组内认可为正式课程质量样本（[认可记录](https://github.com/huangpaJames/qwen3-course-data/blob/main/docs/质量评测验收.md)），保留原证据与门槛。没有验证所有模型、后端或新机器的质量/性能；历史证据仍保留当时“待认可”的表述。

## 快速复现：不下载模型

需要 Git、Python 3.11+、numpy；CPU 新实测另需 psutil，GPU 新实测另需合适的 b13361 CUDA 运行库。资料库须有读取权限；如老师未获权限，需在交卷前解决，不能以匿名访问已通过来描述。

在新的空目录执行（PowerShell）：

~~~powershell
git clone --branch course https://github.com/huangpaJames/llama.cpp.git llama.cpp
git clone --branch main https://github.com/huangpaJames/qwen3-course-data.git qwen3-course-data
git -C llama.cpp switch --detach b68307447c20010ac9287bbc9415e4e173274f06
git -C qwen3-course-data switch --detach 6c6d93cada19247fce351ceac081c615e62f5c42
$env:PYTHONPATH = "$(Resolve-Path llama.cpp);$(Resolve-Path llama.cpp/scripts);$(Resolve-Path llama.cpp/gguf-py)"
python -B -m unittest discover -s llama.cpp/scripts -p "test_*.py"
python -B -m unittest test_b test_c
python -B qwen3-course-data/delivery/A01-023/recompute.py
Push-Location qwen3-course-data/delivery/A01-033
python -B verify.py
Pop-Location
~~~

预期 A 59 项、B 8 项、C 3 项共 70 项单元测试通过；五轮交替复算与同精度 30 样本审计通过。这里为结果复算，并不重复实机测速。

### 无模型回放

统一 CLI 对来源字节做严格哈希核验。以下脚本从 Git 对象提取固定版本原始字节，避免 Windows 换行处理改变数据。请在上面两仓的公共父目录、新建目录名尚未占用时执行，先确认 B 的资料分支已获取：

~~~powershell
git -C qwen3-course-data cat-file -t c819694ab577084dbc91deef6d8edb8838e9a057
~~~

若缺该对象，先运行 `git -C qwen3-course-data fetch origin data/b` 再确认。把以下内容保存为 `prepare_inputs.py`（放公共父目录，非仓库文件）：

~~~python
from pathlib import Path
from subprocess import check_output
root = Path("local-inputs")
root.mkdir()
def export(repo, ref, name, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(check_output(["git", "-C", repo, "show", ref + ":" + name]))
for name in ("scripts/runner.py", "scripts/select_config.py", "sweep_batch.py",
             "sweep_cpu.py", "predict.py"):
    export("llama.cpp", "b68307447", name, root / "code" / name)
repo = "qwen3-course-data"
export(repo, "c819694ab", "delivery/B01-20261220-A006/performance/results/B/models.csv", root / "models.csv")
paths = check_output(["git", "-C", repo, "ls-tree", "-r", "--name-only",
                      "bcc5feb77", "--", "delivery/A01-014", "delivery/A01-033"]).decode().splitlines()
for name in paths:
    export(repo, "bcc5feb77", name, root / "data" / name)
~~~

随后：

~~~powershell
python -B prepare_inputs.py
$p = 'llama.cpp/scripts/course.py'
$opts = @('--work','.','--code','local-inputs/code','--data','local-inputs/data','--manifest','local-inputs/models.csv')
python -B $p probe --work .
python -B $p replay @opts --device A01
python -B $p replay @opts --device A01 --prompt 2048 --gen 128
~~~

回放应得到两种负载均保留默认；历史 M4 四组预测 MAPE 约 3.28%。回放不是新设备实测。新机按 [CLI 说明](scripts/COURSE.md) 准备可信二进制及匹配权重，使用同一 `$p`、`$opts`（按需添加设备、模型及二进制路径），依次 plan、calibrate、verify。Windows CPU-only 轻量负载与单 NVIDIA GPU 已分别实测；未验证其他机器及系统。实测入选需另取五对交替复测；现有两次统一 CLI 校准均未触发实机配对验证。

## 旧文件与提交

按组长决定保留所有 B 旧模型清单、旧实验 ZIP 和 pilot 文件；它们不是最终质量评测，也不能与 A006 正式统一权重数据混用。正式 B 性能请使用资料仓 [B01-20261220-A006](https://github.com/huangpaJames/qwen3-course-data/tree/data/b/delivery/B01-20261220-A006)。私有目录中可能含历史设备标识/路径，未重写历史。上游 PR 是否合并需单独查看，组内 #1、#2 不是上游 PR。
