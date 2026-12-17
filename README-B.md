# B 组实验复现指南

在团队 llama.cpp 仓库根目录使用 PowerShell。基线为 b13361（96ffc6887ffc1661383339799b5ec9133230cc09）。Python 3.11/3.12、Git、VS 2022 C++ 工作负载和 CMake 用于本地构建。GPU 构建需 CUDA Toolkit。也可将 [同版本 Windows 发布包](https://github.com/ggml-org/llama.cpp/releases/tag/b13361) 的 EXE 与 DLL 解压到对应 Release 目录，CUDA 工具与 cudart 须匹配，记录包名与校验值。

## 准备

~~~powershell
python -m venv ../venv-b
$py = "../venv-b/Scripts/python.exe"
& $py -m pip install -r requirements/requirements-convert_hf_to_gguf.txt tokenizers huggingface_hub
& $py -m pip check
& $py -m unittest -v test_b
cmake -S . -B build-cpu -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=OFF
cmake --build build-cpu --config Release --target llama-quantize llama-bench llama-perplexity --parallel 4
cmake -S . -B build-gpu -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON
cmake --build build-gpu --config Release --target llama-bench llama-perplexity --parallel 4
./build-gpu/bin/Release/llama-bench.exe --list-devices
~~~

## 模型交接

[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) 使用 Apache-2.0。默认目录 ../weights，可在每次启动时设置 $env:B_WEIGHTS 指向同一个专用目录。请使用空目录，已有完整且核验过该版本的 hf 子目录时可加 -Offline。转换前确认没有混入其他权重。保留转换和量化日志。

~~~powershell
New-Item -ItemType Directory -Force ../course-data/raw,../course-data/inputs
Start-Transcript -Path ("../course-data/raw/B01-build-" + (Get-Date -Format yyyyMMdd-HHmmss) + ".log")
try {
    ./prepare_model.ps1
    if (!$?) { throw "检查 Q4 日志" }
    Import-Csv ../course-data/results/B/models.csv
    ./prepare_model.ps1 -Finish
} finally { Stop-Transcript }
~~~

先分享 Q4 的获取方式与清单，A、C 用 Get-FileHash 对照 model_sha256。第二步核对原 F16 和 Q4，生成 Q8。模型、日志和环境均留在代码仓库外。若中断，先检查目录中是否有未完成文件，另用干净目录重试。

## 实验顺序

记录电源模式、版本和设备，插电并关闭其他负载。DEV 默认 B01，换设备须改编号。显存取 NVIDIA 0 号卡每 200 ms 整卡采样的峰值与前 5 秒均值之差，可能受桌面应用影响。逐次检查 raw 下的 stderr.log 是否实际卸载到目标卡，99 是请求层数。

~~~powershell
& $py sweep_batch.py B1 CUDA
& $py eval_quality.py CUDA --pilot
& $py sweep_batch.py B2
Import-Csv ../course-data/results/B/performance.csv | Format-Table experiment,phase,role,ubatch,pp_tps,vram_delta_mib,status
~~~

B1 固定 4 线程、批和微批 512、PP512 和 TG128 各五次。F16 放不下时整组改用 CPU，质量测试同步切换。B2 只用 CUDA，Q4、批 2048、PP2048，默认省略 -ub，再测 128/256/512/1024。按本轮成功行的 PP 选择最快档，运行例如 `& $py sweep_batch.py verify 256`，将 256 替换为实际选中值。若默认最快则保留默认。独立复测的选中档 PP 除以复测默认 PP 才是复测加速比。重复的默认档按同一微批解释。

预实验使用 ../course-data/inputs/pilot.txt，结果隔离到 results/B/pilot。正式测试需将团队授权的原创 UTF-8 中文文本放在 inputs/eval.txt，记录作者、许可后去掉 --pilot。两者均需至少 4096 token 和 8 个完整上下文块。以 F16 为基准计算 PPL 相对变化，仅说明本材料上的预测差异。

性能表追加保存到 ../course-data/results/B，质量表仅在全组成功后更新。按 run_id 检查 ../course-data/raw 中的命令、退出码、日志、原始样本和 GPU 采样。失败保留记录，缺测留空，排除失败行与预实验数据。无有效采样时检查 nvidia-smi 的卡号、时间格式和进程退出码。

代码从小组 B 操作手册附录改编，使用 Codex 辅助实现和测试。
