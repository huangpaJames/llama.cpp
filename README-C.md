# C 组脚本说明（feat/cpu）

本目录新增的 5 个文件是 C（设备 C01）的线程扫描、耗时预测、汇总与自测脚本，依据《C-Qwen3 线程优化与耗时预测操作手册》附录实现。

## 文件

| 文件 | 作用 |
|---|---|
| `predict.py` | `predict_time(input_len, output_len, pp_tps, tg_tps)` → 秒；数据无效返回 `None` |
| `sweep_cpu.py` | 依次跑 C1（线程分段扫描 + 最短耗时线程验证）与 C2（默认/推荐配置 PG 连续实测） |
| `summarize.py` | 汇总 `../course-data/results/<A|B|C>/performance.csv` → `results/C/summary.csv` |
| `test_c.py` | 单元测试（`python -m unittest -v test_c`，3 个用例） |
| `README-C.md` | 本说明 |

## 依赖与构建（本机 C01）

- Windows 11、Python 3.12（仅标准库）、Git、CMake 4.5.1、Ninja、GCC 15.2（MSYS2 UCRT64；本机 VS2022 未装 C++ 工作负载，未用 MSVC）
- 代码基线：`b13361`（`96ffc6887`），与团队 `course` 一致
- 构建命令（llama.cpp 根目录）：

```powershell
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DGGML_CUDA=OFF -DGGML_NATIVE=ON `
  -DCMAKE_C_FLAGS="-D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00" `
  -DCMAKE_CXX_FLAGS="-D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00"
cmake --build build-cpu --config Release --target llama-bench --parallel 4
```

- `sweep_cpu.py` 从 `build-cpu/bin/Release/llama-bench.exe` 调用工具；Ninja 默认输出在 `build-cpu/bin/`，需把 `llama-bench.exe` 与 4 个运行时 DLL（`libgcc_s_seh-1.dll`、`libstdc++-6.dll`、`libgomp-1.dll`、`libwinpthread-1.dll`）复制到 `build-cpu/bin/Release/`。当前目录已按此放置。

## 目录约定

`llama.cpp`（本仓库）、`course-data`（资料仓库）、`weights`（本机模型，不入库）三者并排。本机位于 `D:\llama.cpp`、`D:\course-data`、`D:\weights`。

## 运行方式（均在 llama.cpp 根目录执行）

```powershell
# 1. 自测（无需模型）
python -m unittest -v test_c
python -c "from predict import predict_time; print(predict_time(512,128,512,32)); print(predict_time(512,128,0,32))"
# 期望：OK / 5.0 / None

# 2. 拿到 B 的 Q4 与 models.csv 后（models.csv 放 ..\course-data\results\B\，q4.gguf 放 ..\weights\）
python .\sweep_cpu.py <物理核数> <逻辑线程数>        # 例：8 16
python .\sweep_cpu.py 8 16 2048                       # 可选：长输入 2048

# 3. 汇总（先只读自己的表，A/B 表到位后再跑 A B C）
python .\summarize.py C
python .\summarize.py A B C
```

- 预测公式：`T秒 = prompt_tokens / pp_tps + gen_tokens / tg_tps`；与 `pg_ms` 比较时乘 1000。
- 固定参数：`-ngl 0 -b 512 -ub 512 -r 5`，初始深度 0；默认组不传 `-t`，线程档位 `1/2/4/物理核/逻辑线程` 去重。
- 脚本要求 `../course-data/results/B/models.csv` 中存在唯一一行 `quant == Q4_K_M` 且 `../weights/<filename>` 的 SHA256 与清单一致，否则拒绝开工。
- 测试前：接通电源、固定性能模式、关闭高负载程序，每次只跑一个实验。

## 输出位置

| 产物 | 路径 |
|---|---|
| 每组原始命令/JSON/stderr/退出码 | `../course-data/raw/<run_id>/`（`command.txt`、`bench.json`、`stderr.log`、`meta.json`） |
| 统一性能表 | `../course-data/results/C/performance.csv` |
| C2 预测-实测配对表 | `../course-data/results/C/validation-<默认C1编号>.csv` |
| 三人汇总 | `../course-data/results/C/summary.csv` |

## 排错

| 现象 | 处理 |
|---|---|
| `找不到 llama-bench` 或 `FileNotFoundError` | 确认在 llama.cpp 根目录执行，且 `build-cpu/bin/Release/llama-bench.exe` 与 DLL 存在 |
| `表头不一致` | 不要用表格软件重存 `performance.csv`，保持模板 24 列顺序；UTF-8、英文逗号 |
| `模型清单缺项或重复` / `哈希不符` | 找 B 核对 `models.csv` 与 `q4.gguf`，不要手改清单；`models.csv` 先临时放到 `results/B/` 时可暂用 B 的原始 CSV |
| `找不到唯一的 PP、TG 或 PG 记录` | `llama-bench` 输出不符合预期；查看该 `run_id` 目录下的 `bench.json`、`stderr.log` |
| 状态为 `oom` / `error` | 保留该目录日志，不参与排名；解决后另起一轮（新 run_id），不要覆盖旧记录 |
| `请检查默认组` / `有失败项` | 按脚本打印的编号查 `raw/<run_id>/error.txt`，修复后重跑整轮 |
| 推送/克隆慢或中断 | 使用 `git -c http.version=HTTP/1.1 ...` 重试 |

## 交接

- 给 A：`predict.py`（`predict_time` 返回秒，`None` 表示跳过）。算例 `predict_time(512,128,512,32)` 应得 `5.0`。
- 资料仓库：`results/C/`、`raw/C01-*`、`figures/C/`、`report/C.md`、`slides/C/`、`contributions.md`、`sources.md`（按手册第 7 节）。
