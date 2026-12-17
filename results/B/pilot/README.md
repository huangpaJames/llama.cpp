# B01 困惑度预实验

**仅用于验证评测流程。请勿将本目录的 quality.csv 纳入 M4 正式质量约束或配置推荐。**

[quality.csv](quality.csv) 记录了在 B01 上用同一份文本实测的三档 PPL。按 model_sha256 与 [模型清单](../models.csv) 关联。PPL 相对变化按 (当前值 / F16 值 − 1) × 100 计算。

[B01-pilot.zip](B01-pilot.zip) 内含 inputs/pilot.txt、分词与分块记录，以及 raw/运行编号 下的命令、退出码、标准输出和错误日志。命令中的本机权重路径已改为相对路径。

语料由 Codex 为本次课程预实验生成，包含 30 组虚构的中文观察笔记，句式有重复。Qwen3 分词器计数为 4503 token，实际处理 8 个完整的 512 token 块。文本 SHA256 为 a6e5bd05c1209dd229161a6aa805942f6a3dca0fc83d5be731e8e869d10c4ce3。使用 b13361、CUDA、4 线程，批和微批均为 512。

复现时将压缩包解压到 course-data，按仓库 README-B.md 准备模型与工具，在仓库根目录运行 python eval_quality.py CUDA --pilot。正式评测仍需团队授权的原创中文文本和独立的运行记录。
