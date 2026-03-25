# autofinetune

autoresearch 的微调版本。给 AI Agent 一个真实的 LoRA 微调环境，让它自主过夜实验，早上醒来看结果。

Agent 修改 `finetune.py`（LoRA 配置、超参），跑 10 分钟，看 val_loss 是否下降，保留或回滚，无限循环。

## 与 autoresearch 的对比

| | autoresearch | autofinetune |
|---|---|---|
| 目标 | 从零预训练，优化架构 | 微调已有模型，优化 LoRA 配置 |
| Agent 修改 | `train.py`（模型架构） | `finetune.py`（LoRA 超参） |
| 指标 | val_bpb（越低越好） | val_loss（越低越好） |
| 时间预算 | 5 分钟 | 10 分钟 |
| 模型 | ~50M 随机初始化 | 预训练大模型 + LoRA |

## 快速开始

**要求**：单 NVIDIA GPU，Python 3.10+，[uv](https://docs.astral.sh/uv/)

```bash
# 1. 安装依赖
uv sync

# 2. 下载数据集，验证 tokenizer（一次性，约 1-2 分钟）
uv run prepare.py

# 3. 手动跑一次确认环境正常（约 10 分钟）
uv run finetune.py
```

## 配置模型

在 `prepare.py` 顶部修改 `MODEL_NAME`：

```python
# 默认：小型代码模型，适合快速实验
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# 换成更大的模型（需要更多显存）：
# MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"
# MODEL_NAME = "ByteDance-Seed/OmniCoder-9B"   # 需要 HF 格式权重
```

> 注意：`omnicoder-9b-bf16.gguf` 是 llama.cpp 推理格式，无法直接用于 HuggingFace 微调。
> 需要找到对应的 HuggingFace 权重（safetensors 格式）。

## 启动 Agent

在此目录下启动你的 Claude / Cursor 等 Agent，然后：

```
有空看一下 program.md，启动一次新实验！先做 setup。
```

`program.md` 是给 Agent 的指令文件，人类可以修改它来调整研究方向。

## 文件结构

```
prepare.py      — 常量、数据准备、评估函数（不可修改）
finetune.py     — LoRA 配置、训练循环（agent 修改此文件）
program.md      — agent 指令（人类修改此文件）
pyproject.toml  — 依赖
results.tsv     — 实验日志（git untracked）
run.log         — 最后一次运行输出（git untracked）
```
