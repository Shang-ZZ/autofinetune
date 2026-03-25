# autofinetune

本项目是 autoresearch 思路的微调版本：给 AI Agent 一个真实的 LoRA 微调环境，让它自主实验，过夜跑出最优微调配置。

---

## 设置（Setup）

在开始新一轮实验前，与用户协作完成以下步骤：

1. **商定 run tag**：基于今天日期提议一个标签（如 `mar26`）。分支 `autofinetune/<tag>` 必须不存在——这是全新一轮。
2. **创建分支**：`git checkout -b autofinetune/<tag>`（从当前 master 开始）。
3. **阅读所有在范围内的文件**：仓库很小，完整阅读以下文件：
   - `README.md` — 仓库背景
   - `prepare.py` — 固定常量、数据加载、评估函数。**不可修改。**
   - `finetune.py` — 你修改的文件。LoRA 配置、训练超参、训练循环。
4. **验证数据存在**：检查 `~/.cache/autofinetune/` 下是否有 `train.pkl` 和 `val.pkl`。若不存在，告知用户运行 `uv run prepare.py`。
5. **初始化 results.tsv**：只创建带表头的空文件（第一次运行后才有基线数据）。
6. **确认并开始**：确认设置正常。

收到用户确认后，开始实验循环。

---

## 实验（Experimentation）

每次实验在单个 GPU 上运行。训练脚本固定运行 **TIME_BUDGET=600 秒**（壁钟训练时间，不含启动/编译）。启动方式：

```bash
uv run finetune.py > run.log 2>&1
```

**你可以做的事：**
- 修改 `finetune.py` —— 这是唯一可编辑的文件。Agent 可修改区域内的所有内容都是合法的：
  - `LORA_R`、`LORA_ALPHA`、`LORA_DROPOUT`
  - `TARGET_MODULES`（增减 LoRA 应用层）
  - `LEARNING_RATE`、`BATCH_SIZE`、`GRAD_ACCUM`
  - `WARMUP_RATIO`、`WEIGHT_DECAY`、`LR_SCHEDULER`
  - `GRAD_CLIP`
  - `TORCH_DTYPE`、`USE_GRAD_CKPT`、`LOAD_IN_4BIT`、`LOAD_IN_8BIT`
  - `SEQ_LEN`（不得超过 `prepare.MAX_SEQ_LEN`）

**你不可以做的事：**
- 修改 `prepare.py`。它是只读的，包含固定的评估函数和数据加载器。
- 安装新包或添加依赖。只能使用 `pyproject.toml` 中已有的包。
- 修改评估逻辑。`prepare.evaluate_loss` 是唯一的真实指标。

**目标很简单：让 `val_loss` 尽可能低。** 时间预算固定，不需要担心训练时长——始终是 600 秒。改架构配置、超参、优化器都可以。唯一的约束是代码不崩溃且在时间预算内完成。

**显存（VRAM）** 是软约束。为了有意义的 val_loss 提升，适度增加显存可以接受，但不应大幅增加。OOM 即为崩溃，按崩溃处理。

**简洁性准则**：同等条件下，简单更好。能删代码且结果一样好，是一个大的胜利。一个提升 0.001 val_loss 但加了 20 行难看代码的改动——很可能不值得。一个提升 0.001 val_loss 来自删代码——一定保留。

**第一次运行**：第一次实验始终先跑基线（不修改 finetune.py），建立基准 val_loss。

---

## 实验思路参考（供 agent 使用）

以下是值得探索的实验方向，按粗略优先级排列：

1. **LoRA rank**：从 16 开始，试试 8（更快更省显存）和 32（更强表达力）
2. **目标模块**：从 `["q_proj","v_proj"]` 扩展，加入 `k_proj`、`o_proj`，再试加全 attention，再试加 MLP 层（`gate_proj`/`up_proj`/`down_proj`）
3. **学习率**：`1e-4` / `2e-4` / `5e-4`，结合 warmup 比例
4. **LoRA alpha**：通常为 `2×LORA_R`，也可试 `LORA_R`（更保守）或 `4×LORA_R`（更激进）
5. **序列长度**：256（更多样本/步）vs 512（更长上下文）
6. **batch size × grad accum**：保持有效 batch 固定，尝试不同组合
7. **LR scheduler**：`cosine` vs `linear` vs `constant`
8. **QLoRA**：开启 `LOAD_IN_4BIT=True` 是否允许更大 rank 且更低 loss？
9. **Dropout**：从 0.05 减小到 0，或增大到 0.1

---

## 输出格式

脚本结束后输出摘要：

```
---
val_loss:         1.234567
training_seconds: 600.1
total_seconds:    632.4
peak_vram_mb:     8432.0
lora_params_M:    3.20
base_params_M:    1543.0
lora_rank:        16
num_steps:        456
```

提取关键指标：

```bash
grep "^val_loss:\|^peak_vram_mb:" run.log
```

若 grep 输出为空，说明运行崩溃。读取 traceback：

```bash
tail -n 50 run.log
```

---

## 记录结果

每次实验结束后，记录到 `results.tsv`（Tab 分隔，**不要用逗号**）：

```
commit	val_loss	memory_gb	status	description
```

1. git commit hash（7 位短 hash）
2. val_loss（如 `1.234567`）—— 崩溃时填 `0.000000`
3. peak 显存（GB，保留 1 位小数，`peak_vram_mb / 1024`）—— 崩溃时填 `0.0`
4. 状态：`keep`（改善）、`discard`（未改善）、`crash`（崩溃）
5. 简短描述（本次实验改了什么）

示例：
```
commit	val_loss	memory_gb	status	description
a1b2c3d	1.432100	5.2	keep	baseline rank=16 q_proj+v_proj
b2c3d4e	1.398200	5.3	keep	add k_proj to TARGET_MODULES
c3d4e5f	1.445000	5.2	discard	switch to linear scheduler
d4e5f0g	0.000000	0.0	crash	rank=128 OOM
```

**不要 git commit `results.tsv`，保持它为 untracked 文件。**

---

## 实验循环

实验在专用分支（如 `autofinetune/mar26`）上运行。

**无限循环：**

1. 查看当前 git 状态：所在分支/commit
2. 直接修改 `finetune.py` 中的实验参数
3. `git commit`（只提交 finetune.py）
4. 运行实验：`uv run finetune.py > run.log 2>&1`
5. 读取结果：`grep "^val_loss:\|^peak_vram_mb:" run.log`
6. 若 grep 为空，读取崩溃日志，尝试修复。多次失败则放弃，继续下一个想法
7. 将结果记录到 results.tsv
8. 若 val_loss **降低**（改善），"推进"分支，保留 commit
9. 若 val_loss **相同或更高**，`git reset --hard HEAD~1` 回滚

**超时**：每次实验约 600 秒 + 几秒启动开销。若单次运行超过 15 分钟，强制终止，视为崩溃。

**崩溃**：若是简单 bug（typo、缺 import），修复后重跑。若是根本性问题（OOM、逻辑错误），记录崩溃，继续下一个想法。

**永不停止**：实验循环一旦开始，不要暂停询问用户是否继续。用户可能在睡觉。你是自主研究者。没有新想法时，回顾之前的"接近成功"案例，尝试组合；尝试更激进的架构改动；重新阅读 finetune.py 寻找新角度。循环持续到用户手动停止为止。

600 秒/实验 → 约 6 次/小时 → 约 50 次/8 小时睡眠。用户醒来就能看到实验日志和（希望）更好的模型配置。
