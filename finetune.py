"""
autofinetune 微调脚本 — 由 Agent 修改此文件
=============================================
此文件是 agent 唯一可修改的文件。
prepare.py 提供固定的数据、tokenizer、评估函数，不可修改。

用法：uv run finetune.py
"""

import os
import gc
import time
import math
from itertools import cycle

import torch
import torch.nn as nn
from peft import get_peft_model, LoraConfig, TaskType

from prepare import (
    MODEL_NAME, TIME_BUDGET, MAX_SEQ_LEN, CACHE_DIR,
    load_tokenizer, make_dataloader, evaluate_loss,
)

# ===========================================================================
# Agent 可修改区域 ↓
# ===========================================================================

# ── LoRA 配置 ───────────────────────────────────────────────────────────────
LORA_R          = 16            # LoRA rank（常用：8 / 16 / 32 / 64）
LORA_ALPHA      = 32            # 缩放系数（通常为 2×LORA_R）
LORA_DROPOUT    = 0.05          # Dropout
TARGET_MODULES  = ["q_proj", "v_proj"]   # 应用 LoRA 的模块
                                # 可选扩展：+ "k_proj","o_proj","gate_proj","up_proj","down_proj"

# ── 训练超参 ────────────────────────────────────────────────────────────────
LEARNING_RATE   = 2e-4          # 峰值学习率
BATCH_SIZE      = 2             # 每步 batch size
GRAD_ACCUM      = 8             # 梯度累积步数（等效 batch = BATCH_SIZE × GRAD_ACCUM）
WARMUP_RATIO    = 0.03          # 线性 warmup 占总步数的比例
WEIGHT_DECAY    = 0.01          # AdamW weight decay
LR_SCHEDULER    = "cosine"      # "cosine" | "linear" | "constant"
GRAD_CLIP       = 1.0           # 梯度裁剪范数（0 = 禁用）

# ── 内存 / 精度 ─────────────────────────────────────────────────────────────
TORCH_DTYPE          = "bfloat16"  # 基础模型加载精度："bfloat16" | "float16" | "float32"
USE_GRAD_CKPT        = True        # gradient checkpointing（显著省显存，略慢）
LOAD_IN_4BIT         = False       # QLoRA 4-bit 量化（需要 bitsandbytes；省显存）
LOAD_IN_8BIT         = False       # 8-bit 量化（与 4-bit 互斥）

# ── 序列长度（不得超过 prepare.MAX_SEQ_LEN）─────────────────────────────────
SEQ_LEN         = 512

# ===========================================================================
# Agent 可修改区域 ↑（以下为固定训练流程，不建议修改）
# ===========================================================================


def _resolve_dtype(name: str):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def _make_scheduler(optimizer, scheduler_type, warmup_steps, total_steps):
    from torch.optim.lr_scheduler import LambdaLR

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        if scheduler_type == "constant":
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        if scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        # cosine
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def main():
    t_wall_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = _resolve_dtype(TORCH_DTYPE)

    assert SEQ_LEN <= MAX_SEQ_LEN, (
        f"SEQ_LEN={SEQ_LEN} 超过 prepare.MAX_SEQ_LEN={MAX_SEQ_LEN}"
    )
    assert not (LOAD_IN_4BIT and LOAD_IN_8BIT), "4-bit 与 8-bit 量化不能同时启用"

    # ── 1. Tokenizer ─────────────────────────────────────────────────────────
    print(f"[1/5] 加载 tokenizer: {MODEL_NAME}")
    tokenizer = load_tokenizer()

    # ── 2. 基础模型 ───────────────────────────────────────────────────────────
    print(f"[2/5] 加载基础模型 ({TORCH_DTYPE}) ...")
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant_cfg = None
    if LOAD_IN_4BIT:
        try:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            print("  4-bit QLoRA 已启用")
        except Exception as e:
            print(f"  [警告] bitsandbytes 4-bit 初始化失败: {e}，回退到全精度")
            quant_cfg = None
    elif LOAD_IN_8BIT:
        try:
            quant_cfg = BitsAndBytesConfig(load_in_8bit=True)
            print("  8-bit 量化已启用")
        except Exception as e:
            print(f"  [警告] bitsandbytes 8-bit 初始化失败: {e}，回退到全精度")
            quant_cfg = None

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch_dtype if quant_cfg is None else None,
        quantization_config=quant_cfg,
        device_map="auto" if quant_cfg is not None else None,
        trust_remote_code=True,
    )

    if quant_cfg is None:
        model = model.to(device)

    base_params_M = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  基础模型参数: {base_params_M:.1f}M")

    if USE_GRAD_CKPT:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    # ── 3. LoRA ───────────────────────────────────────────────────────────────
    print(f"[3/5] 应用 LoRA  rank={LORA_R}  alpha={LORA_ALPHA}  modules={TARGET_MODULES}")
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    lora_params_M = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"  可训练参数: {lora_params_M:.2f}M  ({lora_params_M/base_params_M*100:.2f}%)")

    # ── 4. DataLoader ─────────────────────────────────────────────────────────
    print("[4/5] 准备数据 ...")
    train_loader = make_dataloader("train", tokenizer, BATCH_SIZE, SEQ_LEN)
    print(f"  train batches: {len(train_loader)}  (BATCH_SIZE={BATCH_SIZE}  GRAD_ACCUM={GRAD_ACCUM})")

    # 估算总 update 步数（基于 TIME_BUDGET，用于 scheduler）
    estimated_steps_per_sec = 0.5   # 保守估计，scheduler 端点不影响早停
    max_update_steps = int(TIME_BUDGET * estimated_steps_per_sec)
    warmup_steps = max(1, int(max_update_steps * WARMUP_RATIO))

    # ── 5. Optimizer + Scheduler ──────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = _make_scheduler(optimizer, LR_SCHEDULER, warmup_steps, max_update_steps)

    # autocast 配置（bfloat16/float16 使用混合精度）
    use_autocast = TORCH_DTYPE in ("bfloat16", "float16") and quant_cfg is None
    use_scaler   = TORCH_DTYPE == "float16" and quant_cfg is None
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch_dtype)
        if use_autocast else
        torch.no_grad.__class__()  # dummy context (never actually used this way)
    )

    # ── 6. 训练循环（固定 TIME_BUDGET 壁钟时间）────────────────────────────────
    print(f"[5/5] 开始训练（时间预算 {TIME_BUDGET}s）...")
    model.train()
    peak_vram_mb = 0.0
    step = 0          # update 步数
    total_micro = 0   # micro-batch 次数

    train_iter = cycle(train_loader)
    t_train_start = time.time()

    while True:
        elapsed = time.time() - t_train_start
        if elapsed >= TIME_BUDGET:
            break

        optimizer.zero_grad()
        accum_loss = 0.0

        for micro in range(GRAD_ACCUM):
            batch = next(train_iter)
            batch = {k: v.to(device) for k, v in batch.items()}

            if use_autocast:
                with torch.amp.autocast(device_type="cuda", dtype=torch_dtype):
                    outputs = model(**batch)
                    loss = outputs.loss / GRAD_ACCUM
            else:
                outputs = model(**batch)
                loss = outputs.loss / GRAD_ACCUM

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_loss += loss.item()
            total_micro += 1

        if use_scaler:
            if GRAD_CLIP > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], GRAD_CLIP
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            if GRAD_CLIP > 0:
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], GRAD_CLIP
                )
            optimizer.step()

        scheduler.step()
        step += 1

        if torch.cuda.is_available():
            vram = torch.cuda.max_memory_allocated() / 1024 ** 2
            if vram > peak_vram_mb:
                peak_vram_mb = vram

        if step % 20 == 0:
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"  step {step:5d}  loss {accum_loss*GRAD_ACCUM:.4f}"
                f"  lr {lr_now:.2e}  elapsed {time.time()-t_train_start:.0f}s"
            )

    training_seconds = time.time() - t_train_start
    total_seconds    = time.time() - t_wall_start

    # ── 7. 评估 ───────────────────────────────────────────────────────────────
    print("评估验证集 ...")
    val_loss = evaluate_loss(model, tokenizer, device, SEQ_LEN)

    # ── 8. 输出摘要（固定格式，供 grep 和 results.tsv 使用）──────────────────
    print("---")
    print(f"val_loss:         {val_loss:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"lora_params_M:    {lora_params_M:.2f}")
    print(f"base_params_M:    {base_params_M:.1f}")
    print(f"lora_rank:        {LORA_R}")
    print(f"num_steps:        {step}")


if __name__ == "__main__":
    main()
