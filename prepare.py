"""
autofinetune — 固定工具模块（不可修改）
==========================================
一次性数据集准备 + 运行时工具（tokenizer、dataloader、评估）。
agent 只修改 finetune.py，此文件保持不变。

用法：
    uv run prepare.py        # 一次性：下载数据集，写入 ~/.cache/autofinetune/

运行时由 finetune.py 导入：
    from prepare import (
        MODEL_NAME, TIME_BUDGET, MAX_SEQ_LEN, CACHE_DIR,
        load_tokenizer, make_dataloader, evaluate_loss,
    )
"""

import os
import sys
import time
import pickle
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# 常量（人类在此配置，agent 不可修改）
# ---------------------------------------------------------------------------

MODEL_NAME   = "Qwen/Qwen2.5-Coder-1.5B-Instruct"  # HF Hub 名称或本地路径
DATASET_NAME = "iamtarun/python_code_instructions_18k_alpaca"

CACHE_DIR    = Path.home() / ".cache" / "autofinetune"
TIME_BUDGET  = 600    # 训练壁钟秒数（不含启动/编译，固定不变）
MAX_SEQ_LEN  = 512    # finetune.py 中 MAX_SEQ_LEN 不得超过此值
EVAL_SAMPLES = 300    # 验证集最多使用的样本数（固定，保证可比性）
VAL_RATIO    = 0.05   # 数据集中用于验证的比例

CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 数据格式化（固定模板，不可修改）
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "{input_block}"
    "### Response:\n"
)


def format_prompt(instruction: str, inp: str = "") -> str:
    """将 instruction + optional input 格式化为 prompt（不含 response）。"""
    input_block = f"### Input:\n{inp}\n\n" if inp and inp.strip() else ""
    return PROMPT_TEMPLATE.format(instruction=instruction, input_block=input_block)


# ---------------------------------------------------------------------------
# Tokenizer 加载
# ---------------------------------------------------------------------------

def load_tokenizer():
    """加载预训练 tokenizer（来自 MODEL_NAME）。"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class _InstructionDataset(Dataset):
    """将原始 examples 列表转为 (input_ids, labels, attention_mask) 三元组。

    labels 中 prompt 部分置 -100，loss 仅在 response 部分计算。
    """

    def __init__(self, examples: list, tokenizer, max_len: int):
        self.items = []
        for ex in examples:
            instruction = ex.get("instruction", "")
            inp         = ex.get("input", "")
            output      = ex.get("output", "")
            if not instruction or not output:
                continue

            prompt = format_prompt(instruction, inp)

            # 分别编码 prompt 和 response（response 不加 bos）
            prompt_ids   = tokenizer.encode(prompt, add_special_tokens=True)
            response_ids = tokenizer.encode(
                output + tokenizer.eos_token,
                add_special_tokens=False,
            )

            input_ids = (prompt_ids + response_ids)[:max_len]
            labels    = ([-100] * len(prompt_ids) + response_ids)[:max_len]

            # 跳过 response 全被截断的样本
            if all(l == -100 for l in labels):
                continue

            self.items.append({"input_ids": input_ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def _collate_fn(batch):
    """右填充对齐，attention_mask 覆盖有效位置。"""
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids  = torch.zeros(len(batch), max_len, dtype=torch.long)
    labels     = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attn_mask  = torch.zeros(len(batch), max_len, dtype=torch.long)

    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        input_ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
        labels[i, :n]    = torch.tensor(x["labels"],    dtype=torch.long)
        attn_mask[i, :n] = 1

    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn_mask}


# ---------------------------------------------------------------------------
# DataLoader 工厂
# ---------------------------------------------------------------------------

def make_dataloader(split: str, tokenizer, batch_size: int, max_len: int) -> DataLoader:
    """
    返回指定 split（'train' 或 'val'）的 DataLoader。
    数据需事先由 prepare.py 的 main() 写入 CACHE_DIR。
    max_len 必须 <= MAX_SEQ_LEN。
    """
    assert max_len <= MAX_SEQ_LEN, (
        f"finetune.py 中 MAX_SEQ_LEN={max_len} 超过 prepare.MAX_SEQ_LEN={MAX_SEQ_LEN}"
    )
    data_path = CACHE_DIR / f"{split}.pkl"
    if not data_path.exists():
        sys.exit(f"[错误] 找不到 {data_path}，请先运行 uv run prepare.py")

    with open(data_path, "rb") as f:
        raw = pickle.load(f)

    dataset = _InstructionDataset(raw, tokenizer, max_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        collate_fn=_collate_fn,
        num_workers=0,       # Windows 多进程不稳定，使用主进程
        pin_memory=True,
        drop_last=False,
    )


# ---------------------------------------------------------------------------
# 评估函数（固定，不可修改）
# ---------------------------------------------------------------------------

def evaluate_loss(model, tokenizer, device: str, max_len: int) -> float:
    """
    在验证集上计算 token 加权平均 cross-entropy loss（越低越好）。
    此函数是唯一的真实指标，agent 不可修改。
    """
    model.eval()
    loader = make_dataloader("val", tokenizer, batch_size=4, max_len=max_len)

    total_loss   = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            # outputs.loss 是当前 batch 内非 -100 token 的平均 loss
            n_tokens = (batch["labels"] != -100).sum().item()
            if n_tokens > 0:
                total_loss   += outputs.loss.item() * n_tokens
                total_tokens += n_tokens

    model.train()
    return total_loss / (total_tokens + 1e-9)


# ---------------------------------------------------------------------------
# 一次性数据准备（main）
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("autofinetune — 数据准备")
    print("=" * 60)

    # ── 1. 下载并分割数据集 ───────────────────────────────────────────────
    train_path = CACHE_DIR / "train.pkl"
    val_path   = CACHE_DIR / "val.pkl"

    if train_path.exists() and val_path.exists():
        with open(train_path, "rb") as f:
            train_data = pickle.load(f)
        with open(val_path, "rb") as f:
            val_data = pickle.load(f)
        print(f"数据集: 已存在  train={len(train_data)}  val={len(val_data)}")
    else:
        print(f"数据集: 下载 {DATASET_NAME} ...")
        from datasets import load_dataset
        ds = load_dataset(DATASET_NAME, split="train")

        examples = [
            {
                "instruction": row.get("instruction", ""),
                "input":       row.get("input", ""),
                "output":      row.get("output", ""),
            }
            for row in ds
            if row.get("instruction") and row.get("output")
        ]
        print(f"  原始样本数: {len(examples)}")

        n_val   = min(int(len(examples) * VAL_RATIO), EVAL_SAMPLES)
        n_train = len(examples) - n_val

        # 固定随机种子保证可复现性
        import random
        random.seed(42)
        random.shuffle(examples)

        train_data = examples[:n_train]
        val_data   = examples[n_train: n_train + n_val]

        with open(train_path, "wb") as f:
            pickle.dump(train_data, f)
        with open(val_path, "wb") as f:
            pickle.dump(val_data, f)
        print(f"  保存: train={len(train_data)}  val={len(val_data)}  → {CACHE_DIR}")

    # ── 2. 验证 tokenizer 可加载 ──────────────────────────────────────────
    print(f"\nTokenizer: 验证 {MODEL_NAME} ...")
    t0 = time.time()
    tok = load_tokenizer()
    print(f"  词表大小: {tok.vocab_size}  pad_token: '{tok.pad_token}'  耗时 {time.time()-t0:.1f}s")

    # ── 3. 试跑一条样本 ───────────────────────────────────────────────────
    ex = train_data[0]
    prompt = format_prompt(ex["instruction"], ex.get("input", ""))
    full   = prompt + ex["output"]
    ids    = tok.encode(full)
    print(f"\n样本预览:")
    print(f"  instruction: {ex['instruction'][:60]}...")
    print(f"  token 数: {len(ids)}  (prompt {len(tok.encode(prompt))} + response {len(tok.encode(ex['output']))})")

    print("\n✓ 准备完成，可以运行 finetune.py")
    print(f"  模型  : {MODEL_NAME}")
    print(f"  训练集: {len(train_data)} 条")
    print(f"  验证集: {len(val_data)} 条")
    print(f"  缓存  : {CACHE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
