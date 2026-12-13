#!/usr/bin/env python3
"""Prompt-masked LoRA SFT trainer using MLX, with automatic HuggingFace PEFT export."""

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
import yaml
from mlx_lm import load
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_peft import convert_mlx_to_peft


class PromptMaskedDataset:
    """Pre-tokenized (prompt, completion) dataset masking all prompt tokens from loss."""

    def __init__(self, jsonl_path: Path, tokenizer, max_seq_length: int = 2048):
        self.items: list[tuple[list[int], int]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                p_ids = tokenizer.encode(row["prompt"])
                c_ids = tokenizer.encode(row["completion"], add_special_tokens=False)
                tokens = p_ids + c_ids
                if len(tokens) <= max_seq_length and len(c_ids) >= 2:
                    self.items.append((tokens, len(p_ids)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


class MetricsLogger(TrainingCallback):
    def __init__(self):
        self.train_history = []
        self.val_history = []

    def on_train_loss_report(self, info: dict):
        self.train_history.append({k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in info.items()})

    def on_val_loss_report(self, info: dict):
        self.val_history.append({k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in info.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML config file")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))

    seed = int(cfg.get("seed", 42))
    mx.random.seed(seed)
    np.random.seed(seed)

    model_path = str(root / cfg["model"])
    data_dir = root / cfg["data"]
    adapter_dir = root / cfg["adapter_path"]
    adapter_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Training LoRA SFT: {cfg['name']} ===")
    print(f"Model: {model_path} | Data: {data_dir} | Out: {adapter_dir}")
    t0 = time.time()
    model, tokenizer = load(model_path)

    # Freeze base model & inject LoRA layers
    model.freeze()
    lora_cfg = cfg["lora_parameters"]
    num_layers = int(cfg.get("num_layers", -1))
    if num_layers == -1:
        num_layers = len(model.layers)
    linear_to_lora_layers(model, num_layers, lora_cfg)

    n_trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"Trainable LoRA parameters: {n_trainable / 1e6:.2f}M across {num_layers} layers")

    max_seq = int(cfg.get("max_seq_length", 2048))
    train_ds = PromptMaskedDataset(data_dir / "train.jsonl", tokenizer, max_seq)
    val_ds = PromptMaskedDataset(data_dir / "valid.jsonl", tokenizer, max_seq)
    print(f"Loaded datasets: train={len(train_ds)}, valid={len(val_ds)}")

    iters = int(cfg["iters"])
    grad_accum = int(cfg.get("grad_accumulation_steps", 4))
    opt_steps = max(1, iters // grad_accum)
    lr = float(cfg.get("learning_rate", 8e-5))
    min_lr = float(cfg.get("min_learning_rate", 1e-5))
    warmup_steps = int(cfg.get("warmup_steps", 20))

    warmup = optim.linear_schedule(1e-6, lr, warmup_steps)
    cosine = optim.cosine_decay(lr, max(1, opt_steps - warmup_steps), end=min_lr)
    lr_schedule = optim.join_schedules([warmup, cosine], [warmup_steps])
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=float(cfg.get("weight_decay", 0.01)))

    adapter_file = adapter_dir / "adapters.safetensors"
    # Save MLX-compatible adapter_config.json upfront (matches mlx_lm load() expectations)
    mlx_adapter_cfg = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": lora_cfg,
        "model": cfg["model"],
        "seed": seed,
    }
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(mlx_adapter_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    train_args = TrainingArgs(
        batch_size=int(cfg.get("batch_size", 2)),
        iters=iters,
        val_batches=int(cfg.get("val_batches", 25)),
        steps_per_report=int(cfg.get("steps_per_report", 40)),
        steps_per_eval=int(cfg.get("steps_per_eval", 200)),
        steps_per_save=int(cfg.get("steps_per_save", iters)),
        max_seq_length=max_seq,
        adapter_file=str(adapter_file),
        grad_checkpoint=bool(cfg.get("grad_checkpoint", True)),
        grad_accumulation_steps=grad_accum,
    )

    logger = MetricsLogger()
    train(
        model=model,
        optimizer=optimizer,
        train_dataset=train_ds,
        val_dataset=val_ds,
        args=train_args,
        training_callback=logger,
    )

    wall_s = round(time.time() - t0, 2)
    log_payload = {
        "name": cfg["name"],
        "config": cfg,
        "trainable_params": n_trainable,
        "train_examples": len(train_ds),
        "valid_examples": len(val_ds),
        "optimizer_steps": opt_steps,
        "wall_time_s": wall_s,
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 3),
        "train_history": logger.train_history,
        "val_history": logger.val_history,
    }
    (adapter_dir / "train_log.json").write_text(
        json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Finished {cfg['name']} in {wall_s/60:.1f} min (peak mem {log_payload['peak_memory_gb']} GB)")

    # Auto-export HuggingFace PEFT adapter for GPU/PyTorch reproducibility
    peft_dir = adapter_dir / "peft"
    convert_mlx_to_peft(adapter_dir, peft_dir, base_model_id="Qwen/Qwen3-1.7B")


if __name__ == "__main__":
    main()
