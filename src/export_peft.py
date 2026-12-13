#!/usr/bin/env python3
"""Convert an MLX LoRA adapter directory into standard HuggingFace PEFT format."""

import argparse
import json
from pathlib import Path

from safetensors.numpy import load_file, save_file


def convert_mlx_to_peft(mlx_adapter_dir: Path, peft_out_dir: Path, base_model_id: str = "Qwen/Qwen3-1.7B"):
    cfg_path = mlx_adapter_dir / "adapter_config.json"
    wt_path = mlx_adapter_dir / "adapters.safetensors"
    if not cfg_path.exists() or not wt_path.exists():
        raise FileNotFoundError(f"Expected adapter_config.json and adapters.safetensors in {mlx_adapter_dir}")

    mlx_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lora_params = mlx_cfg.get("lora_parameters", {})
    rank = int(lora_params.get("rank", 16))
    scale = float(lora_params.get("scale", 2.0))
    dropout = float(lora_params.get("dropout", 0.0))
    # In mlx_lm, output += scale * (x @ lora_a @ lora_b), where PEFT uses (lora_alpha / r)
    lora_alpha = round(scale * rank, 4)
    if float(lora_alpha).is_integer():
        lora_alpha = int(lora_alpha)

    mlx_weights = load_file(str(wt_path))
    peft_weights = {}
    target_modules = set()
    layer_indices = set()

    for k, arr in mlx_weights.items():
        parts = k.split(".")
        if "layers" in parts:
            li = parts.index("layers")
            if li + 1 < len(parts) and parts[li + 1].isdigit():
                layer_indices.add(int(parts[li + 1]))
        if k.endswith(".lora_a"):
            prefix = k[: -len(".lora_a")]
            peft_key = f"base_model.model.{prefix}.lora_A.weight"
            peft_weights[peft_key] = arr.T.copy()
            target_modules.add(prefix.split(".")[-1])
        elif k.endswith(".lora_b"):
            prefix = k[: -len(".lora_b")]
            peft_key = f"base_model.model.{prefix}.lora_B.weight"
            peft_weights[peft_key] = arr.T.copy()
            target_modules.add(prefix.split(".")[-1])
        else:
            raise ValueError(f"Unexpected MLX adapter tensor key: {k}")

    peft_out_dir.mkdir(parents=True, exist_ok=True)
    save_file(peft_weights, str(peft_out_dir / "adapter_model.safetensors"))

    peft_cfg = {
        "auto_mapping": None,
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_to_transform": sorted(layer_indices) if layer_indices else None,
        "lora_alpha": lora_alpha,
        "lora_dropout": dropout,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "revision": None,
        "target_modules": sorted(target_modules),
        "task_type": "CAUSAL_LM",
    }
    (peft_out_dir / "adapter_config.json").write_text(
        json.dumps(peft_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Exported PEFT adapter to {peft_out_dir} "
        f"(r={rank}, alpha={lora_alpha}, tensors={len(peft_weights)}, modules={sorted(target_modules)})"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlx-dir", required=True)
    parser.add_argument("--peft-dir", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    args = parser.parse_args()
    convert_mlx_to_peft(Path(args.mlx_dir), Path(args.peft_dir), args.base_model)


if __name__ == "__main__":
    main()
