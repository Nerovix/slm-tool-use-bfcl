# Agent & Teammate Handoff Guide (`slm-tool-use-bfcl`)

This file explains how to use, reproduce, and extend this repository for **Section 3.3 (Deep Exploration)** and **Section 3.4 (Open Discussion)** of the assignment.

---

## 1. Repository Layout

```text
slm-tool-use-bfcl/
├── README.md                         # Concise 3.1 & 3.2 research findings and tables
├── agent.md                          # This guide (setup, scripts, adapters, 3.3/3.4 hooks)
├── pyproject.toml                    # Pinned Python dependencies (Python 3.11)
├── configs/
│   ├── eval_manifest.json            # Deterministic BFCL v4 test IDs (seed=42, main=1886, think_subset=326)
│   ├── sft_generic.yaml              # MLX LoRA config for SFT-Generic (control arm)
│   └── sft_targeted.yaml             # MLX LoRA config for SFT-Targeted (diagnostic-driven arm)
├── src/
│   ├── make_manifest.py              # Regenerates configs/eval_manifest.json deterministically
│   ├── prepare_sft_data.py           # Downloads & builds SFT-Generic / SFT-Targeted with BFCL leakage audit
│   ├── train_lora.py                 # Prompt-masked MLX LoRA SFT + auto HuggingFace PEFT export
│   ├── export_peft.py                # Converts MLX adapters.safetensors -> HF PEFT format
│   ├── eval_bfcl.py                  # Official BFCL v4 inference & scoring runner (batched single-turn + KV-cached multi-turn + auto-resume)
│   └── analyze_errors.py             # Fine-grained diagnostic metrics & cross-run comparison tables
├── adapters/
│   ├── sft_generic/
│   │   ├── adapters.safetensors      # MLX LoRA weights (top-16 layers, r=16, alpha=32)
│   │   ├── adapter_config.json       # MLX adapter config
│   │   ├── train_log.json            # Train/val loss curve, wall time, peak memory
│   │   └── peft/                     # Standard HuggingFace PEFT adapter (NVIDIA GPU / PyTorch / vLLM ready)
│   │       ├── adapter_model.safetensors
│   │       └── adapter_config.json
│   └── sft_targeted/                 # Same structure as sft_generic/
├── data/
│   └── sft_dataset_stats.json        # Dataset composition & BFCL leakage audit stats
└── results/
    ├── baseline_nothink/             # Official BFCL v4 raw/, score/, summary.json, diagnostics.json
    ├── baseline_think/
    ├── sft_generic_nothink/
    ├── sft_targeted_nothink/
    ├── sft_targeted_think/
    └── summary/
        ├── baseline_3_1.{md,json}
        └── full_comparison_3_1_3_2.{md,json}
```

---

## 2. Environment Setup

### A. Apple Silicon (macOS + MLX, exact 3.1/3.2 environment)

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e .
# Note: pyarrow<20 is pinned for compatibility with bfcl-eval's numpy==1.26.4
```

Download `Qwen/Qwen3-1.7B` and convert to local 8-bit MLX (recommended in China: ModelScope is ~40 MB/s):

```bash
python -c "from modelscope.hub.snapshot_download import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', local_dir='models/Qwen3-1.7B-bf16')"
python -m mlx_lm convert --hf-path models/Qwen3-1.7B-bf16 --mlx-path models/Qwen3-1.7B-8bit -q --q-bits 8 --q-group-size 64
```

### B. Linux / NVIDIA GPU (PyTorch + PEFT / vLLM)

Both trained LoRA adapters are already converted to standard **HuggingFace PEFT** format under `adapters/sft_generic/peft/` and `adapters/sft_targeted/peft/` (with `layers_to_transform: [12..27]`, `r=16`, `lora_alpha=32`, targeting `q/k/v/o/gate/up/down_proj`):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_id = "Qwen/Qwen3-1.7B"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, "adapters/sft_targeted/peft")

# Optional: merge & save for vLLM / official `bfcl generate`
merged = model.merge_and_unload()
merged.save_pretrained("models/qwen3-1.7b-sft-targeted-merged")
tokenizer.save_pretrained("models/qwen3-1.7b-sft-targeted-merged")
```

To run the official BFCL CLI on a GPU with vLLM using the exact same sample IDs from `configs/eval_manifest.json`, export `configs/eval_manifest.json` IDs to BFCL's `test_case_ids_to_generate.json` or reuse `src/analyze_errors.py` directly on BFCL's output folder.

---

## 3. Reproducing 3.1 & 3.2 End-to-End

### Step 1: Manifest (already committed in `configs/eval_manifest.json`)
```bash
.venv/bin/python src/make_manifest.py
```

### Step 2: Baseline Evaluation (3.1)
```bash
# Main scope (17 categories, 1,886 samples, non-thinking)
.venv/bin/python src/eval_bfcl.py --run-name baseline_nothink --scope main --batch-size 12

# Matched thinking comparison subset (9 categories, 326 samples)
.venv/bin/python src/eval_bfcl.py --run-name baseline_think --scope think_subset --enable-thinking --batch-size 8 --max-tokens 1536
```

### Step 3: SFT Data Preparation & LoRA Training (3.2)
First download `Salesforce/xlam-function-calling-60k` (e.g., via ModelScope to `data/raw/xlam/xlam_function_calling_60k.json`); `Team-ACE/ToolACE` is pulled automatically via `datasets` (set `HF_ENDPOINT=https://hf-mirror.com` if in China):

```bash
.venv/bin/python -c "from modelscope.hub.file_download import dataset_file_download; dataset_file_download('Salesforce/xlam-function-calling-60k', file_path='xlam_function_calling_60k.json', local_dir='data/raw/xlam')"
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 .venv/bin/python src/prepare_sft_data.py

.venv/bin/python src/train_lora.py --config configs/sft_generic.yaml
.venv/bin/python src/train_lora.py --config configs/sft_targeted.yaml
```

### Step 4: SFT Evaluation & Diagnostics
```bash
.venv/bin/python src/eval_bfcl.py --run-name sft_generic_nothink --adapter-path adapters/sft_generic --scope main --batch-size 12
.venv/bin/python src/eval_bfcl.py --run-name sft_targeted_nothink --adapter-path adapters/sft_targeted --scope main --batch-size 12
.venv/bin/python src/eval_bfcl.py --run-name sft_targeted_think --adapter-path adapters/sft_targeted --scope think_subset --enable-thinking --batch-size 8 --max-tokens 1536

.venv/bin/python src/analyze_errors.py \
  --runs baseline_nothink sft_generic_nothink sft_targeted_nothink baseline_think sft_targeted_think \
  --out-prefix results/summary/full_comparison_3_1_3_2
```

### Useful `eval_bfcl.py` Flags
- **Auto-resume**: Every single-turn batch and multi-turn sample is appended to `results/<run_name>/checkpoints/<cat>.jsonl`. Re-running the same `--run-name` skips finished samples automatically.
- **Subset of categories**: Pass `--categories simple_python irrelevance live_multiple` for fast iteration during 3.3 ablations.
- **Re-score only**: Pass `--score-only` to re-run official BFCL scoring on existing checkpoints without inference.
- **Context guard**: Multi-turn inference enforces Qwen3-1.7B's official `max_position_embeddings=40960` to prevent runaway loops from OOM-swapping on 16GB machines; overflowing samples are recorded as failed (never dropped).

---

## 4. Concrete Hooks for Teammates Doing 3.3 & 3.4

Our 3.1/3.2 results leave four high-value, directly testable hypotheses for **3.3 (Deep Exploration)**:

1. **Mapping the Call/No-Call Pareto Frontier (Negative Ratio Sweep)**
   - 3.2 showed `0%` negatives (`SFT-Generic`) gives 98.3% unnecessary calls while `25%` negatives (`SFT-Targeted`) cuts unnecessary calls to 10.6% but raises over-refusal on callable tasks (2.06% → 3.17%).
   - *Experiment*: Modify `q_ace_nocall` / `q_hard_neg` in `src/prepare_sft_data.py` to sweep negative ratios `{0%, 5%, 10%, 15%, 25%}` and plot `Live AST Accuracy` vs `Irrelevance Accuracy`.
2. **Fixing Optional-Parameter Convention Mismatch**
   - 3.2 pinpointed `simple_function_checker:missing_optional` jumping from `8 → 49` after SFT because xLAM/ToolACE frequently omit optional args mentioned in user prompts.
   - *Experiment*: Filter training data to retain examples that populate optional parameters when mentioned in the query (or augment with explicit optional-arg prompts) and measure recovery on `simple_python` and `live_multiple`.
3. **Dual-Mode CoT-Preserving SFT (Thinking + Non-Thinking)**
   - 3.2 proved non-thinking-only SFT breaks `<think>...</think>` formatting under `enable_thinking=True` (Live AST 77.1% → 40.0%).
   - *Experiment*: Mix CoT tool-use trajectories (e.g., `interstellarninja/hermes_reasoning_tool_use`) with non-thinking samples so one LoRA adapter improves both modes—and test whether CoT SFT can eliminate Baseline-Think's over-calling regression on `irrelevance`.
4. **BFCL Automatic Evaluation Limitations Audit (for 3.3 / 3.4)**
   - Inspect `results/baseline_nothink/score/Qwen_Qwen3-1.7B-FC/live/BFCL_v4_live_simple_score.json`: several failures are rigid string-matching artifacts (e.g., `live_simple_13-3-9`: `"上海, China"` vs `["Shanghai, China", "上海,中国"]`; `live_simple_26-6-0`: including zip code `94704` in an address). Manually auditing 50–100 `live_simple`/`live_multiple` failures gives strong evidence for Section 3.4 ("what evidence supports true capability gain vs benchmark/format alignment?").
