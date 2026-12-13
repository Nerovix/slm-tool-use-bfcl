#!/usr/bin/env python3
"""Official BFCL v4 inference & evaluation runner backed by MLX for Qwen3-1.7B."""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.generate import stream_generate
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler
from overrides import override
from tqdm import tqdm

from bfcl_eval.eval_checker.eval_runner import (
    _subset_entries_by_model_ids,
    ast_file_runner,
    multi_turn_runner,
    relevance_file_runner,
)
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from bfcl_eval.utils import (
    get_directory_structure_by_category,
    get_file_name_by_category,
    is_multi_turn,
    is_relevance_or_irrelevance,
    load_dataset_entry,
    load_ground_truth_entry,
)

OFFICIAL_MODEL_REGISTRY = "Qwen/Qwen3-1.7B-FC"
OFFICIAL_MODEL_DIR_NAME = OFFICIAL_MODEL_REGISTRY.replace("/", "_")


def make_mock_api_response(text: str, prompt_tokens: int, completion_tokens: int):
    return SimpleNamespace(
        choices=[SimpleNamespace(text=text)],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


class MLXQwenFCHandler(QwenFCHandler):
    """Official BFCL QwenFCHandler wired directly to in-process MLX generation."""

    def __init__(
        self,
        mlx_model,
        mlx_tokenizer,
        enable_thinking: bool = False,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ):
        super().__init__(
            model_name="Qwen/Qwen3-1.7B",
            temperature=temperature,
            registry_name=OFFICIAL_MODEL_REGISTRY,
            is_fc_model=True,
        )
        self.mlx_model = mlx_model
        self.mlx_tokenizer = mlx_tokenizer
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens
        self.sampler = make_sampler(temp=temperature)
        self.max_context_length = 40960
        self._kv_cache = None
        self._cached_tokens: list[int] = []

    def reset_kv_cache(self):
        self._kv_cache = None
        self._cached_tokens = []

    def build_prompt(self, messages: list[dict], functions: list[dict]) -> str:
        prompt = self._format_prompt(messages, functions)
        if not self.enable_thinking:
            prompt += "<think>\n\n</think>\n\n"
        return prompt

    @override
    def _query_prompting(self, inference_data: dict):
        functions = inference_data["function"]
        messages = inference_data["message"]
        prompt = self.build_prompt(messages, functions)
        inference_data["inference_input_log"] = {"formatted_prompt": prompt}

        prompt_ids = self.mlx_tokenizer.encode(prompt)
        input_tok = len(prompt_ids)
        if input_tok > self.max_context_length - 64:
            raise RuntimeError(
                f"Prompt length {input_tok} exceeds model max_context_length ({self.max_context_length})"
            )
        leftover = max(64, min(self.max_tokens, self.max_context_length - input_tok - 16))

        t0 = time.time()
        if self._kv_cache is None:
            self._kv_cache = make_prompt_cache(self.mlx_model)
            self._cached_tokens = []

        max_lcp = min(len(self._cached_tokens), len(prompt_ids) - 1)
        lcp = 0
        while lcp < max_lcp and self._cached_tokens[lcp] == prompt_ids[lcp]:
            lcp += 1

        cache_offset = self._kv_cache[0].offset
        if lcp > cache_offset:
            lcp = cache_offset
        if cache_offset > lcp:
            trim_prompt_cache(self._kv_cache, cache_offset - lcp)

        suffix_ids = prompt_ids[lcp:]
        text_parts = []
        gen_ids = []
        for resp in stream_generate(
            self.mlx_model,
            self.mlx_tokenizer,
            prompt=suffix_ids,
            max_tokens=leftover,
            sampler=self.sampler,
            prompt_cache=self._kv_cache,
        ):
            text_parts.append(resp.text)
            gen_ids.append(resp.token)

        text = "".join(text_parts)
        new_offset = self._kv_cache[0].offset
        self._cached_tokens = (prompt_ids + gen_ids)[:new_offset]

        latency = time.time() - t0
        mx.clear_cache()
        return make_mock_api_response(text, input_tok, len(gen_ids)), latency


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_single_turn_category(
    handler: MLXQwenFCHandler,
    entries: list[dict],
    ckpt_path: Path,
    batch_size: int,
    max_tokens: int,
    cat: str,
) -> list[dict]:
    existing = {r["id"]: r for r in load_jsonl(ckpt_path)}
    todo = [e for e in entries if e["id"] not in existing]
    if not todo:
        print(f"  [{cat}] Already complete ({len(existing)}/{len(entries)}), skipping inference.")
    else:
        print(f"  [{cat}] Running {len(todo)}/{len(entries)} single-turn samples (batch={batch_size}, max_tok={max_tokens})...")
        pbar = tqdm(total=len(todo), desc=f"  {cat}", leave=True)
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            prompts_tok = []
            for e in chunk:
                inf = handler._pre_query_processing_prompting(e)
                inf = handler.add_first_turn_message_prompting(inf, e["question"][0])
                p_str = handler.build_prompt(inf["message"], inf["function"])
                prompts_tok.append(handler.mlx_tokenizer.encode(p_str))

            t0 = time.time()
            resp = batch_generate(
                handler.mlx_model,
                handler.mlx_tokenizer,
                prompts=prompts_tok,
                max_tokens=max_tokens,
                sampler=handler.sampler,
                completion_batch_size=batch_size,
                prefill_batch_size=min(8, batch_size),
                verbose=False,
            )
            wall_dt = time.time() - t0
            per_sample_lat = wall_dt / max(1, len(chunk))

            new_rows = []
            for e, p_ids, raw_text in zip(chunk, prompts_tok, resp.texts):
                out_tok = len(handler.mlx_tokenizer.encode(raw_text))
                mock = make_mock_api_response(raw_text, len(p_ids), out_tok)
                parsed = handler._parse_query_response_prompting(mock)
                row = {
                    "id": e["id"],
                    "result": parsed["model_responses"],
                    "input_token_count": parsed["input_token"],
                    "output_token_count": parsed["output_token"],
                    "latency": round(per_sample_lat, 4),
                }
                if parsed.get("reasoning_content"):
                    row["reasoning_content"] = parsed["reasoning_content"]
                new_rows.append(row)
                existing[e["id"]] = row

            append_jsonl(ckpt_path, new_rows)
            mx.clear_cache()
            pbar.update(len(chunk))
        pbar.close()

    # Return in canonical order
    return [existing[e["id"]] for e in entries]


def run_multi_turn_category(
    handler: MLXQwenFCHandler,
    entries: list[dict],
    ckpt_path: Path,
    cat: str,
) -> list[dict]:
    existing = {r["id"]: r for r in load_jsonl(ckpt_path)}
    todo = [e for e in entries if e["id"] not in existing]
    if not todo:
        print(f"  [{cat}] Already complete ({len(existing)}/{len(entries)}), skipping inference.")
    else:
        print(f"  [{cat}] Running {len(todo)}/{len(entries)} multi-turn samples...")
        pbar = tqdm(total=len(todo), desc=f"  {cat}", leave=True)
        for e in todo:
            handler.reset_kv_cache()
            buf = io.StringIO()
            t0 = time.time()
            try:
                with contextlib.redirect_stdout(buf):
                    model_resp, meta = handler.inference_multi_turn_prompting(
                        e, include_input_log=False, exclude_state_log=True
                    )
                row = {
                    "id": e["id"],
                    "result": model_resp,
                    "input_token_count": meta["input_token_count"],
                    "output_token_count": meta["output_token_count"],
                    "latency": meta["latency"],
                    "inference_log": meta.get("inference_log", []),
                }
                if meta.get("reasoning_content"):
                    row["reasoning_content"] = meta["reasoning_content"]
            except Exception as exc:
                row = {
                    "id": e["id"],
                    "result": [],
                    "input_token_count": [],
                    "output_token_count": [],
                    "latency": [round(time.time() - t0, 4)],
                    "inference_log": [{"error": str(exc)}],
                }
            existing[e["id"]] = row
            append_jsonl(ckpt_path, [row])
            mx.clear_cache()
            pbar.update(1)
        pbar.close()

    return [existing[e["id"]] for e in entries]


def flatten_nums(x) -> list[float]:
    if isinstance(x, (int, float)):
        return [float(x)]
    if isinstance(x, list):
        out = []
        for v in x:
            out.extend(flatten_nums(v))
        return out
    return []


def score_category(
    handler: MLXQwenFCHandler,
    cat: str,
    model_results: list[dict],
    score_dir: Path,
) -> tuple[float, int]:
    prompt_all = load_dataset_entry(
        cat, include_prereq=False, include_language_specific_hint=False
    )
    if is_relevance_or_irrelevance(cat):
        prompt_sub, _ = _subset_entries_by_model_ids(
            model_results, prompt_all, None, allow_missing=True
        )
        # Ensure exact ID alignment order
        res_by_id = {r["id"]: r for r in model_results}
        ordered_results = [res_by_id[p["id"]] for p in prompt_sub]
        return relevance_file_runner(
            handler, ordered_results, prompt_sub, OFFICIAL_MODEL_DIR_NAME, cat, score_dir
        )
    else:
        gt_all = load_ground_truth_entry(cat)
        prompt_sub, gt_sub = _subset_entries_by_model_ids(
            model_results, prompt_all, gt_all, allow_missing=True
        )
        res_by_id = {r["id"]: r for r in model_results}
        ordered_results = [res_by_id[p["id"]] for p in prompt_sub]
        if is_multi_turn(cat):
            return multi_turn_runner(
                handler, ordered_results, prompt_sub, gt_sub, OFFICIAL_MODEL_DIR_NAME, cat, score_dir
            )
        else:
            return ast_file_runner(
                handler, ordered_results, prompt_sub, gt_sub, cat, OFFICIAL_MODEL_DIR_NAME, score_dir
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True, help="Output directory name under results/")
    parser.add_argument("--model-path", default="models/Qwen3-1.7B-8bit")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--manifest", default="configs/eval_manifest.json")
    parser.add_argument("--scope", default="main", choices=["main", "think_subset"])
    parser.add_argument("--categories", nargs="*", default=None, help="Optional subset of categories to run")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / args.manifest).read_text(encoding="utf-8"))
    scope_data = manifest["scopes"][args.scope]
    categories = args.categories if args.categories else list(scope_data["categories"].keys())

    max_tokens = args.max_tokens
    if max_tokens is None:
        max_tokens = 1536 if args.enable_thinking else 512

    run_dir = root / "results" / args.run_name
    raw_dir = run_dir / "raw" / OFFICIAL_MODEL_DIR_NAME
    score_dir = run_dir / "score"
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== BFCL v4 Eval: run={args.run_name} | scope={args.scope} | thinking={args.enable_thinking} ===")
    print(f"Model: {args.model_path} | Adapter: {args.adapter_path} | Categories: {len(categories)}")

    mlx_model, mlx_tokenizer = (None, None)
    if not args.score_only:
        t_load = time.time()
        load_kwargs = {}
        if args.adapter_path:
            load_kwargs["adapter_path"] = str(root / args.adapter_path) if not os.path.isabs(args.adapter_path) else args.adapter_path
        model_ref = str(root / args.model_path) if (root / args.model_path).exists() else args.model_path
        mlx_model, mlx_tokenizer = load(model_ref, **load_kwargs)
        print(f"Loaded MLX model in {time.time() - t_load:.2f}s")

    handler = MLXQwenFCHandler(
        mlx_model=mlx_model,
        mlx_tokenizer=mlx_tokenizer,
        enable_thinking=args.enable_thinking,
        max_tokens=max_tokens,
        temperature=0.0,
    )

    summary = {
        "run_name": args.run_name,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "scope": args.scope,
        "enable_thinking": args.enable_thinking,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "bfcl_eval_version": manifest["bfcl_eval_version"],
        "seed": manifest["seed"],
        "categories": {},
    }

    t_start = time.time()
    for cat in categories:
        cat_meta = scope_data["categories"][cat]
        id_set = set(cat_meta["ids"])
        # Load with official inference defaults (including language-specific hints & multi-turn setup)
        all_entries = load_dataset_entry(cat)
        entries = [e for e in all_entries if e["id"] in id_set]
        # Preserve canonical order from manifest
        entry_by_id = {e["id"]: e for e in entries}
        ordered_entries = [entry_by_id[cid] for cid in cat_meta["ids"]]

        ckpt_path = ckpt_dir / f"{cat}.jsonl"
        if args.score_only:
            results = load_jsonl(ckpt_path)
        elif is_multi_turn(cat):
            results = run_multi_turn_category(handler, ordered_entries, ckpt_path, cat)
        else:
            results = run_single_turn_category(
                handler, ordered_entries, ckpt_path, args.batch_size, max_tokens, cat
            )

        # Save in official BFCL v4 result path structure
        out_subdir = raw_dir / get_directory_structure_by_category(cat)
        out_file = out_subdir / get_file_name_by_category(cat, is_result_file=True)
        write_jsonl(out_file, results)

        # Score using official BFCL v4 runners
        acc, total = score_category(handler, cat, results, score_dir)

        in_toks = [v for r in results for v in flatten_nums(r.get("input_token_count", []))]
        out_toks = [v for r in results for v in flatten_nums(r.get("output_token_count", []))]
        lats = [v for r in results for v in flatten_nums(r.get("latency", []))]

        summary["categories"][cat] = {
            "accuracy": round(acc, 6),
            "correct_count": int(round(acc * total)),
            "total_count": total,
            "total_official": cat_meta["total_official"],
            "is_full": cat_meta["is_full"],
            "avg_input_tokens": round(sum(in_toks) / max(1, len(in_toks)), 2),
            "avg_output_tokens": round(sum(out_toks) / max(1, len(out_toks)), 2),
            "total_output_tokens": int(sum(out_toks)),
            "avg_latency_s": round(sum(lats) / max(1, len(lats)), 3),
        }
        tag = "FULL" if cat_meta["is_full"] else f"SUBSET {total}/{cat_meta['total_official']}"
        print(
            f"  => {cat:26s}: {acc*100:6.2f}% ({int(round(acc*total))}/{total}) [{tag}] | "
            f"out_tok={summary['categories'][cat]['avg_output_tokens']:.1f}"
        )

    summary["wall_time_s"] = round(time.time() - t_start, 2)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved summary to {run_dir / 'summary.json'} (wall time: {summary['wall_time_s']/60:.1f} min)")


if __name__ == "__main__":
    main()
