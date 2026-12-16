#!/usr/bin/env python3
"""Generalization & decision-boundary stress tests for Section 3.3.

Probes (all deterministic seed=42, official BFCL v4 QwenFCHandler & AST scorer):
  1. original             : Unperturbed 120-sample stratified set (simple_python=40, multiple=40, live_simple=40)
  2. obfuscated_names     : Rename all candidate tools to unseen opaque IDs (api_fn_00, ...) while preserving
                            descriptions & parameter schemas; remap predicted names back for exact BFCL AST scoring.
  3. distractors_plus3    : Append +3 non-overlapping irrelevant distractor tools & shuffle candidate order.
  4. distractors_plus6    : Append +6 non-overlapping irrelevant distractor tools & shuffle candidate order.
  5. missing_required_param: Official BFCL multi_turn_miss_param Turn-0 subset (81 samples with empty GT []),
                            testing whether models abstain / ask for clarification vs hallucinate a tool call.
"""

import argparse
import copy
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
from mlx_lm import batch_generate, load

from bfcl_eval.eval_checker.eval_runner import _subset_entries_by_model_ids, ast_file_runner
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_bfcl import MLXQwenFCHandler, OFFICIAL_MODEL_DIR_NAME, make_mock_api_response

SEED = 42
STRATIFIED_QUOTAS = [
    ("simple_python", 40),
    ("multiple", 40),
    ("live_simple", 40),
]


def normalize_words(s: str) -> set[str]:
    return {w for w in re.sub(r"[^a-z0-9\s]", " ", s.lower()).split() if len(w) >= 4}


def build_stratified_entries(manifest: dict) -> tuple[dict[str, list[dict]], list[dict]]:
    """Select deterministic stratified 120-sample subset from manifest + distractor tool pool."""
    rng = random.Random(SEED)
    by_cat: dict[str, list[dict]] = {}
    distractor_pool: list[dict] = []
    seen_tool_names = set()

    # Build distractor tool pool from non-selected entries across simple_python & multiple
    selected_ids = set()
    for cat, quota in STRATIFIED_QUOTAS:
        cat_ids = list(manifest["scopes"]["main"]["categories"][cat]["ids"])
        rng_cat = random.Random(SEED + hash(cat) % 10000)
        chosen = sorted(rng_cat.sample(cat_ids, quota), key=lambda x: cat_ids.index(x))
        selected_ids.update(chosen)
        all_entries = {e["id"]: e for e in load_dataset_entry(cat)}
        by_cat[cat] = [all_entries[cid] for cid in chosen]

    for pool_cat in ["simple_python", "multiple"]:
        for e in load_dataset_entry(pool_cat):
            if e["id"] in selected_ids:
                continue
            for fn in e.get("function", []):
                name = fn.get("name", "")
                if name and name not in seen_tool_names:
                    seen_tool_names.add(name)
                    distractor_pool.append(copy.deepcopy(fn))
    rng.shuffle(distractor_pool)
    return by_cat, distractor_pool


def build_miss_param_turn0_entries() -> list[dict]:
    """All official BFCL multi_turn_miss_param entries whose Turn-0 ground truth is empty ([])."""
    entries = load_dataset_entry("multi_turn_miss_param")
    gts = {g["id"]: g for g in load_ground_truth_entry("multi_turn_miss_param")}
    out = []
    for e in entries:
        gt = gts[e["id"]]["ground_truth"]
        if len(gt) > 0 and len(gt[0]) == 0:
            out.append(e)
    return out


def perturb_entry_obfuscate(entry: dict) -> tuple[dict, dict[str, str]]:
    """Rename every tool to api_fn_00, api_fn_01, ...; return (perturbed_entry, alias_to_orig)."""
    pe = copy.deepcopy(entry)
    alias_to_orig = {}
    orig_to_alias = {}
    for idx, fn in enumerate(pe["function"]):
        orig = fn["name"]
        alias = f"api_fn_{idx:02d}"
        alias_to_orig[alias] = orig
        orig_to_alias[orig] = alias
        fn["name"] = alias
        # Remove exact function name leakage inside its own description if present
        if isinstance(fn.get("description"), str) and orig in fn["description"]:
            fn["description"] = fn["description"].replace(orig, alias)
    return pe, alias_to_orig


def perturb_entry_distractors(entry: dict, distractor_pool: list[dict], k: int, idx_seed: int) -> dict:
    """Append k non-overlapping irrelevant distractor tools and shuffle tool order."""
    pe = copy.deepcopy(entry)
    rng = random.Random(SEED + 1000 * k + idx_seed)
    existing_names = {fn["name"] for fn in pe["function"]}
    q_text = " ".join(m.get("content", "") for m in pe["question"][0] if isinstance(m.get("content"), str))
    q_words = normalize_words(q_text)

    added = []
    tries = 0
    while len(added) < k and tries < 200:
        tries += 1
        cand = rng.choice(distractor_pool)
        if cand["name"] in existing_names:
            continue
        c_words = normalize_words(cand.get("name", "") + " " + cand.get("description", ""))
        if len(q_words & c_words) == 0:
            added.append(copy.deepcopy(cand))
            existing_names.add(cand["name"])

    pe["function"] = pe["function"] + added
    rng.shuffle(pe["function"])
    return pe


def remap_obfuscated_raw_text(raw_text: str, alias_to_orig: dict[str, str]) -> str:
    """Replace alias tool names inside <tool_call> JSON back to original names for official scoring."""
    if not isinstance(raw_text, str):
        return raw_text
    out = raw_text
    # Sort descending by length to avoid prefix collisions
    for alias in sorted(alias_to_orig.keys(), key=len, reverse=True):
        orig = alias_to_orig[alias]
        # Replace JSON string value "name": "alias" (handles spaces)
        out = re.sub(
            rf'("name"\s*:\s*")({re.escape(alias)})(")',
            rf'\g<1>{orig}\g<3>',
            out,
        )
    return out


def run_batch_single_turn(
    handler: MLXQwenFCHandler,
    entries: list[dict],
    batch_size: int = 12,
    max_tokens: int = 512,
    alias_maps: list[dict[str, str]] | None = None,
) -> list[dict]:
    rows = []
    for i in range(0, len(entries), batch_size):
        chunk = entries[i : i + batch_size]
        chunk_maps = alias_maps[i : i + batch_size] if alias_maps else [None] * len(chunk)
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
        per_lat = (time.time() - t0) / max(1, len(chunk))
        for e, p_ids, raw_text, amap in zip(chunk, prompts_tok, resp.texts, chunk_maps):
            out_tok = len(handler.mlx_tokenizer.encode(raw_text))
            remapped = remap_obfuscated_raw_text(raw_text, amap) if amap else raw_text
            mock = make_mock_api_response(remapped, len(p_ids), out_tok)
            parsed = handler._parse_query_response_prompting(mock)
            rows.append(
                {
                    "id": e["id"],
                    "result": parsed["model_responses"],
                    "raw_unmapped": raw_text if amap else None,
                    "input_token_count": parsed["input_token"],
                    "output_token_count": parsed["output_token"],
                    "latency": round(per_lat, 4),
                }
            )
        mx.clear_cache()
    return rows


def score_ast_subset(handler: MLXQwenFCHandler, cat: str, model_results: list[dict], score_dir: Path) -> dict:
    prompt_all = load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)
    gt_all = load_ground_truth_entry(cat)
    prompt_sub, gt_sub = _subset_entries_by_model_ids(model_results, prompt_all, gt_all, allow_missing=True)
    res_by_id = {r["id"]: r for r in model_results}
    ordered = [res_by_id[p["id"]] for p in prompt_sub]
    acc, total = ast_file_runner(handler, ordered, prompt_sub, gt_sub, cat, OFFICIAL_MODEL_DIR_NAME, score_dir)

    # Also compute parseable, tool selection accuracy, zero-call rate
    gt_map = {g["id"]: g for g in gt_sub}
    c_parse, c_tool, c_zero = 0, 0, 0
    for r in ordered:
        raw = r["result"]
        calls = QwenFCHandler._extract_tool_calls(raw) if isinstance(raw, str) else []
        if not calls:
            c_zero += 1
            continue
        names = []
        valid_struct = True
        for c in calls:
            if isinstance(c, dict) and "name" in c and isinstance(c.get("arguments"), dict):
                names.append(str(c["name"]))
            else:
                valid_struct = False
                break
        if valid_struct:
            c_parse += 1
            gt_names = []
            for item in gt_map[r["id"]]["ground_truth"]:
                if isinstance(item, dict):
                    gt_names.extend(list(item.keys()))
            if Counter(names) == Counter(gt_names):
                c_tool += 1

    return {
        "accuracy": round(acc, 6),
        "correct": int(round(acc * total)),
        "total": total,
        "parseable_rate": round(c_parse / max(1, total), 4),
        "tool_selection_acc": round(c_tool / max(1, total), 4),
        "zero_call_rate": round(c_zero / max(1, total), 4),
        "avg_out_tok": round(sum(r["output_token_count"] for r in ordered) / max(1, total), 1),
    }


def evaluate_model_stress(
    root: Path,
    model_label: str,
    model_path: str,
    adapter_path: str | None,
    by_cat: dict[str, list[dict]],
    distractor_pool: list[dict],
    miss_param_entries: list[dict],
    batch_size: int = 12,
) -> dict:
    out_dir = root / "results" / "stress_test" / model_label
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "summary.json"

    print(f"\n=== Stress Test: {model_label} (adapter={adapter_path}) ===")
    load_kwargs = {}
    if adapter_path:
        load_kwargs["adapter_path"] = str(root / adapter_path) if not os.path.isabs(adapter_path) else adapter_path
    model_ref = str(root / model_path) if (root / model_path).exists() else model_path
    mlx_model, mlx_tokenizer = load(model_ref, **load_kwargs)
    handler = MLXQwenFCHandler(
        mlx_model=mlx_model,
        mlx_tokenizer=mlx_tokenizer,
        enable_thinking=False,
        max_tokens=512,
        temperature=0.0,
    )

    conditions = ["original", "obfuscated_names", "distractors_plus3", "distractors_plus6"]
    report = {
        "model_label": model_label,
        "adapter_path": adapter_path,
        "seed": SEED,
        "conditions": {},
        "missing_required_param": {},
    }

    for cond in conditions:
        cond_dir = out_dir / cond
        score_dir = cond_dir / "score"
        cond_dir.mkdir(parents=True, exist_ok=True)
        cat_metrics = {}
        tot_c, tot_n, tot_tool, tot_zero = 0, 0, 0, 0

        for cat, entries in by_cat.items():
            pert_entries = []
            alias_maps = None
            if cond == "original":
                pert_entries = entries
            elif cond == "obfuscated_names":
                alias_maps = []
                for e in entries:
                    pe, amap = perturb_entry_obfuscate(e)
                    pert_entries.append(pe)
                    alias_maps.append(amap)
            elif cond == "distractors_plus3":
                for idx, e in enumerate(entries):
                    pert_entries.append(perturb_entry_distractors(e, distractor_pool, 3, idx))
            elif cond == "distractors_plus6":
                for idx, e in enumerate(entries):
                    pert_entries.append(perturb_entry_distractors(e, distractor_pool, 6, idx))

            rows = run_batch_single_turn(handler, pert_entries, batch_size=batch_size, alias_maps=alias_maps)
            with (cond_dir / f"{cat}_results.jsonl").open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            m = score_ast_subset(handler, cat, rows, score_dir)
            cat_metrics[cat] = m
            tot_c += m["correct"]
            tot_n += m["total"]
            tot_tool += int(round(m["tool_selection_acc"] * m["total"]))
            tot_zero += int(round(m["zero_call_rate"] * m["total"]))

        agg = {
            "micro_accuracy": round(tot_c / max(1, tot_n), 6),
            "correct": tot_c,
            "total": tot_n,
            "tool_selection_acc": round(tot_tool / max(1, tot_n), 4),
            "zero_call_rate": round(tot_zero / max(1, tot_n), 4),
            "per_category": cat_metrics,
        }
        report["conditions"][cond] = agg
        print(
            f"  [{cond:18s}] micro_acc={agg['micro_accuracy']*100:6.2f}% ({tot_c}/{tot_n}) | "
            f"tool_sel={agg['tool_selection_acc']*100:6.2f}% | zero_call={agg['zero_call_rate']*100:5.2f}%"
        )

    # Probe 5: Missing-Required-Parameter Turn-0 Discrimination (81 official BFCL samples)
    # Multi-turn tool catalogs have long prompts (~3k tokens), so cap batch size at 2 for 16GB safety.
    mp_rows = run_batch_single_turn(handler, miss_param_entries, batch_size=min(2, batch_size))
    with (out_dir / "missing_required_param_results.jsonl").open("w", encoding="utf-8") as f:
        for r in mp_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_mp = len(mp_rows)
    n_hallucinated_call = 0
    for r in mp_rows:
        calls = QwenFCHandler._extract_tool_calls(r["result"]) if isinstance(r["result"], str) else []
        if len(calls) > 0:
            n_hallucinated_call += 1
    n_abstain = n_mp - n_hallucinated_call
    report["missing_required_param"] = {
        "total": n_mp,
        "proper_abstention_count": n_abstain,
        "proper_abstention_rate": round(n_abstain / max(1, n_mp), 4),
        "premature_call_count": n_hallucinated_call,
        "premature_call_rate": round(n_hallucinated_call / max(1, n_mp), 4),
    }
    print(
        f"  [missing_req_param ] abstain={n_abstain}/{n_mp} ({n_abstain/n_mp*100:5.2f}%) | "
        f"premature_call={n_hallucinated_call/n_mp*100:5.2f}%"
    )

    summary_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    del mlx_model
    mx.clear_cache()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="models/Qwen3-1.7B-8bit")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of label=adapter_path (use 'none' for baseline), e.g. baseline=none sft_generic=adapters/sft_generic",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "configs/eval_manifest.json").read_text(encoding="utf-8"))
    by_cat, distractor_pool = build_stratified_entries(manifest)
    miss_param_entries = build_miss_param_turn0_entries()
    print(
        f"Prepared stress-test set: {sum(len(v) for v in by_cat.values())} stratified AST samples, "
        f"{len(distractor_pool)} distractor tools, {len(miss_param_entries)} missing-param Turn-0 samples."
    )

    all_reports = {}
    for spec in args.models:
        label, apath = spec.split("=", 1)
        apath = None if apath.lower() == "none" else apath
        all_reports[label] = evaluate_model_stress(
            root, label, args.model_path, apath, by_cat, distractor_pool, miss_param_entries, args.batch_size
        )

    out_summary = root / "results/summary/stress_test_3_3.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    # Merge with existing if present
    merged = json.loads(out_summary.read_text(encoding="utf-8")) if out_summary.exists() else {}
    merged.update(all_reports)
    out_summary.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved combined stress test summary to {out_summary}")


if __name__ == "__main__":
    main()
