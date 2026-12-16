#!/usr/bin/env python3
"""Statistical significance (Bootstrap 95% CI & McNemar exact test) and deep error unnesting for BFCL v4."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from bfcl_eval.utils import get_directory_structure_by_category, get_file_name_by_category

OFFICIAL_MODEL_DIR_NAME = "Qwen_Qwen3-1.7B-FC"

NON_LIVE_AST = [
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
]
LIVE_AST = [
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
]
IRRELEVANCE_CATS = ["irrelevance", "live_irrelevance"]
RELEVANCE_CATS = ["live_relevance"]
MULTI_TURN_CATS = [
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_per_sample_pass(run_dir: Path, categories: list[str]) -> dict[str, dict[str, int]]:
    """Return {cat: {sample_id: 1 if pass else 0}}."""
    raw_root = run_dir / "raw" / OFFICIAL_MODEL_DIR_NAME
    score_root = run_dir / "score" / OFFICIAL_MODEL_DIR_NAME
    out = {}
    for cat in categories:
        subdir = get_directory_structure_by_category(cat)
        raw_file = raw_root / subdir / get_file_name_by_category(cat, is_result_file=True)
        score_file = score_root / subdir / f"BFCL_v4_{cat}_score.json"
        if not raw_file.exists() or not score_file.exists():
            continue
        raw_rows = load_jsonl(raw_file)
        score_rows = load_jsonl(score_file)
        fail_ids = {f["id"] for f in score_rows[1:]}
        out[cat] = {r["id"]: (0 if r["id"] in fail_ids else 1) for r in raw_rows}
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) 95% percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def mcnemar_exact(a: list[int], b: list[int]) -> dict:
    """Two-sided exact McNemar test on paired binary outcomes (a=baseline, b=candidate)."""
    assert len(a) == len(b)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)  # baseline right, candidate wrong
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)  # baseline wrong, candidate right
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    delta = (sum(b) - sum(a)) / max(1, len(a))
    return {
        "n": len(a),
        "a_acc": round(sum(a) / max(1, len(a)), 6),
        "b_acc": round(sum(b) / max(1, len(b)), 6),
        "delta": round(delta, 6),
        "b_only_correct": n01,
        "a_only_correct": n10,
        "p_value": round(p_val, 6),
        "sig_005": p_val < 0.05,
        "sig_001": p_val < 0.01,
    }


def deep_unnest_ast_errors(run_dir: Path, categories: list[str] | None = None) -> dict:
    """Unnest missing_optional and zero-call over-refusal from BFCL's parallel/simple error buckets."""
    cats = categories or (NON_LIVE_AST + LIVE_AST)
    score_root = run_dir / "score" / OFFICIAL_MODEL_DIR_NAME
    raw_root = run_dir / "raw" / OFFICIAL_MODEL_DIR_NAME

    counts = Counter()
    per_cat = {}
    tot_samples = 0
    for cat in cats:
        subdir = get_directory_structure_by_category(cat)
        score_file = score_root / subdir / f"BFCL_v4_{cat}_score.json"
        raw_file = raw_root / subdir / get_file_name_by_category(cat, is_result_file=True)
        if not score_file.exists() or not raw_file.exists():
            continue
        raw_rows = load_jsonl(raw_file)
        tot_samples += len(raw_rows)
        failures = load_jsonl(score_file)[1:]
        c_cat = Counter()
        for r in failures:
            et = str(r.get("error_type", ""))
            errs = r.get("error", [])
            err_str = " ".join(str(x) for x in errs) if isinstance(errs, list) else str(errs)
            decoded = r.get("model_result_decoded", None)
            if "Optional parameter" in err_str or "missing_optional" in et:
                bucket = "missing_optional_total"
            elif (
                (isinstance(decoded, list) and len(decoded) == 0)
                or "got 0" in err_str
                or "Invalid syntax" in err_str
                or "decoder_failed" in et
            ):
                bucket = "over_refusal_or_parse_fail"
            elif "wrong_count" in et:
                bucket = "wrong_call_count_nonzero"
            elif "wrong_func" in et or "func_name" in et:
                bucket = "wrong_tool_selection"
            elif "missing_required" in et:
                bucket = "missing_required_param"
            elif "type_error" in et:
                bucket = "param_type_error"
            elif "value_error" in et:
                bucket = "param_value_error"
            elif "cannot_find_match" in et:
                bucket = "parallel_arg_or_value_mismatch"
            else:
                bucket = "other"
            counts[bucket] += 1
            c_cat[bucket] += 1
        per_cat[cat] = {"n": len(raw_rows), "failures": len(failures), "breakdown": dict(c_cat)}

    return {
        "total_callable_samples": tot_samples,
        "total_failures": sum(counts.values()),
        "unnested_breakdown": dict(counts.most_common()),
        "per_category": per_cat,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="baseline_nothink")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="results/summary/stats_significance_3_3.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    all_cats = NON_LIVE_AST + LIVE_AST + IRRELEVANCE_CATS + RELEVANCE_CATS + MULTI_TURN_CATS
    base_pass = load_per_sample_pass(root / "results" / args.baseline, all_cats)

    groups = {
        "non_live_ast_micro": NON_LIVE_AST,
        "live_ast_micro": LIVE_AST,
        "all_ast_micro": NON_LIVE_AST + LIVE_AST,
        "irrelevance_micro": IRRELEVANCE_CATS,
        "multi_turn_micro": MULTI_TURN_CATS,
    }

    report = {"baseline": args.baseline, "runs": {}}
    for run in args.runs:
        rdir = root / "results" / run
        rpass = load_per_sample_pass(rdir, all_cats)
        run_info = {
            "bootstrap_95ci": {},
            "mcnemar_vs_baseline": {},
            "unnested_ast_errors": deep_unnest_ast_errors(rdir),
        }
        for gname, gcats in groups.items():
            present = [c for c in gcats if c in rpass]
            if not present:
                continue
            vec_r = []
            vec_b = []
            for c in present:
                for sid, val in rpass[c].items():
                    vec_r.append(val)
                    if c in base_pass and sid in base_pass[c]:
                        vec_b.append(base_pass[c][sid])
            mean, lo, hi = bootstrap_ci(np.array(vec_r, dtype=float))
            run_info["bootstrap_95ci"][gname] = {
                "n": len(vec_r),
                "acc": round(mean, 6),
                "ci95_low": round(lo, 6),
                "ci95_high": round(hi, 6),
            }
            if run != args.baseline and len(vec_b) == len(vec_r):
                run_info["mcnemar_vs_baseline"][gname] = mcnemar_exact(vec_b, vec_r)

        report["runs"][run] = run_info
        print(f"\n=== {run} ===")
        for gname, ci in run_info["bootstrap_95ci"].items():
            mc = run_info["mcnemar_vs_baseline"].get(gname)
            p_str = f" | McNemar p={mc['p_value']:.4g} (Δ={mc['delta']*100:+.2f}%)" if mc else ""
            print(f"  {gname:20s} (n={ci['n']:4d}): {ci['acc']*100:6.2f}% [{ci['ci95_low']*100:5.2f}%, {ci['ci95_high']*100:5.2f}%]{p_str}")
        print("  unnested AST errors:", run_info["unnested_ast_errors"]["unnested_breakdown"])

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved significance report to {out_path}")


if __name__ == "__main__":
    main()
