#!/usr/bin/env python3
"""Diagnostic error analysis and cross-model comparison for BFCL v4 runs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from bfcl_eval.utils import (
    get_directory_structure_by_category,
    get_file_name_by_category,
    is_multi_turn,
    is_relevance_or_irrelevance,
    load_ground_truth_entry,
)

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
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_tool_names_from_raw(raw_text) -> tuple[bool, list[str]]:
    """Return (parseable_as_tool_call, [tool_names])."""
    if not isinstance(raw_text, str):
        return False, []
    calls = QwenFCHandler._extract_tool_calls(raw_text)
    if not calls:
        return False, []
    names = []
    for c in calls:
        if isinstance(c, dict) and "name" in c and isinstance(c.get("arguments"), dict):
            names.append(str(c["name"]))
        else:
            return False, []
    return True, names


def extract_gt_tool_names(gt_entry: dict) -> list[str]:
    gt = gt_entry["ground_truth"]
    names = []
    for item in gt:
        if isinstance(item, dict):
            names.extend(list(item.keys()))
    return names


def classify_bfcl_error_type(err_type: str) -> str:
    if not err_type:
        return "other"
    et = err_type.lower()
    if "decode" in et or "ast_decoder" in et:
        return "parse_or_format_failure"
    if "wrong_count" in et or "wrong_func_count" in et:
        return "wrong_call_count"
    if "func_name" in et or "wrong_func" in et or "not_found" in et:
        return "wrong_tool_selection"
    if "missing_required" in et:
        return "missing_required_param"
    if "unexpected_param" in et:
        return "unexpected_param"
    if "type_error" in et:
        return "param_type_error"
    if "value_error" in et:
        return "param_value_error"
    if "irrelevance" in et:
        return "unnecessary_tool_call"
    if "relevance" in et:
        return "missed_tool_call"
    if "multi_turn" in et:
        return et
    return err_type


def analyze_run(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raw_root = run_dir / "raw" / OFFICIAL_MODEL_DIR_NAME
    score_root = run_dir / "score" / OFFICIAL_MODEL_DIR_NAME

    diag = {
        "run_name": summary["run_name"],
        "enable_thinking": summary["enable_thinking"],
        "scope": summary["scope"],
        "categories": {},
        "aggregates": {},
        "single_turn_ast_diagnostics": {},
        "error_taxonomy_single_turn_ast": {},
        "error_taxonomy_multi_turn": {},
        "sample_failures": {},
    }

    # Counters for single-turn callable (AST) tasks
    ast_total = 0
    ast_correct = 0
    ast_parseable = 0
    ast_tool_match = 0
    ast_arg_correct_given_tool = 0
    ast_error_coarse = Counter()
    ast_error_raw = Counter()
    mt_error_raw = Counter()

    # Counters for irrelevance
    irrel_total = 0
    irrel_unnecessary_calls = 0

    for cat, meta in summary["categories"].items():
        subdir = get_directory_structure_by_category(cat)
        raw_file = raw_root / subdir / get_file_name_by_category(cat, is_result_file=True)
        score_file = score_root / subdir / f"BFCL_v4_{cat}_score.json"

        raw_rows = load_jsonl(raw_file)
        score_rows = load_jsonl(score_file)
        score_header = score_rows[0] if score_rows else {}
        failures = score_rows[1:] if len(score_rows) > 1 else []

        cat_err_counts = Counter()
        for f in failures:
            et = f.get("error_type")
            if not et and isinstance(f.get("error"), dict):
                et = f["error"].get("error_type")
            if not et and isinstance(f.get("error"), list) and f["error"]:
                et = str(f["error"][0])[:80]
            et = et or "unknown"
            cat_err_counts[et] += 1

        cat_diag = {
            **meta,
            "error_type_counts": dict(cat_err_counts.most_common(10)),
        }

        if cat in (NON_LIVE_AST + LIVE_AST):
            gt_all = {g["id"]: g for g in load_ground_truth_entry(cat)}
            fail_ids = {f["id"] for f in failures}
            c_parseable = 0
            c_tool_ok = 0
            c_correct = 0
            for r in raw_rows:
                ok_parse, pred_names = extract_tool_names_from_raw(r["result"])
                if ok_parse:
                    c_parseable += 1
                gt_names = extract_gt_tool_names(gt_all[r["id"]])
                # Compare multiset of tool names (order-insensitive for parallel)
                tool_ok = ok_parse and (Counter(pred_names) == Counter(gt_names))
                if tool_ok:
                    c_tool_ok += 1
                is_pass = r["id"] not in fail_ids
                if is_pass:
                    c_correct += 1
                    if tool_ok:
                        ast_arg_correct_given_tool += 1

            n = len(raw_rows)
            ast_total += n
            ast_correct += c_correct
            ast_parseable += c_parseable
            ast_tool_match += c_tool_ok
            cat_diag["parseable_rate"] = round(c_parseable / max(1, n), 4)
            cat_diag["tool_selection_acc"] = round(c_tool_ok / max(1, n), 4)
            cat_diag["arg_acc_given_tool"] = round(c_correct / max(1, c_tool_ok), 4)

            for f in failures:
                et = f.get("error_type", "unknown")
                ast_error_raw[et] += 1
                ast_error_coarse[classify_bfcl_error_type(et)] += 1

            # Store up to 2 compact representative failures per category
            if failures:
                diag["sample_failures"][cat] = [
                    {
                        "id": f.get("id"),
                        "error_type": f.get("error_type"),
                        "error": f.get("error"),
                        "model_result_raw": str(f.get("model_result_raw", ""))[:300],
                        "possible_answer": f.get("possible_answer"),
                    }
                    for f in failures[:2]
                ]

        elif cat in IRRELEVANCE_CATS:
            n = len(raw_rows)
            n_fail = len(failures)  # In BFCL irrelevance, failure == model emitted a tool call
            irrel_total += n
            irrel_unnecessary_calls += n_fail
            cat_diag["unnecessary_call_rate"] = round(n_fail / max(1, n), 4)
            if failures:
                diag["sample_failures"][cat] = [
                    {
                        "id": f.get("id"),
                        "error_type": "unnecessary_tool_call",
                        "model_result_raw": str(f.get("model_result", ""))[:300],
                    }
                    for f in failures[:2]
                ]

        elif cat in MULTI_TURN_CATS:
            for f in failures:
                et = f.get("error_type")
                if not et and isinstance(f.get("error"), dict):
                    et = f["error"].get("error_type")
                mt_error_raw[et or "unknown"] += 1

        diag["categories"][cat] = cat_diag

    # Clearly labeled custom aggregates (strictly distinguished from Official BFCL v4 Overall)
    cats = diag["categories"]

    def avg_of(keys):
        present = [cats[k]["accuracy"] for k in keys if k in cats]
        return round(sum(present) / len(present), 6) if present else None

    def weighted_of(keys):
        present = [cats[k] for k in keys if k in cats]
        if not present:
            return None
        tot_c = sum(x["correct_count"] for x in present)
        tot_n = sum(x["total_count"] for x in present)
        return round(tot_c / max(1, tot_n), 6)

    # Official Non-Live AST formula (since all 7 Non-Live categories are FULL in main scope!):
    # simple_avg = mean(simple_python, simple_java, simple_javascript)
    # non_live_ast_official = mean(simple_avg, multiple, parallel, parallel_multiple)
    nl_official = None
    if all(k in cats and cats[k]["is_full"] for k in NON_LIVE_AST):
        simple_avg = avg_of(["simple_python", "simple_java", "simple_javascript"])
        nl_official = round(
            (simple_avg + cats["multiple"]["accuracy"] + cats["parallel"]["accuracy"] + cats["parallel_multiple"]["accuracy"]) / 4.0,
            6,
        )

    diag["aggregates"] = {
        "note": "Custom subset aggregates are NOT official BFCL v4 Overall scores (Agentic Web Search/Memory not included).",
        "non_live_ast_official_unweighted": nl_official,
        "non_live_ast_micro": weighted_of(NON_LIVE_AST),
        "live_ast_subset_micro": weighted_of(LIVE_AST),
        "live_ast_subset_macro": avg_of(LIVE_AST),
        "irrelevance_macro": avg_of(IRRELEVANCE_CATS),
        "irrelevance_micro": weighted_of(IRRELEVANCE_CATS),
        "multi_turn_subset_macro": avg_of(MULTI_TURN_CATS),
        "all_evaluated_micro": weighted_of(list(cats.keys())),
        "all_evaluated_macro": avg_of(list(cats.keys())),
        "avg_output_tokens_single_turn": round(
            sum(
                cats[k]["avg_output_tokens"] * cats[k]["total_count"]
                for k in cats
                if k not in MULTI_TURN_CATS
            )
            / max(
                1,
                sum(cats[k]["total_count"] for k in cats if k not in MULTI_TURN_CATS),
            ),
            2,
        ),
    }

    diag["single_turn_ast_diagnostics"] = {
        "total_callable_samples": ast_total,
        "output_parseable_rate": round(ast_parseable / max(1, ast_total), 4),
        "tool_selection_accuracy": round(ast_tool_match / max(1, ast_total), 4),
        "arg_accuracy_given_tool_correct": round(ast_arg_correct_given_tool / max(1, ast_tool_match), 4),
        "end_to_end_ast_accuracy": round(ast_correct / max(1, ast_total), 4),
        "irrelevance_total_samples": irrel_total,
        "unnecessary_call_rate": round(irrel_unnecessary_calls / irrel_total, 4) if irrel_total > 0 else None,
    }
    diag["error_taxonomy_single_turn_ast"] = {
        "coarse": dict(ast_error_coarse.most_common()),
        "raw_bfcl": dict(ast_error_raw.most_common(20)),
    }
    diag["error_taxonomy_multi_turn"] = dict(mt_error_raw.most_common(20))
    return diag


def format_markdown_comparison(diags: list[dict]) -> str:
    lines = []
    run_names = [d["run_name"] for d in diags]
    all_cats = []
    for d in diags:
        for c in d["categories"]:
            if c not in all_cats:
                all_cats.append(c)

    lines.append("# BFCL v4 Evaluation Comparison\n")
    header = "| Category | Eval N | " + " | ".join(run_names) + " |"
    sep = "|---|---:|" + "|".join(["---:"] * len(run_names)) + "|"
    lines.append(header)
    lines.append(sep)

    for c in all_cats:
        n_str = ""
        vals = []
        for d in diags:
            if c in d["categories"]:
                info = d["categories"][c]
                if not n_str:
                    tag = "full" if info["is_full"] else f"/{info['total_official']}"
                    n_str = f"{info['total_count']} ({tag})"
                vals.append(f"{info['accuracy']*100:.2f}%")
            else:
                vals.append("—")
        lines.append(f"| `{c}` | {n_str} | " + " | ".join(vals) + " |")

    lines.append("\n## Aggregates & Diagnostic Metrics\n")
    agg_keys = [
        ("Non-Live AST (Official 4-group unweighted, FULL)", lambda d: d["aggregates"].get("non_live_ast_official_unweighted")),
        ("Live AST (Subset micro)", lambda d: d["aggregates"].get("live_ast_subset_micro")),
        ("Irrelevance (Macro: Non-Live + Live subset)", lambda d: d["aggregates"].get("irrelevance_macro")),
        ("Multi-Turn (Subset macro, 4x25)", lambda d: d["aggregates"].get("multi_turn_subset_macro")),
        ("Output Parseable Rate (AST callable)", lambda d: d["single_turn_ast_diagnostics"].get("output_parseable_rate")),
        ("Tool Selection Accuracy (AST callable)", lambda d: d["single_turn_ast_diagnostics"].get("tool_selection_accuracy")),
        ("Arg Accuracy | Tool Correct (AST callable)", lambda d: d["single_turn_ast_diagnostics"].get("arg_accuracy_given_tool_correct")),
        ("Unnecessary Call Rate (Irrelevance, lower=better)", lambda d: d["single_turn_ast_diagnostics"].get("unnecessary_call_rate")),
    ]
    lines.append("| Metric | " + " | ".join(run_names) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(run_names)) + "|")
    for label, fn in agg_keys:
        vals = []
        for d in diags:
            v = fn(d)
            vals.append(f"{v*100:.2f}%" if isinstance(v, (int, float)) else "—")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    lines.append(
        "| Avg Output Tokens (Single-Turn) | "
        + " | ".join(f"{d['aggregates']['avg_output_tokens_single_turn']:.1f}" for d in diags)
        + " |"
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="Run names under results/")
    parser.add_argument("--out-prefix", default="results/summary/analysis")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    diags = []
    for r in args.runs:
        d = analyze_run(root / "results" / r)
        diags.append(d)
        out_single = root / "results" / r / "diagnostics.json"
        out_single.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {out_single}")

    out_prefix = root / args.out_prefix
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    (out_prefix.with_suffix(".json")).write_text(
        json.dumps(diags, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = format_markdown_comparison(diags)
    (out_prefix.with_suffix(".md")).write_text(md, encoding="utf-8")
    print(f"Wrote {out_prefix.with_suffix('.md')}")
    print("\n" + md)


if __name__ == "__main__":
    main()
