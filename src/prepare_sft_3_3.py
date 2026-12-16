#!/usr/bin/env python3
"""Prepare strictly controlled 3.3 exploration datasets (Pareto sweep & optional-param intervention).

All datasets enforce zero overlap with all 17 BFCL v4 evaluation categories (same leakage audit
as 3.2) and preserve the exact 3,000 train / 200 valid budget and Qwen3 non-thinking chat template.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_sft_data import (
    MODEL_PATH,
    REFUSAL_TEMPLATES,
    SEED,
    TRAIN_SIZE,
    VALID_SIZE,
    format_tool_calls_xml,
    load_bfcl_forbidden_queries,
    make_record,
    normalize_text,
    normalize_xlam_tool,
    parse_toolace_call_string,
    parse_toolace_system_tools,
    verify_xlam_calls_against_tools,
)


def compute_call_opt_stats(calls: list[dict], tools: list[dict]) -> tuple[int, int, bool]:
    """Return (opt_slots, opt_filled, has_zero_opt_when_opt_exists) across all calls."""
    tmap = {t["name"]: t for t in tools}
    opt_slots = 0
    opt_filled = 0
    zero_opt = False
    for c in calls:
        t = tmap.get(c["name"])
        if not t:
            continue
        params = t.get("parameters") or {}
        props = params.get("properties") or {}
        if not isinstance(props, dict):
            continue
        reqs = set(params.get("required") or [])
        opts = set(props.keys()) - reqs
        if opts:
            filled = len(opts & set(c["arguments"].keys()))
            opt_slots += len(opts)
            opt_filled += filled
            if filled == 0:
                zero_opt = True
    return opt_slots, opt_filled, zero_opt


def load_pools(root: Path):
    forbidden_queries = load_bfcl_forbidden_queries()
    print(f"Loaded {len(forbidden_queries)} normalized BFCL v4 test queries for leakage audit.")

    # 1. Load xLAM-60k
    xlam_raw = json.loads((root / "data/raw/xlam/xlam_function_calling_60k.json").read_text(encoding="utf-8"))
    xlam_all_parsed = []
    xlam_pool_tools = []
    leaked_xlam = 0
    for item in xlam_raw:
        q = item.get("query", "").strip()
        if not q or normalize_text(q) in forbidden_queries:
            if q and normalize_text(q) in forbidden_queries:
                leaked_xlam += 1
            continue
        try:
            tools = [normalize_xlam_tool(t) for t in json.loads(item["tools"])]
            answers = json.loads(item["answers"])
        except Exception:
            continue
        if not tools or not answers:
            continue
        xlam_pool_tools.extend(tools)
        valid = verify_xlam_calls_against_tools(answers, tools)
        opt_slots, opt_filled, zero_opt = compute_call_opt_stats(answers, tools) if valid else (0, 0, False)
        xlam_all_parsed.append(
            {
                "id": item["id"],
                "query": q,
                "tools": tools,
                "answers": answers,
                "n_tools": len(tools),
                "n_calls": len(answers),
                "schema_valid": valid,
                "opt_slots": opt_slots,
                "opt_filled": opt_filled,
                "all_opt_filled": (opt_slots == opt_filled),
                "zero_opt": zero_opt,
            }
        )
    print(f"xLAM parsed: {len(xlam_all_parsed)} (removed {leaked_xlam} BFCL overlaps)")

    # 2. Load ToolACE
    ds_ace = load_dataset("Team-ACE/ToolACE", split="train")
    ace_single_calls = []
    ace_multi_turn_steps = []
    ace_no_calls = []
    leaked_ace = 0

    for row in ds_ace:
        tools = parse_toolace_system_tools(row["system"])
        if not tools:
            continue
        tool_names = [t["name"] for t in tools]
        convs = row["conversations"]
        if any(normalize_text(m["value"]) in forbidden_queries for m in convs if m["from"] == "user"):
            leaked_ace += 1
            continue

        has_tool_role = any(m["from"] == "tool" for m in convs)
        history = []
        valid_conv = True
        step_records = []
        any_call_in_conv = False

        for m in convs:
            role = m["from"]
            val = m["value"].strip()
            if role == "user":
                history.append({"role": "user", "content": val})
            elif role == "tool":
                history.append({"role": "tool", "content": val})
            elif role == "assistant":
                if not history:
                    valid_conv = False
                    break
                parsed_calls = parse_toolace_call_string(val, tool_names)
                if parsed_calls is not None:
                    any_call_in_conv = True
                    opt_slots, opt_filled, zero_opt = compute_call_opt_stats(parsed_calls, tools)
                    target = format_tool_calls_xml(parsed_calls)
                    step_records.append((list(history), target, "call", opt_slots, opt_filled, zero_opt))
                    history.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": c["name"], "arguments": c["arguments"]}}
                                for c in parsed_calls
                            ],
                        }
                    )
                else:
                    if val.startswith("[") and "(" in val and val.endswith("]"):
                        valid_conv = False
                        break
                    step_records.append((list(history), val, "text", 0, 0, False))
                    history.append({"role": "assistant", "content": val})
            else:
                valid_conv = False
                break

        if not valid_conv or not step_records:
            continue

        if has_tool_role and any_call_in_conv:
            for hist, target, kind, os_, of_, zo_ in step_records:
                ace_multi_turn_steps.append((hist, tools, target, f"toolace_multiturn_{kind}", os_, of_, zo_))
        elif not any_call_in_conv:
            hist, target, _, _, _, _ = step_records[0]
            if len(target) <= 600:
                ace_no_calls.append((hist, tools, target, "toolace_nocall", 0, 0, False))
        else:
            hist, target, kind, os_, of_, zo_ = step_records[0]
            if kind == "call":
                ace_single_calls.append((hist, tools, target, "toolace_single_call", os_, of_, zo_))

    print(
        f"ToolACE parsed (removed {leaked_ace} BFCL overlaps): "
        f"multi_turn_steps={len(ace_multi_turn_steps)}, single_calls={len(ace_single_calls)}, no_calls={len(ace_no_calls)}"
    )

    unique_tools_by_name = {}
    for t in xlam_pool_tools:
        if t["name"] not in unique_tools_by_name:
            unique_tools_by_name[t["name"]] = t
    unique_tool_list = list(unique_tools_by_name.values())

    return {
        "leaked_xlam": leaked_xlam,
        "leaked_ace": leaked_ace,
        "xlam_all_parsed": xlam_all_parsed,
        "unique_tool_list": unique_tool_list,
        "ace_single_calls": ace_single_calls,
        "ace_multi_turn_steps": ace_multi_turn_steps,
        "ace_no_calls": ace_no_calls,
    }


def build_variant(
    tokenizer,
    pools: dict,
    name: str,
    neg_ratio: float,
    opt_complete_filter: bool = False,
    xlam_pos_share: float = 8.0 / 15.0,
    ace_mt_pos_share: float = 4.0 / 15.0,
    ace_single_pos_share: float = 3.0 / 15.0,
    seed_offset: int = 100,
):
    """Build a 3,000 train + 200 valid dataset with controlled negative ratio & optional-param filter."""
    rng = random.Random(SEED + seed_offset)
    total = TRAIN_SIZE + VALID_SIZE  # 3200
    n_neg = int(round(total * neg_ratio))
    n_pos = total - n_neg

    q_ace_nocall = n_neg // 2
    q_hard_neg = n_neg - q_ace_nocall

    q_xlam_complex = int(round(n_pos * xlam_pos_share))
    q_ace_mt = int(round(n_pos * ace_mt_pos_share))
    q_ace_single = n_pos - q_xlam_complex - q_ace_mt

    # 1. xLAM complex positives
    xlam_pool = [
        x
        for x in pools["xlam_all_parsed"]
        if x["schema_valid"] and (x["n_calls"] >= 2 or x["n_tools"] >= 3)
    ]
    if opt_complete_filter:
        # Strict optional-parameter completeness: reject calls that omit schema optional params
        xlam_pool = [x for x in xlam_pool if x["all_opt_filled"]]

    rng.shuffle(xlam_pool)
    rec_xlam = []
    used_xlam_ids = set()
    for item in xlam_pool:
        if len(rec_xlam) >= q_xlam_complex:
            break
        msgs = [{"role": "user", "content": item["query"]}]
        target = format_tool_calls_xml(item["answers"])
        src = "xlam_parallel" if item["n_calls"] >= 2 else "xlam_multi_cand"
        rec = make_record(tokenizer, msgs, item["tools"], target, source=src)
        if rec:
            rec["opt_slots"] = item["opt_slots"]
            rec["opt_filled"] = item["opt_filled"]
            rec_xlam.append(rec)
            used_xlam_ids.add(item["id"])

    # 2. ToolACE multi-turn steps
    mt_pool = list(pools["ace_multi_turn_steps"])
    if opt_complete_filter:
        # Keep all text termination steps; for call steps, reject lazy optional-omitting shortcuts
        mt_pool = [
            x
            for x in mt_pool
            if (x[3] == "toolace_multiturn_text")
            or (x[4] == 0)
            or (not x[6] and x[5] >= 0.5 * x[4])
        ]
    rng.shuffle(mt_pool)
    rec_mt = []
    for hist, tools, target, src, os_, of_, _ in mt_pool:
        if len(rec_mt) >= q_ace_mt:
            break
        rec = make_record(tokenizer, hist, tools, target, source=src, max_tokens=2048)
        if rec:
            rec["opt_slots"] = os_
            rec["opt_filled"] = of_
            rec_mt.append(rec)

    # 3. ToolACE single-call positives
    sc_pool = list(pools["ace_single_calls"])
    if opt_complete_filter:
        # Retain single calls that either have no optional params OR actively populate >=50% (and >=1) optional params
        sc_pool = [
            x
            for x in sc_pool
            if (x[4] == 0) or (not x[6] and x[5] >= 0.5 * x[4])
        ]
    rng.shuffle(sc_pool)
    rec_sc = []
    for hist, tools, target, src, os_, of_, _ in sc_pool:
        if len(rec_sc) >= q_ace_single:
            break
        rec = make_record(tokenizer, hist, tools, target, source=src)
        if rec:
            rec["opt_slots"] = os_
            rec["opt_filled"] = of_
            rec_sc.append(rec)

    # 4. ToolACE no-call negatives
    nocall_pool = list(pools["ace_no_calls"])
    rng.shuffle(nocall_pool)
    rec_nocall = []
    for hist, tools, target, src, _, _, _ in nocall_pool:
        if len(rec_nocall) >= q_ace_nocall:
            break
        rec = make_record(tokenizer, hist, tools, target, source=src)
        if rec:
            rec["opt_slots"] = 0
            rec["opt_filled"] = 0
            rec_nocall.append(rec)

    # 5. Hard-negative tool-swapped irrelevance from unused xLAM
    unused_xlam = [x for x in pools["xlam_all_parsed"] if x["id"] not in used_xlam_ids]
    rng.shuffle(unused_xlam)
    unique_tool_list = pools["unique_tool_list"]
    rec_hard_neg = []
    for item in unused_xlam:
        if len(rec_hard_neg) >= q_hard_neg:
            break
        orig_names = {t["name"] for t in item["tools"]}
        orig_words = set(normalize_text(item["query"]).split())
        k = rng.randint(2, 5)
        distractors = []
        tries = 0
        while len(distractors) < k and tries < 50:
            tries += 1
            cand = rng.choice(unique_tool_list)
            if cand["name"] in orig_names or any(d["name"] == cand["name"] for d in distractors):
                continue
            cand_words = set(normalize_text(cand["name"] + " " + cand["description"]).split())
            overlap = {w for w in (orig_words & cand_words) if len(w) >= 4}
            if len(overlap) == 0:
                distractors.append(cand)
        if len(distractors) < 2:
            continue
        refusal = rng.choice(REFUSAL_TEMPLATES)
        msgs = [{"role": "user", "content": item["query"]}]
        rec = make_record(tokenizer, msgs, distractors, refusal, source="xlam_hard_neg_irrelevance")
        if rec:
            rec["opt_slots"] = 0
            rec["opt_filled"] = 0
            rec_hard_neg.append(rec)

    all_recs = rec_xlam + rec_mt + rec_sc + rec_nocall + rec_hard_neg
    rng.shuffle(all_recs)
    assert len(all_recs) == total, f"[{name}] Expected {total}, got {len(all_recs)}"
    train_rows = all_recs[:TRAIN_SIZE]
    valid_rows = all_recs[TRAIN_SIZE:]

    tot_opt_slots = sum(r["opt_slots"] for r in train_rows)
    tot_opt_filled = sum(r["opt_filled"] for r in train_rows)
    stats = {
        "name": name,
        "neg_ratio": neg_ratio,
        "opt_complete_filter": opt_complete_filter,
        "train_count": len(train_rows),
        "valid_count": len(valid_rows),
        "source_breakdown_train": dict(Counter(r["source"] for r in train_rows)),
        "avg_tokens_train": round(sum(r["n_tokens"] for r in train_rows) / len(train_rows), 1),
        "train_opt_slots": tot_opt_slots,
        "train_opt_filled": tot_opt_filled,
        "train_opt_fill_rate": round(tot_opt_filled / max(1, tot_opt_slots), 4),
    }
    return train_rows, valid_rows, stats


def save_split(dir_path: Path, train_rows: list[dict], valid_rows: list[dict]):
    dir_path.mkdir(parents=True, exist_ok=True)
    for fname, rows in [("train.jsonl", train_rows), ("valid.jsonl", valid_rows)]:
        with (dir_path / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                out = {k: r[k] for k in ("prompt", "completion", "source", "n_tokens")}
                f.write(json.dumps(out, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["sft_neg0", "sft_neg5", "sft_neg10", "sft_neg15"],
        help="Variants to generate (e.g., sft_neg0 sft_neg5 sft_neg10 sft_neg15 sft_calibrated_neg5 sft_calibrated_neg10)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    tokenizer = AutoTokenizer.from_pretrained(str(root / MODEL_PATH))
    pools = load_pools(root)

    specs = {
        "sft_neg0": {"neg_ratio": 0.00, "opt_complete_filter": False},
        "sft_neg5": {"neg_ratio": 0.05, "opt_complete_filter": False},
        "sft_neg10": {"neg_ratio": 0.10, "opt_complete_filter": False},
        "sft_neg15": {"neg_ratio": 0.15, "opt_complete_filter": False},
        # Causal intervention variants (exact same positive-source mix + optional completeness curation)
        "sft_calibrated_neg5": {"neg_ratio": 0.05, "opt_complete_filter": True},
        "sft_calibrated_neg10": {"neg_ratio": 0.10, "opt_complete_filter": True},
        # Also optional xLAM-heavy calibrated variant (80% xLAM opt-complete + 10% ToolACE MT opt-complete + 10% neg)
        "sft_calibrated_xlam_neg10": {
            "neg_ratio": 0.10,
            "opt_complete_filter": True,
            "xlam_pos_share": 0.80,
            "ace_mt_pos_share": 0.20,
            "ace_single_pos_share": 0.00,
        },
    }

    stats_path = root / "data/sft_3_3_dataset_stats.json"
    all_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    all_stats["seed"] = SEED
    all_stats["bfcl_leakage_removed"] = {
        "xlam": pools["leaked_xlam"],
        "toolace": pools["leaked_ace"],
    }

    for v in args.variants:
        if v not in specs:
            raise ValueError(f"Unknown variant: {v}")
        tr, va, st = build_variant(tokenizer, pools, v, **specs[v])
        save_split(root / "data" / v, tr, va)
        all_stats[v] = st
        print(f"Built {v}: train_opt_fill_rate={st['train_opt_fill_rate']*100:.2f}%, avg_tok={st['avg_tokens_train']}, breakdown={st['source_breakdown_train']}")

    stats_path.write_text(json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved stats to {stats_path}")


if __name__ == "__main__":
    main()
