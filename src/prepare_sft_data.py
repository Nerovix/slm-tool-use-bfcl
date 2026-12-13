#!/usr/bin/env python3
"""Prepare public SFT datasets (SFT-Generic vs SFT-Targeted) strictly disjoint from BFCL v4."""

import ast
import json
import random
import re
from collections import Counter
from pathlib import Path

from bfcl_eval.utils import load_dataset_entry
from datasets import load_dataset
from transformers import AutoTokenizer

SEED = 42
MODEL_PATH = "models/Qwen3-1.7B-8bit"
TRAIN_SIZE = 3000
VALID_SIZE = 200

BFCL_ALL_EVAL_CATS = [
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
    "live_relevance",
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]

TYPE_MAP = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "float",
    "number": "float",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "dict",
    "object": "dict",
}

REFUSAL_TEMPLATES = [
    "I cannot fulfill this request with the available tools because none of the provided functions match what you are asking for.",
    "None of the available functions can handle this request. Please provide an appropriate tool or clarify if you would like a general text response instead.",
    "The provided tools do not include functionality for this task, so I cannot make a tool call to complete it.",
    "I don't have access to a suitable tool for this request among the available functions.",
    "This request cannot be completed using the currently available functions, as none of them support the required operation.",
]


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def load_bfcl_forbidden_queries() -> set[str]:
    forbidden = set()
    for cat in BFCL_ALL_EVAL_CATS:
        entries = load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)
        for e in entries:
            for turn in e.get("question", []):
                for m in turn:
                    if m.get("role") == "user" and isinstance(m.get("content"), str):
                        n = normalize_text(m["content"])
                        if len(n) >= 12:
                            forbidden.add(n)
    return forbidden


def normalize_xlam_tool(raw_tool: dict) -> dict:
    """Convert xLAM flat parameter dict into standard BFCL/OpenAI JSON Schema tool dict."""
    raw_params = raw_tool.get("parameters", {})
    properties = {}
    required = []
    if isinstance(raw_params, dict):
        if "properties" in raw_params and isinstance(raw_params["properties"], dict):
            return raw_tool
        for pname, pinfo in raw_params.items():
            if not isinstance(pinfo, dict):
                continue
            raw_t = str(pinfo.get("type", "string")).lower()
            is_opt = ("optional" in raw_t) or ("default" in pinfo)
            base_t = raw_t.split(",")[0].strip().split("[")[0].strip()
            mapped_t = TYPE_MAP.get(base_t, "string")
            prop = {
                "type": mapped_t,
                "description": str(pinfo.get("description", "")),
            }
            if "default" in pinfo:
                prop["default"] = pinfo["default"]
            properties[pname] = prop
            if not is_opt:
                required.append(pname)
    return {
        "name": str(raw_tool.get("name", "")),
        "description": str(raw_tool.get("description", "")),
        "parameters": {
            "type": "dict",
            "properties": properties,
            "required": required,
        },
    }


def format_tool_calls_xml(calls: list[dict]) -> str:
    blocks = []
    for c in calls:
        payload = {"name": c["name"], "arguments": c["arguments"]}
        blocks.append(f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks)


def verify_xlam_calls_against_tools(calls: list[dict], tools: list[dict]) -> bool:
    """Strict schema verification: every called function exists and every argument key is declared."""
    tool_map = {t["name"]: t for t in tools}
    if not calls:
        return False
    for c in calls:
        name = c.get("name")
        args = c.get("arguments")
        if name not in tool_map or not isinstance(args, dict):
            return False
        props = tool_map[name].get("parameters", {}).get("properties", {})
        for k, v in args.items():
            if k not in props:
                return False
            expected = props[k].get("type", "string")
            if expected == "integer" and not (isinstance(v, int) and not isinstance(v, bool)):
                return False
            if expected == "boolean" and not isinstance(v, bool):
                return False
            if expected == "array" and not isinstance(v, list):
                return False
            if expected == "dict" and not isinstance(v, dict):
                return False
    return True


def parse_toolace_system_tools(system_str: str) -> list[dict] | None:
    marker = "Here is a list of functions in JSON format that you can invoke:\n"
    idx = system_str.find(marker)
    if idx == -1:
        return None
    rest = system_str[idx + len(marker) :].strip()
    # Find the JSON array [...] using JSONDecoder.raw_decode
    start = rest.find("[")
    if start == -1:
        return None
    try:
        decoder = json.JSONDecoder()
        tools, _ = decoder.raw_decode(rest, start)
        if not isinstance(tools, list) or not tools:
            return None
        cleaned = []
        for t in tools:
            if isinstance(t, dict) and "name" in t:
                cleaned.append(
                    {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "dict", "properties": {}, "required": []}),
                    }
                )
        return cleaned if cleaned else None
    except Exception:
        return None


def parse_toolace_call_string(val: str, tool_names: list[str]) -> list[dict] | None:
    """Parse ToolACE '[Func Name(a=1, b="x"), ...]' into [{'name': ..., 'arguments': {...}}]."""
    s = val.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    # Replace known tool names (which may contain spaces/hyphens/dots) with safe placeholders
    sorted_names = sorted(set(tool_names), key=len, reverse=True)
    placeholder_to_name = {}
    rewritten = s
    for idx, tname in enumerate(sorted_names):
        if tname in rewritten:
            ph = f"__TOOL_{idx}__"
            # Only replace when followed by '('
            pattern = re.escape(tname) + r"(?=\s*\()"
            new_rewritten, count = re.subn(pattern, ph, rewritten)
            if count > 0:
                placeholder_to_name[ph] = tname
                rewritten = new_rewritten
    if not placeholder_to_name:
        return None
    try:
        tree = ast.parse(rewritten, mode="eval")
        if not isinstance(tree.body, ast.List):
            return None
        calls = []
        for elt in tree.body.elts:
            if not isinstance(elt, ast.Call) or not isinstance(elt.func, ast.Name):
                return None
            ph = elt.func.id
            if ph not in placeholder_to_name:
                return None
            if elt.args:
                return None
            args_dict = {}
            for kw in elt.keywords:
                if kw.arg is None:
                    return None
                args_dict[kw.arg] = ast.literal_eval(kw.value)
            calls.append({"name": placeholder_to_name[ph], "arguments": args_dict})
        return calls if calls else None
    except Exception:
        return None


def make_record(tokenizer, messages: list[dict], tools: list[dict], target_completion: str, source: str, max_tokens: int = 2048) -> dict | None:
    """Render exact Qwen3 non-thinking prompt + completion and check length."""
    prompt = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    completion = target_completion.strip() + "<|im_end|>\n"
    n_prompt = len(tokenizer.encode(prompt))
    n_comp = len(tokenizer.encode(completion))
    if n_prompt + n_comp > max_tokens or n_comp < 3:
        return None
    return {
        "prompt": prompt,
        "completion": completion,
        "source": source,
        "n_tokens": n_prompt + n_comp,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    tokenizer = AutoTokenizer.from_pretrained(str(root / MODEL_PATH))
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
        xlam_all_parsed.append(
            {
                "id": item["id"],
                "query": q,
                "tools": tools,
                "answers": answers,
                "n_tools": len(tools),
                "n_calls": len(answers),
                "schema_valid": verify_xlam_calls_against_tools(answers, tools),
            }
        )
    print(f"xLAM parsed: {len(xlam_all_parsed)} (removed {leaked_xlam} BFCL overlaps)")

    # 2. Load ToolACE
    ds_ace = load_dataset("Team-ACE/ToolACE", split="train")
    ace_single_calls = []
    ace_multi_turn_steps = []
    ace_no_calls = []
    leaked_ace = 0

    for idx, row in enumerate(ds_ace):
        tools = parse_toolace_system_tools(row["system"])
        if not tools:
            continue
        tool_names = [t["name"] for t in tools]
        convs = row["conversations"]
        # Check leakage across all user turns
        if any(normalize_text(m["value"]) in forbidden_queries for m in convs if m["from"] == "user"):
            leaked_ace += 1
            continue

        has_tool_role = any(m["from"] == "tool" for m in convs)
        # Walk conversation and convert each turn cleanly into Qwen3 messages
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
                    target = format_tool_calls_xml(parsed_calls)
                    step_records.append((list(history), target, "call"))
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
                    # Ensure it's not a malformed call attempt
                    if val.startswith("[") and "(" in val and val.endswith("]"):
                        valid_conv = False
                        break
                    step_records.append((list(history), val, "text"))
                    history.append({"role": "assistant", "content": val})
            else:
                valid_conv = False
                break

        if not valid_conv or not step_records:
            continue

        if has_tool_role and any_call_in_conv:
            # Multi-turn trajectory with real tool responses!
            for hist, target, kind in step_records:
                ace_multi_turn_steps.append((hist, tools, target, f"toolace_multiturn_{kind}"))
        elif not any_call_in_conv:
            # No-call / irrelevance / missing-param / clarification with tools provided!
            hist, target, _ = step_records[0]
            if len(target) <= 600:
                ace_no_calls.append((hist, tools, target, "toolace_nocall"))
        else:
            # Single-turn call
            hist, target, kind = step_records[0]
            if kind == "call":
                ace_single_calls.append((hist, tools, target, "toolace_single_call"))

    print(
        f"ToolACE parsed (removed {leaked_ace} BFCL overlaps): "
        f"multi_turn_steps={len(ace_multi_turn_steps)}, single_calls={len(ace_single_calls)}, no_calls={len(ace_no_calls)}"
    )

    # ===== Build ARM 1: SFT-Generic (3000 train + 200 valid uniform random from xLAM) =====
    rng_gen = random.Random(SEED)
    xlam_shuffled = list(xlam_all_parsed)
    rng_gen.shuffle(xlam_shuffled)

    generic_records = []
    for item in xlam_shuffled:
        if len(generic_records) >= TRAIN_SIZE + VALID_SIZE:
            break
        msgs = [{"role": "user", "content": item["query"]}]
        target = format_tool_calls_xml(item["answers"])
        rec = make_record(tokenizer, msgs, item["tools"], target, source="xlam_generic")
        if rec:
            generic_records.append(rec)

    assert len(generic_records) == TRAIN_SIZE + VALID_SIZE
    generic_train = generic_records[:TRAIN_SIZE]
    generic_valid = generic_records[TRAIN_SIZE:]

    # ===== Build ARM 2: SFT-Targeted (3000 train + 200 valid diagnostic-driven mixture) =====
    rng_tgt = random.Random(SEED + 100)
    total_tgt = TRAIN_SIZE + VALID_SIZE  # 3200
    # Quotas (total 3200):
    # - 1280 (40%): Schema-verified parallel & multi-candidate xLAM
    # -  640 (20%): ToolACE multi-turn execution & tool-response chaining steps
    # -  400 (12.5%): ToolACE natural no-call / irrelevance / missing-param
    # -  400 (12.5%): Hard-negative tool-swapped irrelevance from xLAM
    # -  480 (15%): Diverse real-world single-call from ToolACE
    q_xlam_complex = 1280
    q_ace_mt = 640
    q_ace_nocall = 400
    q_hard_neg = 400
    q_ace_single = 480

    # 2a. Schema-verified complex xLAM (parallel or >=3 candidate tools)
    xlam_complex_pool = [
        x for x in xlam_all_parsed
        if x["schema_valid"] and (x["n_calls"] >= 2 or x["n_tools"] >= 3)
    ]
    rng_tgt.shuffle(xlam_complex_pool)
    tgt_xlam_complex = []
    used_xlam_ids = set()
    for item in xlam_complex_pool:
        if len(tgt_xlam_complex) >= q_xlam_complex:
            break
        msgs = [{"role": "user", "content": item["query"]}]
        target = format_tool_calls_xml(item["answers"])
        src = "xlam_parallel" if item["n_calls"] >= 2 else "xlam_multi_cand"
        rec = make_record(tokenizer, msgs, item["tools"], target, source=src)
        if rec:
            tgt_xlam_complex.append(rec)
            used_xlam_ids.add(item["id"])

    # 2b. ToolACE multi-turn steps
    rng_tgt.shuffle(ace_multi_turn_steps)
    tgt_ace_mt = []
    for hist, tools, target, src in ace_multi_turn_steps:
        if len(tgt_ace_mt) >= q_ace_mt:
            break
        rec = make_record(tokenizer, hist, tools, target, source=src, max_tokens=2048)
        if rec:
            tgt_ace_mt.append(rec)

    # 2c. ToolACE no-call / irrelevance / missing-param
    rng_tgt.shuffle(ace_no_calls)
    tgt_ace_nocall = []
    for hist, tools, target, src in ace_no_calls:
        if len(tgt_ace_nocall) >= q_ace_nocall:
            break
        rec = make_record(tokenizer, hist, tools, target, source=src)
        if rec:
            tgt_ace_nocall.append(rec)

    # 2d. Hard-negative tool-swapped irrelevance from unused xLAM queries
    # Pick queries whose original tool names do NOT overlap with 2-5 randomly sampled distractor tools
    unused_xlam = [x for x in xlam_all_parsed if x["id"] not in used_xlam_ids]
    rng_tgt.shuffle(unused_xlam)
    # Deduplicate tool pool by name
    unique_tools_by_name = {}
    for t in xlam_pool_tools:
        if t["name"] not in unique_tools_by_name:
            unique_tools_by_name[t["name"]] = t
    unique_tool_list = list(unique_tools_by_name.values())

    tgt_hard_neg = []
    for item in unused_xlam:
        if len(tgt_hard_neg) >= q_hard_neg:
            break
        orig_names = {t["name"] for t in item["tools"]}
        orig_words = set(normalize_text(item["query"]).split())
        k = rng_tgt.randint(2, 5)
        distractors = []
        tries = 0
        while len(distractors) < k and tries < 50:
            tries += 1
            cand = rng_tgt.choice(unique_tool_list)
            if cand["name"] in orig_names or any(d["name"] == cand["name"] for d in distractors):
                continue
            cand_words = set(normalize_text(cand["name"] + " " + cand["description"]).split())
            # Ensure low lexical overlap so it's genuinely irrelevant
            overlap = {w for w in (orig_words & cand_words) if len(w) >= 4}
            if len(overlap) == 0:
                distractors.append(cand)
        if len(distractors) < 2:
            continue
        refusal = rng_tgt.choice(REFUSAL_TEMPLATES)
        msgs = [{"role": "user", "content": item["query"]}]
        rec = make_record(tokenizer, msgs, distractors, refusal, source="xlam_hard_neg_irrelevance")
        if rec:
            tgt_hard_neg.append(rec)

    # 2e. Diverse real-world single-call from ToolACE
    rng_tgt.shuffle(ace_single_calls)
    tgt_ace_single = []
    for hist, tools, target, src in ace_single_calls:
        if len(tgt_ace_single) >= q_ace_single:
            break
        rec = make_record(tokenizer, hist, tools, target, source=src)
        if rec:
            tgt_ace_single.append(rec)

    targeted_all = tgt_xlam_complex + tgt_ace_mt + tgt_ace_nocall + tgt_hard_neg + tgt_ace_single
    rng_tgt.shuffle(targeted_all)
    assert len(targeted_all) >= TRAIN_SIZE + VALID_SIZE, f"Got only {len(targeted_all)}"
    targeted_train = targeted_all[:TRAIN_SIZE]
    targeted_valid = targeted_all[TRAIN_SIZE : TRAIN_SIZE + VALID_SIZE]

    def save_split(dir_path: Path, train_rows: list[dict], valid_rows: list[dict]):
        dir_path.mkdir(parents=True, exist_ok=True)
        for fname, rows in [("train.jsonl", train_rows), ("valid.jsonl", valid_rows)]:
            with (dir_path / fname).open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    save_split(root / "data/sft_generic", generic_train, generic_valid)
    save_split(root / "data/sft_targeted", targeted_train, targeted_valid)

    stats = {
        "seed": SEED,
        "bfcl_leakage_removed": {"xlam": leaked_xlam, "toolace": leaked_ace},
        "sft_generic": {
            "train_count": len(generic_train),
            "valid_count": len(generic_valid),
            "source_breakdown_train": dict(Counter(r["source"] for r in generic_train)),
            "avg_tokens_train": round(sum(r["n_tokens"] for r in generic_train) / len(generic_train), 1),
        },
        "sft_targeted": {
            "train_count": len(targeted_train),
            "valid_count": len(targeted_valid),
            "source_breakdown_train": dict(Counter(r["source"] for r in targeted_train)),
            "avg_tokens_train": round(sum(r["n_tokens"] for r in targeted_train) / len(targeted_train), 1),
        },
    }
    (root / "data/sft_dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== SFT Dataset Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
