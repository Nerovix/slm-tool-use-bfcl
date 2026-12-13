#!/usr/bin/env python3
"""Generate deterministic, reproducible BFCL v4 evaluation manifests."""

import json
import random
from pathlib import Path

from bfcl_eval.utils import load_dataset_entry

SEED = 42

# None means full category (no subsampling).
MAIN_SCOPE_LIMITS: dict[str, int | None] = {
    # Non-Live: FULL (1,390 samples total)
    "simple_python": None,
    "simple_java": None,
    "simple_javascript": None,
    "multiple": None,
    "parallel": None,
    "parallel_multiple": None,
    "irrelevance": None,
    # Live: small categories full, large categories stratified fixed-seed subset (396 samples)
    "live_simple": 100,
    "live_multiple": 120,
    "live_parallel": None,
    "live_parallel_multiple": None,
    "live_irrelevance": 120,
    "live_relevance": None,
    # Multi-Turn: stratified fixed-seed subset (100 samples across 4 categories)
    "multi_turn_base": 25,
    "multi_turn_miss_func": 25,
    "multi_turn_miss_param": 25,
    "multi_turn_long_context": 25,
}

# Representative subset (strictly nested inside MAIN_SCOPE) for Thinking vs Non-Thinking comparison
THINK_SUBSET_LIMITS: dict[str, int | None] = {
    "simple_python": 40,
    "multiple": 40,
    "parallel": 40,
    "parallel_multiple": 40,
    "irrelevance": 40,
    "live_simple": 30,
    "live_multiple": 40,
    "live_irrelevance": 40,
    "live_relevance": None,  # 16 (full)
}


def build_scope(limits: dict[str, int | None], seed: int, parent_ids: dict[str, list[str]] | None = None) -> dict:
    scope_info = {}
    total = 0
    for cat, limit in limits.items():
        entries = load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)
        all_ids = [e["id"] for e in entries]
        pool = parent_ids[cat] if (parent_ids and cat in parent_ids) else all_ids

        if limit is None or limit >= len(pool):
            chosen = list(pool)
            is_full = len(chosen) == len(all_ids)
        else:
            # Deterministic per-category RNG seeded by (seed, category name)
            rng = random.Random(f"{seed}:{cat}")
            chosen_set = set(rng.sample(pool, limit))
            # Preserve canonical dataset order
            chosen = [cid for cid in pool if cid in chosen_set]
            is_full = False

        scope_info[cat] = {
            "total_official": len(all_ids),
            "selected_count": len(chosen),
            "is_full": is_full,
            "sampling_rule": "full" if is_full else f"random.Random('{seed}:{cat}').sample(pool, {limit})",
            "ids": chosen,
        }
        total += len(chosen)
    return {"total_selected": total, "categories": scope_info}


def main():
    root = Path(__file__).resolve().parent.parent
    out_path = root / "configs" / "eval_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    main_scope = build_scope(MAIN_SCOPE_LIMITS, SEED)
    main_ids = {cat: info["ids"] for cat, info in main_scope["categories"].items()}
    think_scope = build_scope(THINK_SUBSET_LIMITS, SEED, parent_ids=main_ids)

    manifest = {
        "benchmark": "BFCL v4",
        "bfcl_eval_version": "2026.3.23",
        "seed": SEED,
        "scopes": {
            "main": main_scope,
            "think_subset": think_scope,
        },
    }

    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote manifest to {out_path}")
    for sname, sdata in manifest["scopes"].items():
        print(f"\n=== Scope: {sname} (total={sdata['total_selected']}) ===")
        for cat, info in sdata["categories"].items():
            tag = "FULL" if info["is_full"] else f"SUBSET ({info['selected_count']}/{info['total_official']})"
            print(f"  {cat:28s}: {info['selected_count']:4d}  [{tag}]")


if __name__ == "__main__":
    main()
