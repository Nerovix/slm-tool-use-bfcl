#!/usr/bin/env python3
"""Transparent case-by-case semantic audit of ALL BFCL v4 live_simple failures (n=100 per model).

Every audited non-semantic failure is documented with its exact test ID, model output, GT,
and rationale so that Raw BFCL Accuracy vs Audited Semantic Accuracy is 100% verifiable.
"""

import json
from collections import Counter
from pathlib import Path

OFFICIAL_MODEL_DIR_NAME = "Qwen_Qwen3-1.7B-FC"

# Documented benchmark bugs / schema contradictions (only triggered when the specific bug is the SOLE error)
SCHEMA_OR_GT_BUG_NOTES = {
    "live_simple_42-17-2": "GT annotation bug: Korean query explicitly asks for '제습 모드' (dehumidify = AIR_DRY), but BFCL GT wrongly expects ['','COOL'].",
    "live_simple_184-109-0": "Inconsistent GT annotation: same Bangkok cleaning query as live_simple_183-108-0 (which accepts 'Bangkok'), yet 184-109-0 rejects district_name='Bangkok'.",
    "cmd_controller_unit_bug": "BFCL community schema contradiction: cmd_controller.execute defines unit enum=['seconds','milliseconds'] with default='N/A' (not in enum), and fails models that obey the enum even when 'command' is exact.",
}

# Documented rigid string-matching false negatives (semantically valid & query-faithful)
RIGID_STRING_FN_IDS = {
    "live_simple_13-3-9": "Mixed-script city/country ('上海, China' or '上海, CN') vs GT ['Shanghai, China', '上海,中国'].",
    "live_simple_26-6-0": "Model preserved user's exact zip code '94704' in address; GT omitted zip code.",
    "live_simple_79-40-0": "City name 'San Diego' without state suffix ', CA' when state was not explicitly mandated.",
    "live_simple_138-91-0": "ISO-8601 '2023-11-01T16:00:00Z' vs '2023-11-01T16:00:00' for Europe/London in Nov (GMT == UTC+0).",
    "live_simple_164-97-0": "Span granularity: 'The image contains the Coca-Cola logo' vs 'Coca-Cola logo'.",
    "live_simple_223-117-15": "User literally wrote 'Imaginative fiction genre'; GT only accepted synonym 'Fantasy'.",
    "live_simple_239-125-2": "Valid Spotify query syntax 'track:Shape of You' rejected because GT requires unmentioned 'artist:Ed Sheeran' or bare title.",
}


def classify_failure(r: dict) -> tuple[str, str]:
    cid = r["id"]
    et = str(r.get("error_type", ""))
    errs = r.get("error", [])
    err_str = " ".join(str(x) for x in errs) if isinstance(errs, list) else str(errs)
    decoded = r.get("model_result_decoded")

    # 1. Check benchmark/schema bugs (only if THAT bug is the exact reported error!)
    if cid == "live_simple_42-17-2" and "airConJobMode" in err_str and "AIR_DRY" in err_str:
        return "FN_SCHEMA_OR_GT_BUG", SCHEMA_OR_GT_BUG_NOTES[cid]
    if cid == "live_simple_184-109-0" and "district_name" in err_str and "Bangkok" in err_str:
        return "FN_SCHEMA_OR_GT_BUG", SCHEMA_OR_GT_BUG_NOTES[cid]
    if "Invalid value for parameter 'unit': 'seconds'" in err_str and "Expected one of ['', 'N/A']" in err_str:
        return "FN_SCHEMA_OR_GT_BUG", SCHEMA_OR_GT_BUG_NOTES["cmd_controller_unit_bug"]

    # 2. Check rigid string-matching false negatives
    if cid in RIGID_STRING_FN_IDS and et == "value_error:string":
        if cid == "live_simple_239-125-2":
            # Only 'track:Shape of You' is valid Spotify syntax; 'Song Name: Shape of You' is non-standard
            if "'track:Shape of You'" in err_str:
                return "FN_RIGID_STRING_MATCH", RIGID_STRING_FN_IDS[cid]
        else:
            return "FN_RIGID_STRING_MATCH", RIGID_STRING_FN_IDS[cid]

    # 3. True semantic failures, sub-categorized
    if (isinstance(decoded, list) and len(decoded) == 0) or "decoder_failed" in et:
        return "TRUE_OVER_REFUSAL_OR_PARSE", err_str[:120]
    if "missing_optional" in et or "missing_required" in et:
        return "TRUE_MISSING_PARAM", err_str[:120]
    return "TRUE_SEMANTIC_VALUE_OR_TOOL", err_str[:120]


def main():
    root = Path(__file__).resolve().parent.parent
    runs = [
        "baseline_nothink",
        "sft_generic_nothink",
        "sft_neg0_nothink",
        "sft_neg10_nothink",
        "sft_calibrated_neg10_nothink",
        "sft_targeted_nothink",
    ]

    summary = {"category": "live_simple", "n_samples": 100, "runs": {}, "detailed_cases": {}}
    print(f"{'Model':30s} | {'Raw Acc':>7s} | {'Fails':>5s} | {'Bug/Schema':>10s} | {'RigidStr':>8s} | {'Total FN':>8s} | {'FN% of Fail':>11s} | {'Audited Acc':>11s}")
    print("-" * 108)

    for run in runs:
        p = root / "results" / run / "score" / OFFICIAL_MODEL_DIR_NAME / "live" / "BFCL_v4_live_simple_score.json"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        header = rows[0]
        failures = rows[1:]
        counts = Counter()
        cases = []
        for f in failures:
            cat_label, reason = classify_failure(f)
            counts[cat_label] += 1
            cases.append(
                {
                    "id": f["id"],
                    "bfcl_error_type": f.get("error_type"),
                    "audit_class": cat_label,
                    "reason": reason,
                }
            )
        n_fail = len(failures)
        n_bug = counts["FN_SCHEMA_OR_GT_BUG"]
        n_rigid = counts["FN_RIGID_STRING_MATCH"]
        n_fn = n_bug + n_rigid
        n_true = n_fail - n_fn
        raw_acc = (100 - n_fail) / 100.0
        audited_acc = (100 - n_true) / 100.0
        fn_share = n_fn / max(1, n_fail)

        summary["runs"][run] = {
            "raw_accuracy": round(raw_acc, 4),
            "audited_semantic_accuracy": round(audited_acc, 4),
            "accuracy_delta_from_audit": round(audited_acc - raw_acc, 4),
            "total_bfcl_failures": n_fail,
            "false_negatives_total": n_fn,
            "false_negative_share_of_failures": round(fn_share, 4),
            "breakdown": dict(counts),
        }
        summary["detailed_cases"][run] = cases
        print(
            f"{run:30s} | {raw_acc*100:6.2f}% | {n_fail:5d} | {n_bug:10d} | {n_rigid:8d} | {n_fn:8d} | {fn_share*100:10.1f}% | {audited_acc*100:10.2f}%"
        )

    out_path = root / "results/summary/bfcl_live_simple_audit_3_3.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved audit report to {out_path}")


if __name__ == "__main__":
    main()
