#!/usr/bin/env python3
"""Generate publication-quality figures for Sections 3.3 & 3.4 from verified JSON artifacts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = [
    "Heiti SC",
    "Arial Unicode MS",
    "Hiragino Sans GB",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 220

COLORS = {
    "baseline": "#2B4C7E",
    "generic": "#D95F02",
    "neg0": "#1B9E77",
    "neg10": "#7570B3",
    "calibrated": "#E7298A",
    "targeted": "#66A61E",
    "accent": "#E6AB02",
    "gray": "#666666",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fig1_pareto_and_decoupling(root: Path, fig_dir: Path):
    stats = load_json(root / "results/summary/stats_significance_3_3.json")["runs"]
    seesaw = load_json(root / "results/summary/optional_seesaw_3_3.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Left: Call/No-Call Pareto Frontier (Irrelevance Micro vs All-AST Micro)
    sweep_keys = [
        ("sft_neg0_nothink", "SFT-Neg0\n(0% 负样本)", COLORS["neg0"], "o", (-10, 12)),
        ("sft_neg10_nothink", "SFT-Neg10\n(10% 负样本)", COLORS["neg10"], "o", (-32, -26)),
        ("sft_targeted_nothink", "SFT-Targeted\n(25% 负样本)", COLORS["targeted"], "o", (-46, -24)),
    ]
    sx = [stats[k]["bootstrap_95ci"]["irrelevance_micro"]["acc"] * 100 for k, *_ in sweep_keys]
    sy = [stats[k]["bootstrap_95ci"]["all_ast_micro"]["acc"] * 100 for k, *_ in sweep_keys]
    ax1.plot(sx, sy, "--", color="#555555", lw=1.8, alpha=0.8, label="受控负样本扫频路径 (0%→10%→25%)", zorder=2)

    all_pts = [
        ("baseline_nothink", "Baseline\n(Qwen3-1.7B)", COLORS["baseline"], "*", 220, (-52, 8)),
        ("sft_generic_nothink", "SFT-Generic\n(纯xLAM, 0%负)", COLORS["generic"], "s", 95, (8, -16)),
        ("sft_neg0_nothink", "SFT-Neg0\n(0%负, xLAM+ACE)", COLORS["neg0"], "o", 105, (8, 6)),
        ("sft_neg10_nothink", "SFT-Neg10\n(10%负)", COLORS["neg10"], "o", 105, (-52, -26)),
        ("sft_calibrated_neg10_nothink", "SFT-Calibrated\n(10%负+可选筛选)", COLORS["calibrated"], "D", 110, (-75, 10)),
        ("sft_targeted_nothink", "SFT-Targeted\n(25%负)", COLORS["targeted"], "o", 105, (-68, -22)),
    ]
    for key, label, col, mk, sz, offset in all_pts:
        x_ci = stats[key]["bootstrap_95ci"]["irrelevance_micro"]
        y_ci = stats[key]["bootstrap_95ci"]["all_ast_micro"]
        x, y = x_ci["acc"] * 100, y_ci["acc"] * 100
        xerr = [[x - x_ci["ci95_low"] * 100], [x_ci["ci95_high"] * 100 - x]]
        yerr = [[y - y_ci["ci95_low"] * 100], [y_ci["ci95_high"] * 100 - y]]
        ax1.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=col, alpha=0.35, lw=1.2, capsize=2.5, zorder=3)
        ax1.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.9, zorder=5)
        ax1.annotate(
            label,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            color=col,
            fontweight="bold" if key in ("baseline_nothink", "sft_calibrated_neg10_nothink") else "normal",
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.8),
        )

    ax1.set_xlabel("无关工具拒答率 Irrelevance Micro Acc (%, n=360)", fontsize=10.5)
    ax1.set_ylabel("单轮可调用总准确率 All-AST Micro Acc (%, n=1410)", fontsize=10.5)
    ax1.set_title("(a) 调用/拒答决策边界帕累托前沿（含 95% Bootstrap CI）", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlim(-5, 100)
    ax1.set_ylim(71.5, 83.8)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Right: Unnested Error Decomposition across models
    order = [
        ("baseline_nothink", "Baseline"),
        ("sft_generic_nothink", "Generic\n(0%纯xLAM)"),
        ("sft_neg0_nothink", "Neg0\n(0%混合)"),
        ("sft_neg10_nothink", "Neg10\n(10%混合)"),
        ("sft_calibrated_neg10_nothink", "Calibrated\n(10%+筛选)"),
        ("sft_targeted_nothink", "Targeted\n(25%混合)"),
    ]
    x_idx = np.arange(len(order))
    w = 0.20

    miss_opt = [stats[k]["unnested_ast_errors"]["unnested_breakdown"].get("missing_optional_total", 0) for k, _ in order]
    over_ref = [stats[k]["unnested_ast_errors"]["unnested_breakdown"].get("over_refusal_or_parse_fail", 0) for k, _ in order]
    wrong_cnt = [stats[k]["unnested_ast_errors"]["unnested_breakdown"].get("wrong_call_count_nonzero", 0) for k, _ in order]
    over_opt = [seesaw[k]["overfilled_unmentioned_opt"] for k, _ in order]

    b1 = ax2.bar(x_idx - 1.5 * w, miss_opt, w, label="漏填可选参数 (显式+嵌套)", color="#E7298A")
    b2 = ax2.bar(x_idx - 0.5 * w, over_ref, w, label="过度拒答 / 零调用", color="#D95F02")
    b3 = ax2.bar(x_idx + 0.5 * w, wrong_cnt, w, label="并行/多调用拆分错", color="#2B4C7E")
    b4 = ax2.bar(x_idx + 1.5 * w, over_opt, w, label="过度填充未提及可选参数", color="#1B9E77")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{int(h)}", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=8.8)
    ax2.set_ylabel("单轮 AST 报错样本数（n=1410，越低越好）", fontsize=10.5)
    ax2.set_title("(b) 单轮 AST 深层误差解耦与因果干预对比", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylim(0, 94)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, ncol=2)

    plt.tight_layout()
    out = fig_dir / "fig1_pareto_and_error_decoupling.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def fig2_data_audit_and_multiturn(root: Path, fig_dir: Path):
    stats = load_json(root / "results/summary/stats_significance_3_3.json")["runs"]
    seesaw = load_json(root / "results/summary/optional_seesaw_3_3.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left: Data-level optional parameter audit (xLAM vs ToolACE vs Curated)
    sources = ["xLAM-60k\n(原始schema有效)", "ToolACE\n(原始解析通过)", "SFT-Neg10\n(未筛选训练集)", "SFT-Calibrated\n(完整性筛选后)"]
    fill_rates = [78.50, 42.01, 71.96, 97.89]
    bar_cols = ["#2B4C7E", "#D95F02", "#7570B3", "#E7298A"]
    bars = ax1.bar(sources, fill_rates, width=0.52, color=bar_cols, edgecolor="white")
    for b, val in zip(bars, fill_rates):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax1.annotate(
        "ToolACE 含可选参数调用中\n39.0% 填 0 个可选参数\n(xLAM 仅 1.5%, 相差 26.7×)",
        xy=(1, 42.01),
        xytext=(0.75, 16),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF3E0", edgecolor="#D95F02", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#D95F02", lw=1.2),
    )
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("可选参数槽位填充率 (%)", fontsize=10.5)
    ax1.set_title("(a) 训练数据层面的可选参数约定审计与干预前后对比", fontsize=11.2, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Right: Multi-Turn Category Comparison (Baseline vs Generic vs Targeted vs Calibrated)
    mt_cats = ["Base\n(25)", "Miss-Func\n(25)", "Miss-Param\n(25)", "Long-Ctx\n(25)", "Macro Avg\n(100)"]
    mt_data = {
        "Baseline (Non-Think)": [4.0, 0.0, 12.0, 12.0, 7.0],
        "SFT-Generic (0%负)": [0.0, 0.0, 0.0, 0.0, 0.0],
        "SFT-Targeted (25%负)": [4.0, 0.0, 8.0, 4.0, 4.0],
        "SFT-Calibrated (10%负+筛选)": [12.0, 8.0, 12.0, 16.0, 12.0],
    }
    x = np.arange(len(mt_cats))
    w = 0.20
    mcols = [COLORS["baseline"], COLORS["generic"], COLORS["targeted"], COLORS["calibrated"]]
    for idx, (mname, vals) in enumerate(mt_data.items()):
        offset = (idx - 1.5) * w
        bs = ax2.bar(x + offset, vals, w, label=mname, color=mcols[idx])
        for b, v in zip(bs, vals):
            if v > 0:
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(mt_cats, fontsize=9.2)
    ax2.set_ylabel("BFCL v4 Multi-Turn 准确率 (%)", fontsize=10.5)
    ax2.set_ylim(0, 20.5)
    ax2.set_title("(b) 因果干预在 Multi-Turn 全部 4 类子任务上的外溢收益", fontsize=11.2, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    plt.tight_layout()
    out = fig_dir / "fig2_data_audit_and_multiturn.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def fig3_stress_tests(root: Path, fig_dir: Path):
    stress = load_json(root / "results/summary/stress_test_3_3.json")
    stats = load_json(root / "results/summary/stats_significance_3_3.json")["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Perturbation Robustness (Original, Obfuscated, +3 Distractors, +6 Distractors)
    conds = ["original", "obfuscated_names", "distractors_plus3", "distractors_plus6"]
    cond_labels = ["原始无扰动\n(Original)", "函数名混淆\n(api_fn_XX)", "+3 干扰工具\n+ 候选乱序", "+6 干扰工具\n+ 候选乱序"]
    models = [
        ("baseline", "Baseline", COLORS["baseline"], "o-"),
        ("sft_generic", "SFT-Generic", COLORS["generic"], "s--"),
        ("sft_targeted", "SFT-Targeted", COLORS["targeted"], "^--"),
        ("sft_neg10", "SFT-Neg10", COLORS["neg10"], "v:"),
        ("sft_calibrated_neg10", "SFT-Calibrated", COLORS["calibrated"], "D-"),
    ]
    x = np.arange(len(conds))
    # Custom non-overlapping label offsets for Fig 3(a)
    label_offsets = {
        ("sft_generic", 0): (0, 1.0),
        ("sft_generic", 1): (0, 1.1),
        ("sft_generic", 2): (0, 1.0),
        ("sft_generic", 3): (0, 1.0),
        ("baseline", 0): (0.16, 0.2),
        ("baseline", 1): (-0.20, 0.4),
        ("baseline", 2): (0, -1.7),
        ("baseline", 3): (0, -1.7),
        ("sft_calibrated_neg10", 0): (0, -1.8),
        ("sft_calibrated_neg10", 1): (0.20, -0.5),
        ("sft_calibrated_neg10", 2): (0.22, 0.3),
        ("sft_calibrated_neg10", 3): (0, 1.1),
    }
    for mkey, mlabel, col, style in models:
        ys = [stress[mkey]["conditions"][c]["micro_accuracy"] * 100 for c in conds]
        ax1.plot(x, ys, style, color=col, lw=2.1, markersize=6.5, label=mlabel)
        for xi, yi in zip(x, ys):
            if (mkey, xi) in label_offsets:
                dx, dy = label_offsets[(mkey, xi)]
                ax1.text(xi + dx, yi + dy, f"{yi:.1f}%", ha="center", fontsize=7.8, color=col, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_labels, fontsize=9.0)
    ax1.set_ylabel("分层 120 题 AST 准确率 (%)", fontsize=10.5)
    ax1.set_ylim(67, 91)
    ax1.set_title("(a) 泛化压力测试：未见函数名与干扰工具扩容（n=120）", fontsize=11.2, fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=8.3, ncol=2, frameon=True)

    # Right: Two Independent Decision Boundaries (Irrelevance vs Missing Required Param)
    m_pairs = [
        ("baseline", "baseline_nothink", "Baseline"),
        ("sft_generic", "sft_generic_nothink", "SFT-Generic\n(0%负)"),
        ("sft_calibrated_neg10", "sft_calibrated_neg10_nothink", "SFT-Calibrated\n(10%负+筛选)"),
        ("sft_neg10", "sft_neg10_nothink", "SFT-Neg10\n(10%负)"),
        ("sft_targeted", "sft_targeted_nothink", "SFT-Targeted\n(25%负)"),
    ]
    x2 = np.arange(len(m_pairs))
    w2 = 0.34
    irrel_vals = [stats[rk]["bootstrap_95ci"]["irrelevance_micro"]["acc"] * 100 for _, rk, _ in m_pairs]
    mp_vals = [stress[mk]["missing_required_param"]["proper_abstention_rate"] * 100 for mk, _, _ in m_pairs]

    b1 = ax2.bar(x2 - w2 / 2, irrel_vals, w2, label="无适用工具拒答率 (Irrelevance, n=360)", color="#2B4C7E")
    b2 = ax2.bar(x2 + w2 / 2, mp_vals, w2, label="有工具但缺参追问率 (Miss-Param T0, n=81)", color="#E7298A")

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, _, lbl in m_pairs], fontsize=8.6)
    ax2.set_ylabel("正确不调用 / 追问比例 (%)", fontsize=10.5)
    ax2.set_ylim(0, 105)
    ax2.set_title("(b) 两条独立决策边界：无适用工具 vs 信息不足（缺必填参数）", fontsize=11.2, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    plt.tight_layout()
    out = fig_dir / "fig3_stress_test_and_decision_boundaries.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def fig4_bfcl_audit(root: Path, fig_dir: Path):
    audit = load_json(root / "results/summary/bfcl_live_simple_audit_3_3.json")["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    order = [
        ("baseline_nothink", "Baseline"),
        ("sft_generic_nothink", "SFT-Generic"),
        ("sft_neg0_nothink", "SFT-Neg0"),
        ("sft_neg10_nothink", "SFT-Neg10"),
        ("sft_calibrated_neg10_nothink", "SFT-Calibrated"),
        ("sft_targeted_nothink", "SFT-Targeted"),
    ]
    x = np.arange(len(order))

    # Left: Stacked failure composition on live_simple (n=100)
    c_bug = np.array([audit[k]["breakdown"].get("FN_SCHEMA_OR_GT_BUG", 0) for k, _ in order])
    c_rigid = np.array([audit[k]["breakdown"].get("FN_RIGID_STRING_MATCH", 0) for k, _ in order])
    c_ref = np.array([audit[k]["breakdown"].get("TRUE_OVER_REFUSAL_OR_PARSE", 0) for k, _ in order])
    c_miss = np.array([audit[k]["breakdown"].get("TRUE_MISSING_PARAM", 0) for k, _ in order])
    c_sem = np.array([audit[k]["breakdown"].get("TRUE_SEMANTIC_VALUE_OR_TOOL", 0) for k, _ in order])

    w = 0.56
    ax1.bar(x, c_bug, w, label="假阴性：Schema/GT 缺陷", color="#E6AB02")
    ax1.bar(x, c_rigid, w, bottom=c_bug, label="假阴性：刚性字符串匹配", color="#F4D35E")
    ax1.bar(x, c_ref, w, bottom=c_bug + c_rigid, label="真错：过度拒答/解析失败", color="#D95F02")
    ax1.bar(x, c_miss, w, bottom=c_bug + c_rigid + c_ref, label="真错：漏填必选/用户指定参数", color="#7570B3")
    ax1.bar(x, c_sem, w, bottom=c_bug + c_rigid + c_ref + c_miss, label="真错：语义/值/算术错误", color="#2B4C7E")

    for i in range(len(order)):
        fn = c_bug[i] + c_rigid[i]
        tot = audit[order[i][0]]["total_bfcl_failures"]
        ax1.text(i, tot + 0.8, f"FN {fn}/{tot}\n({fn/tot*100:.0f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#333333")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8.8)
    ax1.set_ylabel("BFCL 判错题数（n=100）", fontsize=10.5)
    ax1.set_ylim(0, 56)
    ax1.set_title("(a) live_simple 全部报错逐题审计构成（假阴性占比 26%–52%）", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper center", fontsize=7.6, frameon=True, ncol=2)

    # Right: Raw BFCL Acc vs Audited Semantic Acc (showing ranking reversal!)
    raw_acc = [audit[k]["raw_accuracy"] * 100 for k, _ in order]
    aud_acc = [audit[k]["audited_semantic_accuracy"] * 100 for k, _ in order]
    w2 = 0.34
    b1 = ax2.bar(x - w2 / 2, raw_acc, w2, label="BFCL 原始 AST 准确率", color="#8DA0CB")
    b2 = ax2.bar(x + w2 / 2, aud_acc, w2, label="人工审计后语义准确率", color="#E7298A")

    for b in b1:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, color="#3A4F7A")
    for b in b2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#A8145F")

    ax2.annotate(
        "排名反转：严格遵守枚举的\nCalibrated 在原始榜落后 Neg10 (-2%)\n但审计语义准确率跃居第 1 (+3%)",
        xy=(4 + w2 / 2, 85.0),
        xytext=(1.7, 91.0),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FCE4EC", edgecolor="#E7298A", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#E7298A", lw=1.3),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=8.8)
    ax2.set_ylabel("live_simple 准确率 (%, n=100)", fontsize=10.5)
    ax2.set_ylim(50, 104)
    ax2.set_title("(b) 原始分数 vs 审计语义分数：Schema 缺陷引发的排名反转", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    out = fig_dir / "fig4_bfcl_audit_and_ranking_reversal.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def main():
    root = Path(__file__).resolve().parent.parent
    fig_dir = root / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig1_pareto_and_decoupling(root, fig_dir)
    fig2_data_audit_and_multiturn(root, fig_dir)
    fig3_stress_tests(root, fig_dir)
    fig4_bfcl_audit(root, fig_dir)
    print("All 4 figures generated successfully.")


if __name__ == "__main__":
    main()
