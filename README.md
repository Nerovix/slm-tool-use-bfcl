# 小语言模型 Tool Use 能力探究与增强（3.1 & 3.2 实验结果）

> 仓库使用方式、环境复现与 3.3 / 3.4 接力指引请见 [`agent.md`](./agent.md)。

## 实验设置摘要

- **基础模型**：`Qwen/Qwen3-1.7B`（本地转换为 8-bit MLX，group size=64，Apple M1 Pro 16GB；贪心解码 `temperature=0`）。
- **推理模式**：主实验增强前后严格统一使用**非思考模式**（`enable_thinking=False`）；另在嵌套子集（326 题）上补充了**思考模式**（`enable_thinking=True`）对照。
- **评测基准与版本**：BFCL v4（`bfcl-eval==2026.3.23`），全程使用官方 `QwenFCHandler` 模板、解析器与官方评分器（`ast_file_runner`、`relevance_file_runner`、`multi_turn_runner`）。
- **评测范围**（共 17 类 1,886 题，抽样种子 `seed=42`，完整样本 ID 见 `configs/eval_manifest.json`）：
  - **Non-Live 全 7 类全量**（1,390 题，零抽样）；
  - **Live 全 6 类**（396 题：`live_parallel` 16、`live_parallel_multiple` 24、`live_relevance` 16 为全量；`live_simple` 100/258、`live_multiple` 120/1053、`live_irrelevance` 120/884 为固定种子子集）；
  - **Multi-Turn 全 4 类**（每类固定种子抽 25/200 题，共 100 题）。
  - *注：因未包含需外部搜索 API 的 Web Search 及 Memory 类别，下文汇总指标均为明确标注的类别/子集统计，**不作为 BFCL v4 官方总分**。*

---

## 3.1 小模型的工具使用能力探查（Baseline）

### 基线成绩（非思考主评测，1,886 题）

| 类别 | 样本量 | Baseline (Non-Think) |
|---|---:|---:|
| `simple_python` | 400 (全量) | 92.25% |
| `simple_java` | 100 (全量) | 63.00% |
| `simple_javascript` | 50 (全量) | 66.00% |
| `multiple` | 200 (全量) | 92.50% |
| `parallel` | 200 (全量) | 82.00% |
| `parallel_multiple` | 200 (全量) | 75.50% |
| `irrelevance` | 240 (全量) | 86.25% |
| `live_simple` | 100 (/258) | 65.00% |
| `live_multiple` | 120 (/1053) | 62.50% |
| `live_parallel` | 16 (全量) | 62.50% |
| `live_parallel_multiple` | 24 (全量) | 58.33% |
| `live_irrelevance` | 120 (/884) | 80.83% |
| `live_relevance` | 16 (全量) | 81.25% |
| `multi_turn_base` / `miss_func` / `miss_param` / `long_context` | 各 25 (/200) | 4.00% / 0.00% / 12.00% / 12.00% |
| **Non-Live AST（官方 4 组等权，全量）** | 1,150 | **80.94%** |
| **Live AST（子集微平均）** | 260 | **63.08%** |
| **Irrelevance（Non-Live + Live 子集宏平均）** | 360 | **83.54%**（不必要调用率 **15.56%**） |
| **Multi-Turn（子集宏平均）** | 100 | **7.00%** |

单轮可调用任务诊断（1,410 题）：**输出可解析率 98.09%**、**工具选择正确率 93.48%**、**工具选对条件下参数正确率 85.66%**、平均输出 **62.4 token/题**。

### 思考 vs 非思考对照（固定 326 题同样本配对）

| 指标（326 题同样本） | Non-Think | Think | 变化 |
|---|---:|---:|---:|
| 326 题总正确率 | 81.29% | 83.74% | +2.45% |
| `live_simple` / `live_multiple` / `parallel` | 70.0% / 60.0% / 75.0% | 83.3% / 72.5% / 85.0% | +13.3% / +12.5% / +10.0% |
| `irrelevance` / `live_irrelevance` | 95.0% / 80.0% | 90.0% / 72.5% | **-5.0% / -7.5%** |
| 平均输出 Token | 62.4 | 375.3 | **6.0×** |

### 3.1 核心问题回答

1. **模型在哪些任务上表现较好？**
   - 格式遵循与干净单轮 Python 任务较强：`<tool_call>` 输出可解析率高达 **98.09%**，`simple_python`（92.25%）与 `multiple`（92.50%）表现优秀，基础“单请求 → 单工具”选择能力已较成熟。
2. **主要错误发生在哪些环节？**
   - **参数值与类型忠实度（单轮最大错误源）**：工具选对后仍有 14.3% 败在参数，具体为 `param_value_error`（99 次，尤其 `live_simple`/`live_multiple` 中口语化输入、日期/地址规范化失败）和 `param_type_error`（32 次，如 `simple_java` 将布尔值或 `HashMap` 误序列化为字符串）。
   - **多调用拆分与调用次数判断**：`wrong_call_count`（83 次）与 `parallel_function_checker:cannot_find_match`（46 次）主导并行任务失分——常把多个请求合并进一次调用或漏调子任务；而在 `live_simple` 失分样本中有 9/35 干脆未输出工具调用（只用自然语言解释函数）。
   - **无适用工具时的过度调用**：`irrelevance` 与 `live_irrelevance` 合计 **15.56%** 不必要调用率（真实场景达 19.17%），且开启思考模式后反而升至 18.75%（过度推理诱发强行调用）。
   - **多轮状态追踪与缺失工具恢复崩溃（均分 7.00%）**：46 例 `instance_state_mismatch`、26 例 `execution_response_mismatch`，以及 `multi_turn_miss_func` 中 14/25 出现空回复（补充新工具后未能重新发起调用）。
3. **这些现象提示了什么值得进一步研究的问题？**
   - **调用决策边界的精度-召回权衡**：如何通过 SFT 数据配比同时降低不必要调用率、又避免可调用任务上的过度拒答？
   - **并行拆分与参数格式规范化的迁移边界**：外部公开数据微调能否泛化到 BFCL Live 真实场景和严格 AST 规范（尤其是可选参数约定）？
   - **多轮工具交互与停止条件**：单轮正样本 SFT 是否会破坏多轮 `<tool_response>` 后的终止决策？
   - **思考模式的成本收益与模式保持**：思考能显著提升真实场景单轮参数精度，但付出 6× token 代价且恶化拒答，是否需要针对性训练或按需触发？

---

## 3.2 能力增强方法设计与验证（SFT 与对照消融）

### 方法设计与对照设置

针对 3.1 发现的并行漏调、真实场景参数误差、不必要调用与多轮交互弱点，在相同模型与相同 LoRA 预算下设计**双臂对照实验**（`Qwen3-1.7B` 8-bit MLX，仅计算 assistant 回复 loss，top-16 层全线性层 LoRA，`r=16, alpha=32, lr=8e-5 cosine, batch=4, grad_accum=2, iters=300`，训练预算严格一致）：

- **`SFT-Generic`（对照组）**：从公开数据集 `Salesforce/xlam-function-calling-60k` 随机抽取 3,000 条正样本（含单/多候选/并行调用，0% 拒答、0% 多轮）。
- **`SFT-Targeted`（定向配比组）**：等量 3,000 条，定向覆盖 3.1 全部短板：
  - **40%**（1,199 条）：经过严格 schema 类型校验的 `xLAM-60k` 并行与多候选样本；
  - **20%**（592 条）：`Team-ACE/ToolACE` 多轮工具调用与 `<tool_response>` 后状态接续/终止轨迹；
  - **25%**（756 条）：`ToolACE` 原生无工具/缺参拒答（377 条）+ 基于 `xLAM` 替换无关干扰工具构造的难负例拒答（379 条）；
  - **15%**（453 条）：`ToolACE` 多样化真实 API 单轮样本。
- **防泄露检查**：所有训练数据与 BFCL v4 全部 4,409 条测试 query 做规范化查重，剔除了 `xLAM` 中 6 条重合 query（`ToolACE` 0 重合），确保零数据泄露。

### 增强前后对比结果（统一非思考模式 + 跨模式思考对照）

| 指标 / 类别 | Baseline (Non-Think) | SFT-Generic (Non-Think) | SFT-Targeted (Non-Think) | Baseline (Think, 326题) | SFT-Targeted (Think, 326题) |
|---|---:|---:|---:|---:|---:|
| `simple_python` (400 全量) | 92.25% | 89.25% | 82.25% | 97.50% | 67.50% |
| `simple_java` / `js` (100 / 50 全量) | 63.00% / 66.00% | 60.00% / 54.00% | 62.00% / 56.00% | — | — |
| `multiple` (200 全量) | 92.50% | **93.00%** | 88.50% | 90.00% | 62.50% |
| `parallel` (200 全量) | 82.00% | 81.00% | 76.00% | 85.00% | 62.50% |
| `parallel_multiple` (200 全量) | 75.50% | **82.00%** (+6.5%) | **77.50%** (+2.0%) | 80.00% | 52.50% |
| `irrelevance` (240 全量) | 86.25% | **0.42%** (-85.8%) | **92.50%** (+6.3%) | 90.00% | 85.00% |
| `live_simple` (100/258) | 65.00% | **69.00%** (+4.0%) | 62.00% | 83.33% | 43.33% |
| `live_multiple` (120/1053) | 62.50% | **64.17%** (+1.7%) | 55.00% | 72.50% | 37.50% |
| `live_parallel` (16 全量) | 62.50% | **68.75%** (+6.3%) | 50.00% | — | — |
| `live_parallel_multiple` (24 全量) | 58.33% | 70.83% (+12.5%) | **79.17%** (+20.8%) | — | — |
| `live_irrelevance` (120/884) | 80.83% | **4.17%** (-76.7%) | **83.33%** (+2.5%) | 72.50% | 77.50% |
| `live_relevance` (16 全量) | 81.25% | **100.00%** (+18.8%) | 81.25% | 81.25% | 81.25% |
| **Non-Live AST（官方 4 组等权）** | 80.94% | 80.94% | 77.19% | — | — |
| **Live AST（子集微平均）** | 63.08% | **66.92%** (+3.8%) | 59.62% | 77.14% | 40.00% |
| **Irrelevance（宏平均）** | 83.54% | **2.29%** | **87.92%** (+4.4%) | 81.25% | 81.25% |
| **Multi-Turn（子集宏平均，4×25）** | **7.00%** | **0.00%** | 4.00% | — | — |
| 输出可解析率（AST） | 98.09% | **99.65%** | 96.81% | 97.39% | 84.35% |
| 工具选择正确率（AST） | 93.48% | **96.45%** | 93.48% | 94.78% | 65.22% |
| 参数正确率 \| 工具选对 | **85.66%** | 83.09% | 80.27% | 89.45% | 84.00% |
| 不必要调用率（越低越好） | 15.56% | **98.33%** | **10.56%** (-5.0%) | 18.75% | 18.75% |
| 平均输出 Token（单轮） | 62.4 | 56.6 | 56.8 | 375.3 | 327.7 |

### 结果归因与核心结论

1. **纯正样本 SFT（`SFT-Generic`）呈典型“能力提升 + 决策崩塌”双面性**：
   - 将单轮可调用任务的 `wrong_call_count` 从 83 砍半至 38，工具选择率提至 **96.45%**，在 `parallel_multiple`（+6.5%）、`live_parallel_multiple`（+12.5%）、`live_simple`（+4.0%）和 `live_relevance`（+18.8%）上全面提分。
   - **但副作用致命**：缺少负样本导致不必要调用率飙升至 **98.33%**（`irrelevance` 跌至 0.42%）；缺少多轮终止样本导致 100/100 多轮样本全部因无限循环调用触发 `multi_turn:force_terminated`（0.00%）。
2. **定向混合 SFT（`SFT-Targeted`）修复了上述两项崩塌，但暴露了数据分布与配比的新瓶颈**：
   - **有效部分**：不必要调用率降至 **10.56%**（优于 Baseline 5.0%），`irrelevance` 提至 **92.50%**（+6.3%），`live_irrelevance` 提至 **83.33%**（+2.5%），`live_parallel_multiple` 大涨至 **79.17%**（+20.8%），`param_value_error` 由 99 降至 90，且将多轮死循环由 100/100 降回 1/100。
   - **未达预期部分的精确归因**（解释为何单轮 AST 均值低于 Baseline）：
     - **可选参数约定偏移（主因）**：`simple_function_checker:missing_optional` 从 Baseline 的 8 次激增至 `SFT-Targeted` 的 **49 次**（`SFT-Generic` 也升至 29 次）。外部数据集（`xLAM`/`ToolACE`）习惯只填必填参数、省略可选参数，而 BFCL AST 评分要求只要用户提及就必须显式传入可选参数。
     - **25% 负样本比例略高导致轻微过度拒答**：可调用任务上的零调用率由 2.06%（26/1260）升至 3.17%（40/1260，如 `live_simple` 16/100 未调用），说明负样本占比存在更优中间点（如 5%–15%）。
     - **多轮仍受限于环境交互差异**：`ToolACE` 多轮多为“1 次查询 → 总结文本”，与 BFCL Multi-Turn 需要连续 4–6 步操作文件系统/状态机的复杂度仍有显著鸿沟，因此多轮未能超越 Baseline。
3. **跨模式微调漂移（验证模式一致性原则）**：
   - 仅用非思考格式微调的 `SFT-Targeted` 在强行开启思考模式（`sft_targeted_think`）时，输出可解析率骤降至 84.35%、`Live AST` 跌至 40.00%（模型打开 `<think>` 后直接输出 `<tool_call>` 而未闭合 `</think>`）。这直接证明：**若希望保留思考能力，微调数据必须包含带 `<think>...</think>` 的双模式轨迹**。

---

## 3.3 自主探索与 3.4 开放式讨论（接力成果摘要）

> 完整实验设计、统计显著性检验（Bootstrap 95% CI & McNemar 精确检验）、逐题审计表、4 张分析图表及 3.4 五维开放式讨论请见 **[`docs/report_3_3_3_4.md`](./docs/report_3_3_3_4.md)**，8 模型完整 17 类对比见 [`results/summary/full_comparison_3_1_3_2_3_3.md`](./results/summary/full_comparison_3_1_3_2_3_3.md)。

### 核心发现速览

1. **受控帕累托扫频与深层误差解耦（`SFT-Neg0` / `SFT-Neg10` / `SFT-Targeted`）**：
   - 将 `parallel` 桶中嵌套的 `missing_optional` 展开后，`SFT-Targeted` 的真实漏填可选参数高达 **80 例**（Baseline 仅 12 例），叠加过度拒答（45 例）合计 +86 例，已超过其相对 Baseline 的全部单轮 AST 退化（+71 例）。
   - 在固定正向源配比（`xLAM+ToolACE`）下扫描负样本比例 `0% → 10% → 25%`：`Irrelevance` 从 `27.50% → 83.61% → 89.44%` 攀升，但同步引发**保守溢出效应**（`over_refusal` `4→11→45`、`missing_optional` `35→73→80`）；其中 0% 组 `SFT-Neg0` 在 `Non-Live AST`（官方 4 组全量）达到 **82.42%**（+1.48% 超越 Baseline），且因含多轮文本终止步仍保住 27.50% `Irrelevance`（远高于纯 xLAM 的 1.67%）。
2. **数据审计与单变量因果干预（`SFT-Calibrated`）**：
   - 训练数据审计显示 `ToolACE` 可选参数填充率仅 **42.01%**（39.03% 填 0 个可选参，是 `xLAM` 1.46% 的 **26.7×**）。
   - 在 10% 负样本基础上仅施加通用零泄露可选参数完整性筛选（训练集填充率 `72.0% → 97.9%`），`SFT-Calibrated` 将 `missing_optional` 近乎腰斩（`73 → 40`），`simple_python` 反弹至 **89.75%**（+5.0%），且在 **Multi-Turn 全部 4 类**上全面超越/追平 Baseline（宏平均 **12.00%** vs Baseline 7.00% / Targeted 4.00%，打破 `miss_func` 0% 零分）；同时暴露出**可选参数双边跷跷板**（未提及可选参过度填充 `8 → 21`）与 **Token 级梯度稀释**（`Irrelevance` 83.6% → 74.2%）。
3. **泛化压力测试与双决策边界独立性**：
   - 在 120 题分层扰动上，+6 干扰工具+候选乱序使 Baseline 下跌 -4.17%（选对率 90.8%），而 `SFT-Calibrated` 稳定在 **82.50%**（选对率 **98.33%**）；全部函数名混淆为未见 ID（`api_fn_XX`）后，`SFT-Calibrated` 仍保持最高工具选择率（**95.00%** vs Baseline 90.00%）。
   - 在 BFCL 官方 81 题 `multi_turn_miss_param` Turn-0 上，所有 SFT 模型的缺参追问率（1.2%–39.5%）均低于 Baseline（45.7%），证明“无适用工具”与“有适用工具但缺必填参数”是两条相互独立的决策边界。
4. **BFCL 自动评测假阴性审计与排名反转**：
   - 对 6 个模型在 `live_simple` 上的全部 197 例报错逐题人工审计显示 **26.3%–51.6%** 属于社区 schema 矛盾（如 `cmd_controller.execute` 的 `enum` 与 `default` 冲突）、GT 错标或刚性字符串匹配假阴性；严格遵守枚举的 `SFT-Calibrated` 反而被扣分最多，去除假阴性后语义准确率跃居第一（**85.00%** vs Baseline 77.00%，+8.0%），与原始榜（`Neg10 71% > Calibrated 69%`）发生**排名反转**。

### 一键复现 3.3 新增实验与图表

```bash
# 1. 构造 3.3 受控扫频与因果干预数据集（零 BFCL 泄露校验）
HF_ENDPOINT=https://hf-mirror.com .venv/bin/python src/prepare_sft_3_3.py --variants sft_neg0 sft_neg10 sft_calibrated_neg10

# 2. 训练 LoRA 并自动导出 HF PEFT 权重
.venv/bin/python src/train_lora.py --config configs/sft_neg0.yaml
.venv/bin/python src/train_lora.py --config configs/sft_neg10.yaml
.venv/bin/python src/train_lora.py --config configs/sft_calibrated_neg10.yaml

# 3. BFCL 评测、5 模型压力测试、统计显著性检验、人工审计与出图
.venv/bin/python src/eval_bfcl.py --run-name sft_calibrated_neg10_nothink --adapter-path adapters/sft_calibrated_neg10 --scope main --batch-size 8
.venv/bin/python src/eval_stress_test.py --batch-size 8 --models baseline=none sft_generic=adapters/sft_generic sft_targeted=adapters/sft_targeted sft_neg10=adapters/sft_neg10 sft_calibrated_neg10=adapters/sft_calibrated_neg10
.venv/bin/python src/stats_and_audit.py --runs baseline_nothink sft_generic_nothink sft_neg0_nothink sft_neg10_nothink sft_calibrated_neg10_nothink sft_targeted_nothink
.venv/bin/python src/audit_live_simple.py
.venv/bin/python src/plot_3_3_figures.py
```
