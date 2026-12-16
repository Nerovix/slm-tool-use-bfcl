# 3.3 自主深入探索与 3.4 开放式讨论

> 本文档严格承接 3.1 与 3.2 实验设置（基础模型 `Qwen/Qwen3-1.7B` 8-bit MLX、`bfcl-eval==2026.3.23`、非思考主评测 `enable_thinking=False`、贪心解码 `temperature=0`、相同 `configs/eval_manifest.json` 与随机种子 `seed=42`），所有新增训练数据均经过与 BFCL v4 全部 4,409 条测试 query 的规范化查重（零数据泄露），所有 LoRA 实验均保持与 3.2 完全一致的模型结构与训练预算（`num_layers=16`、`r=16`、`alpha=32`、全线性层、`N_train=3,000`、`iters=300`、`9.96M` 可训练参数）。

---

## 3.3 自主深入探索：解耦小模型工具调用 SFT 中的“真实能力提升”、“决策/约定偏移”与“评测假阴性”

### 3.3.1 问题提出与研究动机

3.2 节的双臂对照实验留下了一个极具研究价值的科学悬念：
- 纯正样本微调的 **`SFT-Generic`** 在工具选择率（93.48% → 96.45%）和并行拆分上有所改善，但 `Irrelevance` 拒答能力完全崩塌（83.54% → 2.29%），Multi-Turn 100% 陷入死循环；
- 加入 25% 负样本与 35% `ToolACE` 数据的 **`SFT-Targeted`** 成功将不必要调用率压低至 10.56%（优于 Baseline 5.0%）、消除了多轮死循环，**却在单轮 AST 总微平均准确率上相比 Baseline 显著倒退了 -5.04%（80.07% → 75.04%，McNemar 精确检验 $p < 10^{-5}$）**。

更重要的是，在 3.2 中数据源（纯 `xLAM` vs `xLAM+ToolACE`）与负样本比例（0% vs 25%）同时变化，二者存在混淆。通过对 3.1/3.2 全部 1,410 道单轮可调用（AST）题的官方评分日志进行**深层报错展开（unnesting）**——特别是将 `parallel` / `parallel_multiple` 桶中 `cannot_find_match` 内部嵌套的 `Optional parameter` 缺失一并剥离——我们发现了一个被顶层错误标签掩盖的关键事实：

- `baseline_nothink`：总 AST 错误 281 例，其中**显式+嵌套 `missing_optional` 仅 12 例**，过度拒答/零调用 27 例，非零调用次数拆分错误（`wrong_call_count`）56 例；
- `sft_generic_nothink`：总错误 280 例，拆分错降至 33 例（-23）、零调用降至 5 例（-22），但**显式+嵌套 `missing_optional` 增至 42 例（+30）**；
- `sft_targeted_nothink`：总错误 352 例（净增 +71 例），拆分错降至 36 例（-20），但**显式+嵌套 `missing_optional` 暴增至 80 例（+68，仅 `parallel` 一项就藏有 22 例）**，且**过度拒答/零调用增至 45 例（+18）**。

上述两项（+68 与 +18，合计 **+86 例**）已经超过了 `SFT-Targeted` 相对 Baseline 的全部单轮 AST 净退化（+71 例）。由此，我们提出 3.3 节的统一核心研究问题：

> **核心研究问题**：在有限 LoRA 微调预算下，小模型工具调用 SFT 表现出的“提分”与“退化”，究竟有多少来自**工具使用能力的真实变化**，又有多少来自**调用决策阈值偏移**、**训练数据参数约定失配**以及**自动评测基准的假阴性偏差**？能否通过受控变量实验与零泄露数据干预将其因果解耦？

围绕该主线，我们设计了四项层层递进的实证实验：
1. **实验一（受控负样本比例帕累托扫频）**：固定正向池分布与训练预算，仅改变负样本比例（0% / 10% / 25%），并对照 0% 纯 `xLAM`，解耦“负样本比例”与“数据源分布”的独立作用；
2. **实验二（训练数据约定审计与单变量因果干预 `SFT-Calibrated`）**：量化 `xLAM` 与 `ToolACE` 的可选参数填充习惯，在不改变 10% 负样本比例与数据源配比的前提下仅施加通用的可选参数完整性筛选，在全部 17 类（1,886 题，含 Multi-Turn）上检验因果修复效果与副作用；
3. **实验三（泛化与决策边界反事实压力测试）**：不重训模型，直接在分层 120 题上施加**函数名混淆（未见工具名）**与 **+3/+6 干扰工具扩容+候选乱序**，并在 BFCL 官方 81 题 `multi_turn_miss_param` Turn-0 上检验**“无适用工具”与“有工具但信息不足”**两条决策边界是否独立；
4. **实验四（BFCL 自动评测局限的逐题人工审计）**：对全部 6 个非思考模型在 `live_simple`（各 100 题）上的全部 197 例报错逐题人工核查，并在 `live_multiple` 上交叉验证，量化假阴性率及其对模型排名的影响。

---

### 3.3.2 实验一：调用/拒答决策边界的受控帕累托前沿与误差解耦

#### 实验设计
以 `SFT-Targeted`（25% 负样本）为锚点，严格固定总训练集规模（3,000 train + 200 valid）、正向三子源比例（`xLAM` 复杂调用 : `ToolACE` 多轮 : `ToolACE` 单轮 = `8:4:3`）、负样本内部构成（50% `ToolACE` 原生无调用 + 50% `xLAM` 难负例工具替换）及全部 LoRA 超参数（`seed=42, r=16, alpha=32, top-16 layers, lr=8e-5 cosine, iters=300`），**仅改变负样本占比 $p_{\text{neg}} \in \{0\%, 10\%, 25\%\}$**，新增训练 **`SFT-Neg0`** 与 **`SFT-Neg10`**，并在全部 13 个单轮 BFCL 类别（1,786 题，与 3.1/3.2 完全同题配对）上评测，同时计算 10,000 次 Bootstrap 95% 置信区间与双侧精确 McNemar 检验 $p$ 值。

#### 实验结果（含统计显著性与深层误差解耦）

| 模型（均非思考 `enable_thinking=False`） | 负样本占比 | Non-Live AST (官方4组全量) | Non-Live AST (micro, n=1150) [95% CI] | Live AST (micro, n=260) [95% CI] | All-AST (micro, n=1410) [McNemar $p$ vs Base] | Irrelevance (micro, n=360) [McNemar $p$] | `missing_optional` (显式+嵌套) | `over_refusal` (零调用/解析错) | `wrong_call_count` (非零拆分错) | `overfilled_opt` (过度填可选参) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline` | — | 80.94% | 83.91% [81.7, 86.0] | 63.08% [57.3, 68.9] | 80.07% (ref) | 84.44% (ref) | **12** | 27 | 56 | 15 |
| `SFT-Generic`（纯 xLAM） | 0% | 80.94% | 83.13% [81.0, 85.3] | **66.92%** [61.2, 72.3] | 80.14% ($p=1.00$) | 1.67% ($p<10^{-6}$) | 42 | 5 | **33** | 15 |
| **`SFT-Neg0`**（受控混合） | 0% | **82.42%** | **84.26%** [82.2, 86.4] | 64.23% [58.5, 70.0] | **80.57%** ($p=0.630$) | 27.50% ($p<10^{-6}$) | 35 | **4** | 36 | 13 |
| **`SFT-Neg10`**（受控混合） | 10% | 79.56% | 80.78% [78.5, 83.0] | 64.62% [58.9, 70.4] | 77.80% ($p=0.019$) | 83.61% ($p=0.664$) | 73 | 11 | 43 | 8 |
| **`SFT-Calibrated`**（10%+筛选） | 10% | 79.98% | 82.61% [80.4, 84.8] | 61.92% [56.2, 67.7] | 78.79% ($p=0.171$) | 74.17% ($p<10^{-5}$) | 40 | 9 | 45 | **21** |
| `SFT-Targeted`（受控混合） | 25% | 77.19% | 78.52% [76.2, 80.9] | 59.62% [53.5, 65.4] | 75.04% ($p<10^{-5}$) | **89.44%** ($p=0.0009$) | **80** | **45** | 36 | **6** |

> *注：完整 17 类明细见 [`results/summary/full_comparison_3_1_3_2_3_3.md`](../results/summary/full_comparison_3_1_3_2_3_3.md)，全部 Bootstrap 95% CI 与 McNemar 配对检验结果见 [`results/summary/stats_significance_3_3.json`](../results/summary/stats_significance_3_3.json)。*

![图 1：调用/拒答决策边界帕累托前沿与单轮 AST 深层误差解耦](../results/figures/fig1_pareto_and_error_decoupling.png)

#### 关键实证发现
1. **清晰的 Call/No-Call 帕累托前沿（图 1a）**：在固定正向混合池下，随负样本占比从 `0% → 10% → 25%` 递增，`Irrelevance` 微平均从 **27.50% → 83.61% → 89.44%** 急剧攀升（`25%` 组相对 Baseline 的 +5.00% 提升高度显著，$p=0.00091$），而单轮 `All-AST` 则从 **80.57% → 77.80% → 75.04%** 单调下降。其中 `10%` 处位于帕累托拐点附近：`Irrelevance` 已基本恢复至 Baseline 水平（83.61% vs 84.44%，$p=0.664$ 无显著差异），同时将 `over_refusal` 从 45 例骤降至 **11 例**（显著优于 Baseline 的 27 例），并使 `live_simple` 达到 71.00%（+6.0% vs Baseline）。
2. **仅 0% 显式负样本仍可避免完全调用崩塌**：对比同为 0% 负样本的 `SFT-Generic`（纯 `xLAM`）与 `SFT-Neg0`（`xLAM+ToolACE`），前者 `Irrelevance` 跌至 **1.67%**，而后者保住了 **27.50%**，且在 `Non-Live AST`（官方 4 组全量）上达到 **82.42%**（超过 Baseline +1.48%，其中 `parallel` 85.00%、`parallel_multiple` 82.00%、`simple_java` 65.00%、输出可解析率 99.72%）。原因在于 `SFT-Neg0` 包含 413 条 `toolace_multiturn_text`（在提供工具列表时输出自然语言总结而非 `<tool_call>` 的终止步），即使没有显式拒答样例，也能保留模型“在有工具声明时输出非调用文本”的概率质量。
3. **发现非显而易见的“保守溢出效应（Conservatism Spillover）”**：令人意外的是，沿受控路径 `SFT-Neg0 (0%) → SFT-Neg10 (10%) → SFT-Targeted (25%)`（三者训练集可选参数填充率几乎相同，均为 70.1%–72.0%），不仅过度拒答单调上升（`4 → 11 → 45`），**`missing_optional` 同样同步飙升（`35 → 73 → 80`）**，而未提及可选参数的过度填充（`overfilled_opt`）则严格对称下降（`13 → 8 → 6`）。这说明提高拒答负样本比例不仅抬高了“是否调用”的整体阈值，还会向参数生成阶段产生**简略化/保守溢出**，叠加 `ToolACE` 的低可选参数填充习惯后导致漏参激增。

---

### 3.3.3 实验二：可选参数约定偏移的数据审计与单变量因果干预（`SFT-Calibrated`）

#### 训练数据层面的定量审计
为定位 `missing_optional` 从 Baseline（12 例）暴增至 `SFT-Targeted`（80 例）与 `SFT-Neg10`（73 例）的数据根源，我们对两大开源训练集全部解析通过的函数调用进行了可选参数覆盖率审计（图 2a）：

| 数据集 / 构造方案 | 含可选参数的调用数 | 可选参数槽位填充率 | 含可选参但填 0 个的比例 | 必填参数填充率 |
|---|---:|---:|---:|---:|
| `xLAM-60k`（schema 校验通过） | 76,306 | **78.50%** | **1.46%** | 99.24% |
| `ToolACE`（解析通过） | 6,598 | **42.01%** | **39.03%** | 100.00% |
| `SFT-Neg10` 训练集（未筛选） | — | 71.96% | — | ~99.5% |
| **`SFT-Calibrated` 训练集（完整性筛选）** | — | **97.89%** | — | ~100.0% |

审计结果直接揭示了数据分布失配的根源：`ToolACE` 呈现出强烈的“极简必填调用”风格——当工具 schema 存在可选参数时，高达 **39.03%** 的调用填了 **0 个**可选参数（是 `xLAM` 的 **26.7 倍**），整体可选槽位填充率仅 **42.01%**。逐题检查 `SFT-Targeted` 的 `missing_optional` 错例可见，模型丢失的并非无关紧要的默认值，而是用户明确表达的约束条件：
- `simple_python_35`：用户要求 *"opens until at least 11 PM"* → 丢弃 `operating_hours`；
- `simple_python_67`：用户要求 *"a **small** green bird"* → 丢弃 `size="small"`；
- `parallel_5` / `parallel_13`：用户要求 *"sort by its rating"* / *"95% confidence interval"* → 丢弃 `sort_by_rating` / `confidence_level`；
- `live_multiple_281-128-4` / `361-134-6`：用户要求 *"**cheap** vegetarian"* / *"**action** movie"* → 丢弃 `price_range` / `genre`。

#### 单变量因果干预方案（`SFT-Calibrated`）
在严格固定 10% 负样本占比、完全相同的数据源配比（`xLAM:ToolACE_MT:ToolACE_SC = 8:4:3`）、完全相同的 LoRA 训练预算与零 BFCL 泄露前提下，我们在 `src/prepare_sft_3_3.py` 中施加一项**完全通用、与 BFCL 题目无关的数据质量筛选**（`opt_complete_filter=True`）：
- 对 `xLAM` 正样本：仅保留 schema 有效且未省略可选参数的调用；
- 对 `ToolACE` 单轮与多轮调用步：剔除“存在可选参数却填 0 个”的惰性样本，仅保留无可选参数或填充率 ≥ 50% 的调用步（同时完整保留 `toolace_multiturn_text` 多轮终止步）。

经筛选后，训练集可选参数填充率从 `SFT-Neg10` 的 **71.96%** 跃升至 **`SFT-Calibrated` 的 97.89%**。随后我们在**全部 17 类 1,886 题主评测集（含 4 类 Multi-Turn）**上完成了完整评测。

![图 2：训练数据可选参数约定审计与因果干预在 Multi-Turn 上的外溢收益](../results/figures/fig2_data_audit_and_multiturn.png)

#### 因果验证结果：三个核心发现
1. **单轮 `missing_optional` 因果验证成功（-45.2% 下降）**：与完全同配置的 `SFT-Neg10` 相比，`SFT-Calibrated` 将 `missing_optional` 从 **73 例骤降至 40 例（-33 例，-45.2%）**，`missing_required` 从 10 例降至 **3 例**（优于 Baseline 的 4 例）；`simple_python` 反弹 +5.00%（84.75% → **89.75%**，反超 `SFT-Generic`），`parallel` 恢复至 **82.00%**（追平 Baseline），`parallel_multiple` 达 **79.50%**（+4.00% 超越 Baseline），`Non-Live AST (micro)` 从 80.78% 升至 **82.61%**（与 Baseline 差异 McNemar $p=0.180$，不再显著退化），`live_relevance` 达 **87.50%**（+6.25%）。
2. **揭示“可选参数双边跷跷板效应”与“Token 级梯度稀释”两项深层副作用**：
   - **参数填充跷跷板（图 1b）**：将训练集可选填充率推高至 97.9% 后，虽然漏填可选参数大降（`73 → 40`），但**过度填充未提及可选参数（`overfilled_unmentioned_opt`）同步由 8 例反弹至 21 例（+13 例，高于 Baseline 的 15 例）**，导致 `param_value_error` 由 92 升至 112。这证明，纯输入输出对的 SFT 学到的是**全局可选参数详略先验**（要么整体偏向省略、要么整体偏向填满），而非真正“按用户语义是否提及来条件决定”。
   - **Token 级梯度稀释**：尽管 `SFT-Calibrated` 与 `SFT-Neg10` 保持完全相同的 10% 负样本**条数比例**，但由于筛选后每条正向调用包含更多 JSON 参数键值对，300 步内实际参与 assistant loss 计算的 token 总数由 `78,123` 增至 **`81,761`**（净增 +3,638 均为正向工具调用 token），客观上稀释了负样本的 token 级梯度权重，使 `Irrelevance` 由 83.61% 降至 74.17%。这一发现对 SFT 配比设计具有直接指导意义：**正负样本配比应按监督 token 数（而非样本条数）进行校准**。
3. **意外的重大外溢收益——Multi-Turn 全 4 类全面突破（图 2b）**：
   在最具挑战的 BFCL Multi-Turn 全部 4 类（4×25=100 题）上，`SFT-Calibrated` 取得了所有模型中的最高分 **12.00%**（`Baseline` 7.00%、`SFT-Targeted` 4.00%、`SFT-Generic` 0.00%；相对 Baseline 提升 +5.00%，相对增幅 +71%，McNemar 精确检验 $p=0.0625$）：
   - `multi_turn_base`：**12.00%**（Baseline 4.00%，3× 提升）；
   - `multi_turn_miss_func`：**8.00%**（打破 Baseline 与 3.2 全部模型 0.00% 的零分壁垒）；
   - `multi_turn_miss_param`：**12.00%**（追平 Baseline，高于 Targeted 8.00%）；
   - `multi_turn_long_context`：**16.00%**（高于 Baseline 12.00% 与 Targeted 4.00%）。
   - **归因**：错误日志显示，`SFT-Calibrated` 将 `multi_turn:empty_turn_model_response`（中途过早沉默拒答）从 `SFT-Targeted` 的 **28 例**和 `Baseline` 的 **19 例**大幅压低至 **9 例**，同时将 `force_terminated`（死循环）控制在 **3 例**（远优于 `SFT-Generic` 的 100/100），且更完整的参数传递减少了多步状态机中的参数缺失累积。

---

### 3.3.4 实验三：泛化与决策边界反事实压力测试

为检验 SFT 究竟是“记住了训练集函数名/位置模板”还是“学会了依据工具文档做鲁棒决策”，并回答作业中“模型能否区分无适用工具与信息不足”的问题，我们在 `src/eval_stress_test.py` 中对 5 个核心模型开展了**零重训反事实探针实验**：
- **分层 AST 扰动集（120 题）**：从 `eval_manifest.json` 中按 `seed=42` 分层抽取 `simple_python` 40 + `multiple` 40 + `live_simple` 40，在 4 种条件下用官方 BFCL AST 评分器评测：
  1. `original`（原始无扰动）；
  2. `obfuscated_names`（将全部候选函数名替换为训练集绝对未见的中性标识符 `api_fn_00`, `api_fn_01`, … 并清除描述中的原名泄露，保留语义描述与参数 schema，预测后再映射回原名计分）；
  3. `distractors_plus3` / `distractors_plus6`（从非选中样本工具池中注入 3 个 / 6 个词面无重叠的无关干扰工具，并随机打乱候选列表顺序）。
- **官方信息不足探针（`missing_required_param`，81 题）**：提取 BFCL v4 官方 `multi_turn_miss_param` 中全部 Turn-0 标准答案为空集 `[]` 的 81 道题（有明确适用工具，但用户未提供必填参数，正确行为应为不调用并追问）。

| 探针条件 | `Baseline` | `SFT-Generic` (0%负) | `SFT-Targeted` (25%负) | `SFT-Neg10` (10%负) | `SFT-Calibrated` (10%负+筛选) |
|---|---:|---:|---:|---:|---:|
| `original` (n=120) 准确率 / 工具选择率 | 83.33% / 95.00% | **85.00%** / **98.33%** | 74.17% / 90.83% | 83.33% / 97.50% | 81.67% / 97.50% |
| `obfuscated_names`（未见函数名） | 78.33% (-5.00%) / 90.00% | **79.17%** (-5.83%) / **95.00%** | 70.83% (-3.33%) / 86.67% | 75.83% (-7.50%) / 93.33% | 77.50% (**-4.17%**) / **95.00%** |
| `distractors_plus3`（+3 干扰+乱序） | 84.17% / 96.67% | **86.67%** / 97.50% | 75.00% / 90.00% | 80.00% / 95.00% | **85.00%** (+3.33%) / **97.50%** |
| `distractors_plus6`（+6 干扰+乱序） | 79.17% (**-4.17%**) / 90.83% | **86.67%** (+1.67%) / **100.00%** | 75.83% (+1.67%) / 91.67% | 78.33% (-5.00%) / 94.17% | **82.50%** (+0.83%) / **98.33%** |
| `missing_req_param` 正确追问率 (n=81) | **45.68%** (37/81) | **1.23%** (1/81) | 39.51% (32/81) | 28.40% (23/81) | 19.75% (16/81) |

![图 3：未见工具名与干扰工具泛化压力测试，以及两条独立决策边界对比](../results/figures/fig3_stress_test_and_decision_boundaries.png)

#### 深度分析
1. **对候选工具扩容与顺序打乱的抗干扰能力确有实质增强（图 3a）**：当额外注入 +6 个干扰工具并打乱候选顺序时，`Baseline` 准确率下跌 **-4.17%**（工具选择率从 95.00% 跌至 90.83%，零调用率从 4.17% 升至 7.50%）；而 **`SFT-Calibrated` 完全未出现衰减（81.67% → 82.50%，工具选择率高达 98.33%，领先 Baseline +7.50%）**，`SFT-Generic` 在 +6 干扰下更是保持 100.00% 工具选择率。这是证明 SFT 提升了“在复杂工具目录中精确定位工具”这一真实能力的强有力证据。
2. **对未见工具名的文档泛化仍占主导，且 `SFT-Calibrated` 相对抗混淆更优**：将全部工具名替换为 `api_fn_XX` 后，所有模型准确率均下降 3.3%–7.5%，表明模型确实会利用函数名中的语义先验；但所有模型依然保留了 86.7%–95.0% 的工具选择率（主要依赖阅读工具描述）。其中 **`SFT-Calibrated` 混淆后工具选择率达到最高的 95.00%（领先 Baseline +5.00%），准确率跌幅（-4.17%）也小于 Baseline（-5.00%）和纯 xLAM 的 `SFT-Generic`（-5.83%）**。
3. **关键发现：“无适用工具”与“有适用工具但缺必填参数”是两条相互独立的决策边界（图 3b）**：
   - 在官方 81 题 `multi_turn_miss_param` Turn-0 上，**即便 Baseline 也仅有 45.68% 能克制不调用（54.32% 会编造缺失参数强行调用）**；
   - 最令人警醒的是：**在 `Irrelevance`（无适用工具）上显著超越 Baseline 的 `SFT-Targeted`（89.44% vs 84.44%），在“缺必填参数追问”上反而低于 Baseline（39.51% vs 45.68%）**！而 `SFT-Generic` 彻底崩塌至 **1.23%**，`SFT-Calibrated` 为 19.75%，`SFT-Neg10` 为 28.40%。
   - **机制解释**：常规拒答负样本（尤其是工具替换构造的难负例）训练的是“查询意图与工具功能域不匹配 → 拒答”；但在 `miss_param` 场景下，工具功能与用户意图**高度匹配**，仅缺具体槽位值。SFT 强化了“意图匹配 → 触发 `<tool_call>`”的条件反射，反而抑制了“先检查所有 `required` 槽位是否在上下文中可落地，再决定是否调用”的校验机制。因此，**单靠 Irrelevance 负样本无法泛化到信息不足（Missing-Param）场景**，必须引入专门的“工具匹配但缺必选参数 → 追问澄清”训练样本。

---

### 3.3.5 实验四：BFCL 自动评测局限的逐题人工审计

为探究自动 AST 评分与真实任务完成之间的鸿沟，我们在 `src/audit_live_simple.py` 中对全部 6 个非思考模型在 `live_simple`（各 100 题）上的全部 **197 条失败记录**（覆盖 46 道唯一题目）进行了透明、可复核的逐题人工审计，将每条 BFCL 报错严格分为两大假阴性类别与三大真实错误类别：

| 模型 | BFCL 原始分数 | 总报错数 | 假阴性：Schema/GT 缺陷 | 假阴性：刚性字符串匹配 | 假阴性合计 (占报错比) | 真错：过度拒答/解析错 | 真错：漏填必选/指定参 | 真错：语义/值/算术错 | **人工审计语义准确率** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline` | 65.00% | 35 | 6 | 6 | 12 (**34.3%**) | 9 | 4 | 10 | **77.00%** |
| `SFT-Generic` | 69.00% | 31 | 8 | 6 | 14 (**45.2%**) | 1 | 5 | 11 | **83.00%** |
| `SFT-Neg0` | 67.00% | 33 | 7 | 6 | 13 (**39.4%**) | 0 | 6 | 14 | **80.00%** |
| `SFT-Neg10` | **71.00%** | 29 | 6 | 5 | 11 (**37.9%**) | 3 | 5 | 10 | **82.00%** |
| **`SFT-Calibrated`** | 69.00% | 31 | **9** | **7** | **16 (51.6%)** | 3 | 4 | 8 | **85.00%（第 1 名，+8.0%）** |
| `SFT-Targeted` | 62.00% | 38 | 3 | 7 | 10 (**26.3%**) | 17 | 5 | 6 | **72.00%** |

![图 4：BFCL live_simple 全部报错逐题审计构成与排名反转](../results/figures/fig4_bfcl_audit_and_ranking_reversal.png)

#### 典型评测局限案例与“排名反转”机制
1. **社区 Schema 自相矛盾引发的“好模型反被多扣分”排名反转（图 4b）**：
   - BFCL `live_simple` 中频繁出现的社区函数 `cmd_controller.execute` 定义了可选参数 `unit`，其 JSON Schema 明确写着 `"enum": ["seconds", "milliseconds"]`，却同时把 `"default"` 设为不在枚举内的 `"N/A"`，而标准答案只接受 `['', 'N/A']`！
   - 严格遵循 schema 枚举约束的 **`SFT-Calibrated`** 准确生成了全部 Windows 命令（如 `docker --version`、`shutdown /s /t 0`、`echo %time%`），却仅因忠实填入 `"unit": "seconds"` 在 **7 道题**上被判错（`141-94-0`, `144-95-1`, `150-95-7`, `151-95-8`, `153-95-10`, `154-95-11`, `157-95-14`）；反观“习惯省略可选参数”的 `SFT-Neg10` 恰好绕开了其中 3 题的 `unit` 字段！这直接导致**原始 BFCL 排行榜出现排名反转**（`SFT-Neg10 71% > SFT-Calibrated 69%` → 人工审计真实语义准确率 **`SFT-Calibrated 85% > SFT-Neg10 82% > Baseline 77%`**）。
2. **标注错误与同题不一致**：
   - `live_simple_42-17-2`：韩语提问明确要求 *"제습 모드"*（除湿模式），6 个模型全部正确输出 `airConJobMode="AIR_DRY"`，但 BFCL GT 错标为 `['', 'COOL']`；
   - `live_simple_183-108-0` vs `184-109-0`：两道几乎完全相同的曼谷保洁查询，前者 GT 允许 `districts_name="Bangkok"`，后者却拒绝 `district_name="Bangkok"`（仅接受 `['', None]`）。
3. **刚性字符串匹配假阴性（并在 `live_multiple` 交叉验证）**：
   - `live_simple_13-3-9`（`"上海, China"` vs `["Shanghai, China", "上海,中国"]`）、`26-6-0`（忠实保留用户给出的邮编 `94704` 反被判错）、`138-91-0`（伦敦 11 月处于 GMT=UTC+0，`"2023-11-01T16:00:00Z"` 与 `"2023-11-01T16:00:00"` 语义等价却被判错）、`239-125-2`（有效 Spotify 语法 `"track:Shape of You"` 被拒，GT 却要求模型凭空补出用户未提的 `artist:Ed Sheeran`）。
   - 对 `live_multiple` 中 Baseline 全部 22 例 `value_error:string` 的交叉审计同样发现 **10/22（45.5%）** 为此类评测伪影，包括 8 例城市/国别后缀差异（如用户原文写 `"London, England"` / `"New Delhi, India"`，模型原样提取却被 GT 要求写成 `"London, UK"` / `"New Delhi, IN"`）及 `live_multiple_50-20-0`（用户问 `"today"` 却硬编码要求不可知的 `"04-11-2024"`）。
4. **但真实能力差距依然客观存在**：审计同时确认了 `Baseline` 存在明确的真实缺陷，例如幻觉捏造日期（`59-28-0` 编造 `'2023-10-15'`、`70-34-0` 编造 `'2023-09-25'`——**全部 5 个 SFT 模型均修复了这两例幻觉**）、日期加减出错（`185-110-0` "tomorrow" 仍填今天）、以及泰语查询漏调（`174-100-0`、`176-102-0`）。

---

## 3.4 开放式讨论：在本作业的设置下，什么证据能够支持“小模型的工具使用能力得到增强”这一结论？

结合 3.1–3.3 全部 8 组模型配置（6 组非思考 + 2 组思考）、1,886 题主评测、5 模型反事实压力测试与逐题人工审计，我们认为：**单一基准总分的涨跌远不足以支撑“小模型工具使用能力得到增强”的论断**；只有当多维度证据同时满足**统计显著性、受控归因、反事实泛化与语义复核一致性**时，才能界定能力“在何种意义与边界内”得到了增强。

### 3.4.1 五维证据评估框架

| 评估维度 | 本作业中支持“能力增强”的直接证据 | 同时观察到的反证 / 局限与条件边界 | 综合判定 |
|---|---|---|---|
| **1. 调用格式（Format & Parseability）** | 单轮 AST 输出可解析率由 Baseline **98.09%** 提升至 `SFT-Neg0` **99.72%**、`SFT-Generic` **99.65%**、`SFT-Calibrated` **99.36%**；`SFT-Calibrated` 在 `live_simple` 上几乎完全消除格式/零调用失败。 | 该提升严格受限于**模式一致性**：仅在非思考格式微调的 `SFT-Targeted` 一旦开启思考模式，可解析率暴跌至 **84.35%**（未闭合 `</think>`）。 | **局部成立（需保持推理模式一致）**；且高可解析率不代表语义正确。 |
| **2. 调用语义（Tool Selection, Args & Calibration）** | ① 工具选择率由 **93.48%** 提至 **95.32%–96.45%**；② 非零并行拆分错（`wrong_call_count`）由 **56** 降至 **33–45**；③ `SFT-Targeted` 将无关工具不必要调用率从 **15.56%** 压低至 **10.56%**（McNemar $p=0.00091$）；④ 全部 SFT 模型均修复了 Baseline 在 `live_simple` 中的日期幻觉（`59-28-0`, `70-34-0`）。 | ① 跨语言参数类型（Java/JS `type_error`）未改善反略增；② SFT 引入了**可选参数详略跷跷板**（漏填 vs 过度填充），未能学会按用户意图精准条件填充；③ **信息不足（缺必填参数）判别全面退化**（81 题官方 `miss_param` 追问率从 Baseline 45.7% 降至 SFT 各组 1.2%–39.5%）。 | **分项成立，非全面增强**：调用选择与并行拆分确实增强，但“何时不该调（缺参）”与“可选参数精准度”尚未突破。 |
| **3. 任务完成（End-to-End & Audited Semantic Completion）** | ① **端到端可执行多轮任务**：`SFT-Calibrated` 在 BFCL Multi-Turn 全部 4 类上全面超越或追平 Baseline，宏平均由 **7.00% 跃升至 12.00%**（`base` 4%→12%、`miss_func` 0%→8%、`long_context` 12%→16%），并大幅减少中途沉默（19→9 例）；② **人工审计真实语义完成率**：排除 34%–52% 评测假阴性后，`SFT-Calibrated` 在 `live_simple` 上达 **85.00%**（领先 Baseline 77.00% 达 **+8.0%**）。 | ① Multi-Turn 绝对完成率仍仅 **12.00%**（88% 多步状态机任务依旧失败，且 $n=100$ 下 McNemar $p=0.0625$ 属边际显著）；② 原始单轮 `All-AST` 上仅 `SFT-Neg0`（80.57%）微弱高于 Baseline（80.07%，$p=0.630$ 不显著），且 `SFT-Generic` 在 `Live AST` 的 +3.85% 同样未达统计显著（$p=0.164$）。 | **有条件成立**：在真实可执行的多轮交互与去除评测伪影后的单轮语义任务上观测到正向进展，但离实用级多步代理仍有巨大鸿沟。 |
| **4. 泛化能力（Generalization under Shift）** | ① **抗候选扩容与顺序打乱**：在 +6 干扰工具+乱序压力下，Baseline 跌 -4.17%（选择率 90.8%），而 `SFT-Calibrated` 反稳在 82.50%（选择率 **98.33%**，领先 +7.5%），`SFT-Generic` 达 100% 选择率；② **未见函数名泛化**：混淆全部函数名后，`SFT-Calibrated` 保持最高工具选择率（**95.00%** vs Baseline 90.00%）且跌幅更小（-4.17% vs -5.00%）。 | ① 跨编程语言（Python 训练集 → Java/JS）呈现负迁移（`simple_javascript` 66% → 54%–64%）；② 跨拒答类型（Irrelevance 负样本 → Missing-Param 缺参场景）**零正向迁移**；③ 跨推理模式（Non-Think SFT → Think 模式）发生灾难性格式漂移。 | **特定轴向上证实泛化增强，跨模态/跨语言/跨拒答边界存在硬局限**。 |
| **5. 资源效率（Compute & Token Efficiency）** | ① **极低训练门槛**：仅微调 0.58% 参数（9.96M LoRA）、3,000 条公开数据，在消费级 Apple M5 16GB 笔记本上仅需 **~21 分钟、峰值内存 6.8 GB** 即可完成一轮完整微调；② **推理成本优势**：所有非思考 SFT 模型平均单轮输出 **53.9–58.4 tokens**（低于 Baseline 的 62.4 tokens，仅为 `Baseline-Think` 375.3 tokens 的 **1/6.7**），实现“更低延迟/token 预算下的定向能力调整”。 | 相比 `Baseline-Think`（326 题配对子集上 `Live AST` 77.14%，代价 6.0× token 且恶化 `Irrelevance` -6.3%），非思考 SFT 在单轮复杂推理参数精度上仍未追平 6× 测试时计算（test-time compute）带来的增益。 | **高性价比明确成立**，但与“测试时思考预算”呈现互补而非替代关系。 |

---

### 3.4.2 严格区分：直接观测结果、机制解释与未决问题

为保证科学严谨性，必须明确划清以下三层认知边界：

#### 一、实验直接观察到的客观结果（Direct Empirical Observations）
1. 在固定非思考模式与相同 1,886 题评测集上，**没有任何一组 3,000 条公开数据 SFT 模型在所有 BFCL 原始子项上同时严格支配（strictly dominate）Baseline**；不同数据配比对应帕累托前沿上的不同工作点。
2. 固定正向源配比并把负样本占比从 0% 调至 10%、25% 时，`Irrelevance` 单调上升（27.5% → 83.6% → 89.4%），但 `over_refusal`（4 → 11 → 45）与 `missing_optional`（35 → 73 → 80）同步单调上升。
3. 在 10% 负样本基础上仅增加通用可选参数完整性筛选（`SFT-Calibrated`），`missing_optional` 下降 45.2%（73 → 40），`overfilled_unmentioned_opt` 上升（8 → 21），Multi-Turn 宏平均由 7.0%（Baseline）/ 4.0%（Targeted）升至 12.0%，且 `live_simple` 人工审计语义准确率达 85.0%（Baseline 77.0%）。
4. 在 120 题压力测试中，`SFT-Calibrated` 在 +6 干扰工具与未见函数名混淆下工具选择率分别为 98.3% 与 95.0%（Baseline 为 90.8% 与 90.0%）；但在 81 题官方 `multi_turn_miss_param` Turn-0 上，所有 SFT 模型的正确追问率（1.2%–39.5%）均低于 Baseline（45.7%）。
5. 逐题人工审计显示，BFCL `live_simple` 上 26.3%–51.6% 的自动判错属于 schema 矛盾、标注错误或刚性字符串匹配假阴性，且足以反转模型间排名。

#### 二、对上述结果的解释与机制推断（Interpretations & Causal Mechanisms）
1. **“能力增强”与“先验校准偏移”的分离**：SFT 之所以在多候选抗干扰、并行拆分、未见工具文档选择和 Multi-Turn 执行上带来提升，是因为监督信号强化了“解析复杂工具目录、拆分多意图与多步状态延续”的结构化技能；而单轮原始 AST 的账面退化，主要源于监督微调把模型拉向了开源训练集的表面先验（`ToolACE` 的省略可选参习惯、拒答数据的保守溢出、以及 token 级正负梯度失衡），而非损害了小模型的底层语言理解能力。
2. **表面 SFT 的能力天花板**：仅靠输入-输出对的离线 SFT 倾向于学习**全局风格先验**（如“普遍少填/多填可选参数”、“工具意图匹配就必须调用”），难以在没有显式推理链或环境反馈奖励的情况下，学会精细的条件边界判断（例如区分“用户已说明该可选条件”vs“未说明”，以及区分“无合适工具”vs“工具有用但缺必填参数”）。
3. **自动静态 AST 评测的测量效度偏差**：在社区众包任务（`Live`）中，刚性字符串匹配与不规范的社区 schema 带来了系统性测量噪声，甚至会惩罚严格遵守 schema 约束的模型；因此静态 AST 分数更准确地测量的是“模型输出与基准约定的一致性”，而非纯粹的端到端工具使用能力。

#### 三、现有证据尚不能回答的问题（Unanswered Questions & Epistemic Boundaries）
1. **是否能用统一模型实现真正的“全维度帕累托支配”？** 本实验仅探索了 3,000 条离线单/多轮非思考 SFT；若采用**按 token 加权的正负配比 + 显式缺参追问负样本 + 基于查询归因的条件可选参数构造**，或结合 **RL（GRPO/PPO + 可执行环境 rule-based reward）** 与 **双模式 CoT 蒸馏**，1.7B 模型能否在不损失 `Irrelevance` 与 `Missing-Param` 的前提下同时显著超越 Baseline 的 `Non-Live`、`Live` 与 `Multi-Turn`？现有证据尚未检验。
2. **长期多步与开放环境泛化**：本作业未评测 BFCL v4 的 `Web Search`、`Memory` 与 `Format Sensitivity` 专项；在 10+ 轮真实网络搜索、工具报错恢复（error recovery）以及多模态/外部记忆管理中，小模型的瓶颈究竟是参数容量上限还是训练范式缺失，当前 4×25 题 Multi-Turn（最高仅 12%）尚无法给出定论。
3. **跨规模、跨系列与量化敏感性**：全部实验固定于 `Qwen3-1.7B` 8-bit MLX 单一模型与单一随机种子（`seed=42`）。所发现的“保守溢出效应”、“可选参数跷跷板”及“双决策边界独立性”在 0.6B/4B/8B 不同尺度、非 Qwen 架构（如 Llama/Gemma）以及不同训练随机种子下是否具有普适稳健性，仍需跨模型与多种子重复实验验证。
4. **“真假能力提升”的终极判据——可执行环境验证**：我们在 `live_simple` 上通过人工语义审计逼近了真实任务完成率，但单轮静态任务终究缺乏真实 API 执行沙箱；若接入真实可执行的端到端工具环境（如 API-Bank 或真实 REST/SQL 沙箱），人工审计中判为语义等价的参数（如 `"上海, China"` 或 `"2023-11-01T16:00:00Z"`）在实际后端接口中的真实通过率仍有待实测。

---

## 3.5 可复现材料索引（3.3 & 3.4 新增）

| 类别 | 文件路径 | 说明 |
|---|---|---|
| 数据准备与审计 | [`src/prepare_sft_3_3.py`](../src/prepare_sft_3_3.py)、[`data/sft_3_3_dataset_stats.json`](../data/sft_3_3_dataset_stats.json) | 零泄露受控扫频集（`sft_neg0/5/10/15`）与可选参数完整性筛选集（`sft_calibrated_neg10`）构造与填充率统计 |
| 训练配置与适配器 | [`configs/sft_neg0.yaml`](../configs/sft_neg0.yaml)、[`configs/sft_neg10.yaml`](../configs/sft_neg10.yaml)、[`configs/sft_calibrated_neg10.yaml`](../configs/sft_calibrated_neg10.yaml)<br>[`adapters/sft_neg0/`](../adapters/sft_neg0/)、[`adapters/sft_neg10/`](../adapters/sft_neg10/)、[`adapters/sft_calibrated_neg10/`](../adapters/sft_calibrated_neg10/) | 与 3.2 完全一致的 LoRA 配置及 MLX + 标准 HuggingFace PEFT 双格式权重与训练日志 |
| 泛化与决策压力测试 | [`src/eval_stress_test.py`](../src/eval_stress_test.py)、[`results/summary/stress_test_3_3.json`](../results/summary/stress_test_3_3.json) | 120 题分层扰动（未见函数名、+3/+6 干扰工具乱序）与 81 题官方 `multi_turn_miss_param` Turn-0 缺参判别 |
| 统计检验与人工审计 | [`src/stats_and_audit.py`](../src/stats_and_audit.py)、[`src/audit_live_simple.py`](../src/audit_live_simple.py)<br>[`results/summary/stats_significance_3_3.json`](../results/summary/stats_significance_3_3.json)、[`results/summary/bfcl_live_simple_audit_3_3.json`](../results/summary/bfcl_live_simple_audit_3_3.json) | 10,000 次 Bootstrap 95% CI、双侧精确 McNemar 检验、深层报错展开与 197 例 `live_simple` 逐题审计明细 |
| 全量对比与可视化 | [`src/plot_3_3_figures.py`](../src/plot_3_3_figures.py)、[`results/summary/full_comparison_3_1_3_2_3_3.md`](../results/summary/full_comparison_3_1_3_2_3_3.md)<br>[`results/figures/`](../results/figures/) | 8 模型 17 类完整对比总表与 4 张高清论文级分析图 |
