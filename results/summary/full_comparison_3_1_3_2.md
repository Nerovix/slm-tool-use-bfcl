# BFCL v4 Evaluation Comparison

| Category | Eval N | baseline_nothink | sft_generic_nothink | sft_targeted_nothink | baseline_think | sft_targeted_think |
|---|---:|---:|---:|---:|---:|---:|
| `simple_python` | 400 (full) | 92.25% | 89.25% | 82.25% | 97.50% | 67.50% |
| `simple_java` | 100 (full) | 63.00% | 60.00% | 62.00% | — | — |
| `simple_javascript` | 50 (full) | 66.00% | 54.00% | 56.00% | — | — |
| `multiple` | 200 (full) | 92.50% | 93.00% | 88.50% | 90.00% | 62.50% |
| `parallel` | 200 (full) | 82.00% | 81.00% | 76.00% | 85.00% | 62.50% |
| `parallel_multiple` | 200 (full) | 75.50% | 82.00% | 77.50% | 80.00% | 52.50% |
| `irrelevance` | 240 (full) | 86.25% | 0.42% | 92.50% | 90.00% | 85.00% |
| `live_simple` | 100 (/258) | 65.00% | 69.00% | 62.00% | 83.33% | 43.33% |
| `live_multiple` | 120 (/1053) | 62.50% | 64.17% | 55.00% | 72.50% | 37.50% |
| `live_parallel` | 16 (full) | 62.50% | 68.75% | 50.00% | — | — |
| `live_parallel_multiple` | 24 (full) | 58.33% | 70.83% | 79.17% | — | — |
| `live_irrelevance` | 120 (/884) | 80.83% | 4.17% | 83.33% | 72.50% | 77.50% |
| `live_relevance` | 16 (full) | 81.25% | 100.00% | 81.25% | 81.25% | 81.25% |
| `multi_turn_base` | 25 (/200) | 4.00% | 0.00% | 4.00% | — | — |
| `multi_turn_miss_func` | 25 (/200) | 0.00% | 0.00% | 0.00% | — | — |
| `multi_turn_miss_param` | 25 (/200) | 12.00% | 0.00% | 8.00% | — | — |
| `multi_turn_long_context` | 25 (/200) | 12.00% | 0.00% | 4.00% | — | — |

## Aggregates & Diagnostic Metrics

| Metric | baseline_nothink | sft_generic_nothink | sft_targeted_nothink | baseline_think | sft_targeted_think |
|---|---:|---:|---:|---:|---:|
| Non-Live AST (Official 4-group unweighted, FULL) | 80.94% | 80.94% | 77.19% | — | — |
| Live AST (Subset micro) | 63.08% | 66.92% | 59.62% | 77.14% | 40.00% |
| Irrelevance (Macro: Non-Live + Live subset) | 83.54% | 2.29% | 87.92% | 81.25% | 81.25% |
| Multi-Turn (Subset macro, 4x25) | 7.00% | 0.00% | 4.00% | — | — |
| Output Parseable Rate (AST callable) | 98.09% | 99.65% | 96.81% | 97.39% | 84.35% |
| Tool Selection Accuracy (AST callable) | 93.48% | 96.45% | 93.48% | 94.78% | 65.22% |
| Arg Accuracy | Tool Correct (AST callable) | 85.66% | 83.09% | 80.27% | 89.45% | 84.00% |
| Unnecessary Call Rate (Irrelevance, lower=better) | 15.56% | 98.33% | 10.56% | 18.75% | 18.75% |
| Avg Output Tokens (Single-Turn) | 62.4 | 56.6 | 56.8 | 375.3 | 327.7 |
