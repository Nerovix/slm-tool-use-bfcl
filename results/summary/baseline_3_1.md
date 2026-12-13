# BFCL v4 Evaluation Comparison

| Category | Eval N | baseline_nothink | baseline_think |
|---|---:|---:|---:|
| `simple_python` | 40 (/400) | 92.25% | 97.50% |
| `simple_java` | 100 (full) | 63.00% | — |
| `simple_javascript` | 50 (full) | 66.00% | — |
| `multiple` | 40 (/200) | 92.50% | 90.00% |
| `parallel` | 40 (/200) | 82.00% | 85.00% |
| `parallel_multiple` | 40 (/200) | 75.50% | 80.00% |
| `irrelevance` | 40 (/240) | 86.25% | 90.00% |
| `live_simple` | 30 (/258) | 65.00% | 83.33% |
| `live_multiple` | 40 (/1053) | 62.50% | 72.50% |
| `live_parallel` | 16 (full) | 62.50% | — |
| `live_parallel_multiple` | 24 (full) | 58.33% | — |
| `live_irrelevance` | 40 (/884) | 80.83% | 72.50% |
| `live_relevance` | 16 (full) | 81.25% | 81.25% |
| `multi_turn_base` | 25 (/200) | 4.00% | — |
| `multi_turn_miss_func` | 25 (/200) | 0.00% | — |
| `multi_turn_miss_param` | 25 (/200) | 12.00% | — |
| `multi_turn_long_context` | 25 (/200) | 12.00% | — |

## Aggregates & Diagnostic Metrics

| Metric | baseline_nothink | baseline_think |
|---|---:|---:|
| Non-Live AST (Official 4-group unweighted, FULL) | 80.94% | — |
| Live AST (Subset micro) | 63.08% | 77.14% |
| Irrelevance (Macro: Non-Live + Live subset) | 83.54% | 81.25% |
| Multi-Turn (Subset macro, 4x25) | 7.00% | — |
| Output Parseable Rate (AST callable) | 98.09% | 97.39% |
| Tool Selection Accuracy (AST callable) | 93.48% | 94.78% |
| Arg Accuracy | Tool Correct (AST callable) | 85.66% | 89.45% |
| Unnecessary Call Rate (Irrelevance, lower=better) | 15.56% | 18.75% |
| Avg Output Tokens (Single-Turn) | 62.4 | 375.3 |
