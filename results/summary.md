# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.11 | 0.08 | 1.00 | 946 | 16215 | live |
| base-tool-few | tool | few | 0.30 | 0.27 | 1.00 | 1919 | 13245 | live |
| base-sql-few | sql | few | 0.29 | 0.17 | 0.73 | 471 | 1748 | live |
| adapted-tool-zero | tool | zero | 0.98 | 0.95 | 1.00 | 1054 | 3441 | live |
| adapted-sql-few | sql | few | 0.43 | 0.37 | 0.99 | 471 | 1179 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.2667,
  "adapted": 0.95
 },
 "tokens_per_solved": {
  "base_best": 13245,
  "adapted": 3441
 },
 "regression": {
  "contract": "sql",
  "base": 0.1667,
  "adapted": 0.3667,
  "delta": 0.2
 }
}
```
