**TB3.** Output cap (max_tokens = 250) and prompt-truncation checks from the automatic audit (V7/V8; appendix; robustness B3).

| dataset | condition | check | count | level |
|---|---|---|---|---|
| ieee | C2a | V8 output at max_tokens | 101 | WARN |
| ieee | C2aval | V8 output at max_tokens | 86 | WARN |
| ieee | C3a | V8 output at max_tokens | 203 | WARN |
| ieee | O2a | V8 output at max_tokens | 133 | WARN |
| elliptic | C2a | V8 output at max_tokens | 83 | WARN |
| elliptic | C2aval | V8 output at max_tokens | 62 | WARN |
| elliptic | C3a | V8 output at max_tokens | 165 | WARN |
| elliptic | O2a | V8 output at max_tokens | 113 | WARN |
| all | all | V7 prompt truncation (> 0 turns near the 4,096-token context) | 0 | none |
