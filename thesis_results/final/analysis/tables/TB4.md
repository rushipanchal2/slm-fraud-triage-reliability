**TB4.** Run reliability from the event log and per-condition run metadata (appendix; robustness B4).

| dataset | workers | shard claims | stage starts | stages done | stage failures | failure types | stage pauses (quota/time) | keep-alive failures | quality warnings | condition runs | code commits used | model digests | first run start | last run end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elliptic | two notebook workers | 2 | 8 | 8 | 0 | — | 0 | 5 | C3a ×1; C3d ×1; O1 ×1; O2b ×1; O2d ×1; G0val ×1; G1val ×1; G0 ×1; G1 ×1 | 26 | 3 | gemma3:4b=a2af6cc3eb7f; hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M=835c4e71a3ac | 2026-10-04 04:45 | 2026-10-05 16:40 |
| ieee | two notebook workers | 5 | 15 | 8 | 6 | pilot: ZeroDivisionError ×6 | 1 | 3 | G0val ×1; G1val ×1; G0 ×1; G1 ×1 | 26 | 3 | gemma3:4b=a2af6cc3eb7f; hf.co/unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M=835c4e71a3ac | 2026-10-04 03:04 | 2026-10-05 12:47 |
