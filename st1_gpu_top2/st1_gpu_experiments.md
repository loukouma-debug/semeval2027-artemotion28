# SemEval-2027 Task 12 ST1 — GPU Top-2 Experiment Log

Target leaderboard benchmarks (ST1 Dev):
- **#3 (`ykelet`)**: `0.6611` Multimodal F1-Macro (`0.6421` Text, `Δ_fus = +0.0190`)
- **#2 (`Cathy Nguyen`)**: `0.8073` Multimodal F1-Macro (`0.8166` Text, `Δ_fus = -0.0093`)
- **#1 (`hobbychen`)**: `0.8520` Multimodal F1-Macro (`0.6957` Text, `Δ_fus = +0.1563`)

| Timestamp (UTC) | Run | Family | 5F-CV Text F1 | 5F-CV Multi F1 | Dev Text F1 | Dev Multi F1 | Δ_fus | African-11 F1 | Decoy Agreement | McNemar p | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | `loukouma_cpu_prov3` | CPU Baseline (`st1/`) | 0.5797 | 0.5897 | 0.5886 | 0.5990 | +0.0103 | 0.5640 | 100.00% | 8.59e-05 | Verified CPU baseline (0 GPUs, 19/28 langs win) |
