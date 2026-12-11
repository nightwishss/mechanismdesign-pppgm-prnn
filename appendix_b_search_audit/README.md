# Appendix B — Search-strength comparison

Corresponds to Table 11.

```bash
python appendix_b_search_audit/run.py --device cpu
```

The check uses the representative (dimension, agents, facilities) = (2, 10, 2) PRNN checkpoints for seeds 0, 1, and 2. It reuses `runs/main/d2_n10_k2/` or trains the missing checkpoints with the recorded main-case budget.

Weak search starts at truthful reporting, with 50 gradient steps of size 0.1. Strong retains the elementwise maximum of Weak and the main multistart protocol (four starts, 50 steps of size 0.05, independent candidates, and corners). Consequently Strong cannot discard a gain found by Weak. Main result tables report the multistart protocol alone, not this union.

Outputs go to `runs/regret_audit/`; archived arrays and summaries are in `results/reference/regret_audit/`. `--device mps` and `--output` are supported. For exploratory budgets, invoke `src/run_experiments.py --suite evaluate` with a separate output directory.
