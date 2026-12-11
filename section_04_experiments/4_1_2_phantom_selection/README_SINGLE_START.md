# Section 4.1.2 — Single-start offline phantom fitting

Corresponds to Table 3. Other files in this section cover the initialization comparison and public-context anchor experiments (Tables 4–5).

```bash
python section_04_experiments/4_1_2_phantom_selection/run_single_start.py --device cpu
```

The recorded setting is dimension 2, 10 agents, 2 facilities, and seeds 0, 1, and 2. Each public group receives two phantoms initialized near the 1/3 and 2/3 coordinates, with the original report-independent perturbations. Adam uses learning rate 0.03, batch size at most 128, and 500 updates; validation chooses the saved phantoms. The PP-PGM rule and public partition are frozen during terminal deviations.

The PRNN comparator reuses the same `runs/main/d2_n10_k2/` checkpoints when available. If absent, the runner first trains those representative main cases with the recorded 1,000-update budget. New phantom results go to `runs/phantom/`; archived values remain under `results/reference/phantom/`.

`--device mps` uses the recorded training backend on a supported Mac; `--output` selects another shared run root. Change exploratory budgets only through the lower-level runner and use a separate output directory.
