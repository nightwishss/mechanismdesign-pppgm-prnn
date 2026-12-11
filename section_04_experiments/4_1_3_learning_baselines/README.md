# Section 4.1.3 — One-dimensional learned mechanisms

Corresponds to Table 6. Training settings also contribute to Table 7.

```bash
python section_04_experiments/4_1_3_learning_baselines/run.py --device cpu
```

The recorded protocol compares PRNN, MoulinNet, RegretNet-nm, training-selected fixed ranks, fitted constant facilities, a fixed dictatorial rule, and phantom-free PP-PGM. It uses dimension 1, 5 agents, 2 or 3 facilities, and seeds 0, 1, and 2. Training uses 2,000 profiles, validation 256, testing 300, and 1,000 network updates. Fitted constant facilities use 300 updates.

MoulinNet and RegretNet-nm in `src/learning_baselines.py` are the documented PyTorch reference implementations used for this comparison, rather than the original authors' TensorFlow code. All methods use the common terminal cost and unilateral-gain definitions.

Outputs go to `runs/learning/`; archived values remain in `results/reference/learning/`. `--device mps` and `--output` are supported. Exploratory budgets are available through `src/run_experiments.py --help`; keep them in a separate output directory.
