# Section 4.1.1 — Main two-dimensional benchmark

Corresponds to Tables 1–2 and Appendix B Tables 8–10. Training settings also contribute to Table 7.

```bash
python section_04_experiments/4_1_1_main_benchmark/run.py --device cpu
```

The recorded protocol uses dimension 2; 5, 8, 10, or 15 agents; 1, 2, or 3 facilities; seeds 0, 1, and 2. Each case uses 2,000/256/300 training/validation/test profiles and 1,000 PRNN updates with batch size 64. Terminal evaluation checks 128 profiles, all agents, 32 random reports, corners, and four gradient starts with 50 steps where applicable.

Outputs are written to `runs/main/`; archived numerical results remain under `results/reference/main/`. Use `--device mps` on a supported Mac to match the recorded training backend. `--output` chooses another output root. These section entry points fix the recorded budgets; exploratory changes are available through `src/run_experiments.py --help` and should use a separate output directory.
