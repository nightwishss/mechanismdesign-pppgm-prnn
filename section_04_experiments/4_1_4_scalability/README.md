# Section 4.1.4 — Two- and three-dimensional scale examples

Corresponds to Table 12 and the numerical training histories used in the large-instance discussion. Training settings contribute to Table 7; image files are not included.

```bash
python section_04_experiments/4_1_4_scalability/run.py --device cpu
```

The recorded cases are (dimension, agents, facilities) = (2, 50, 5) and (3, 100, 10). Both use seed 0, batch size one, and 2,000/256/300 data splits. PRNN uses 1,000 and 1,200 updates respectively. Terminal evaluation checks 128 profiles and a fixed set of 20 agents, with the same four-start, 50-step search and independent candidates used in the main protocol.

Outputs go to `runs/scale/`; the saved numerical results and training histories are in `results/reference/scale/`. These are one-seed scale examples. Use `--device mps` on a supported Mac or `--output` for another run root. Budget changes require the lower-level runner and a separate output directory.
