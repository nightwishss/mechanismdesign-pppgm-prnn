# Section 3 — PRNN implementation

`src/core.py` contains the attention-based mechanism, Gaussian deviation policy, alternating training, checkpoint I/O, and independent unilateral-deviation evaluation. The numerical source is unchanged from the implementation that produced the recorded experiments.

Run a short installation and end-to-end check:

```bash
python section_03_prnn/smoke_test.py --device cpu
```

This invokes the original three-update smoke protocol: a representative two-dimensional main case, the single-start phantom fit, the two one-dimensional learning comparisons, and the search-strength check. Outputs go to `runs/smoke/`. They are software checks, not replacement results for the reported experiments. `--output /path/to/temporary/run` changes the parent output directory.
