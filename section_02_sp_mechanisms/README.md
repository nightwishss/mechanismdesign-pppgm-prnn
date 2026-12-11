# Section 2 — Public-partition median mechanisms

Implementation: `src/core.py`, especially `PublicPartitionMedian`. The influence groups are fixed by a public seed; each facility is computed from its group's reports and fixed phantoms using the fixed lower-median convention. Each agent's cost uses the closest facility.

Run the mechanism and incentive checks from the repository root:

```bash
python section_02_sp_mechanisms/verify.py
```

The tests cover coordinate-wise medians on a finite two-dimensional grid, fixed public grouping, single-agent deviations evaluated at true locations, and the one-dimensional reference mechanisms. They are implementation checks; they do not replace the mathematical proofs.

The three numerical counterexamples can also be checked with exact rational arithmetic:

```sh
python section_02_sp_mechanisms/check_counterexamples.py
```
