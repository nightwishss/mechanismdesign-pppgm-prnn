# Section 4.1.2 — Phantom selection

Three related experiments share the closest-facility social-cost objective:

1. `run_single_start.py`: two free phantoms per group fitted from a symmetric
   initialization, compared with the no-phantom rule and PRNN (Table 3).
2. `uniform_initialization/`: three initializations with shared data and minibatches;
   validation selects the checkpoint and method before testing (Table 4).
3. `context_anchors/`: directional quantiles, fixed corners, a twelve-parameter
   affine anchor predictor, and repeated-anchor medians (Table 5).

The contextual model is fitted separately in the stable and translated scenarios.
Its predictor observes the public direction, not the hidden common translation.
Current reports adjust locations through the fixed public-partition median layer.

The selected phantom parameters and public context are held fixed in every
unilateral-deviation comparison. See each subdirectory for exact budgets, saved
numeric parameters and replay instructions.
