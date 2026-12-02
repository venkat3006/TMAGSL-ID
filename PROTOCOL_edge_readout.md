# Follow-up experiment on NF-ToN-IoT-v3: edge readout

Written on 2026-11-30, before any edge-readout run on this dataset.

## Status of this experiment
It is a **post-hoc follow-up**. The test results of the original (node-readout) runs had already been seen, and they motivated it.
It must be reported as such, next to the original results, which remain unchanged.

## Single change
The classifier head also receives the features of the flow being classified, through the existing `shortcut` branch of `gsl.py`
(`--readout edge`). Original: logit = MLP([h_i, h_j]). Follow-up: logit = MLP([h_i, h_j, ReLU(W x_ij)]).

## Fixed in advance
- Applied to all seven graph models of the original comparison, not only TMAGSL-ID.
- MLP (no graph) and Random Forest already see per-flow features; their original results are reused.
- Same split, views, seeds (1000 + 17i, i = 0..9), loss, optimiser, epochs, checkpoint rule and threshold rule.
- One short check (TMAGSL-ID, seed 1000, 2 epochs, training and validation data only) to confirm that the code runs and fits in memory.
  No setting is changed on the basis of its scores.
- All 70 runs are then made once and all are reported, whether the results are better or worse.
- No further change is made after seeing the new test results.

## Primary comparisons
1. TMAGSL-ID edge readout against TMAGSL-ID node readout (Welch test on F1).
2. TMAGSL-ID edge readout against every other model (Welch test, Holm correction), as in the original analysis.
