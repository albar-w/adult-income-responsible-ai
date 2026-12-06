# Reproducibility closeout evidence — 1 December 2026

[summary.json](summary.json) preserves full-precision metrics, complete installed
package manifests, ordered-split hashes, every Q3 oracle tree fingerprint, mixture
weights, probability/prediction hashes, LP statuses and execution-coverage checks.
It contains no source-row IDs, per-row records/predictions, model binaries, personal
environment paths or raw language records. Original full-detail evidence remains
unchanged under ignored `results/repro_followup_20261201/`; raw result SHA-256 values
bind the reviewed projection to those local records. The observer did not alter LP
arguments or results. Only grid worker count changed in original notebook source.

Scientific source: `57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b`.
Two current-stack fresh-kernel runs executed all 45 original code cells and fitted
models anew. Their complete fingerprints, mixture probabilities and metrics match.
Q1 agrees with saved outputs; Q3 does not. Prior inference-only publication checks
are distinct from the separate historical fresh-install training reproduction.

| Stack | Q3 accuracy | Q3 F1 | Test intersection DPD |
|---|---:|---:|---:|
| Saved notebook (rounded) | .803163 | .512918 | .093954 |
| Current stack, two fits | .8057730692461231 | .5242572395637458 | .10941558441558442 |
| Only SciPy 1.16.3 / HiGHS 1.8.0 | .8057730692461231 | .5242572395637458 | .10941558441558442 |
| Only sklearn 1.7.2 | .8051589129433441 | .52275291462956 | .10941558441558442 |

Current stack: Python 3.12.14/macOS 26.5 ARM64, NumPy 2.5.5, pandas 3.1.1,
SciPy 1.18.1/HiGHS 1.12.0 (`highs-ds`), sklearn 1.9.1, Fairlearn .15.0.
Each alternate stack had one full execution. The sklearn contrast demonstrates
fairness-path sensitivity; neither contrast identifies the cause of Albar's saved
output. His Python 3.14.6 metadata and inconsistent execution counts are provenance
clues only. No missing modelling seed was found. All further environment experiments
wait for his actual specification.

The existing Q6 baseline tree matches the fresh Q1 fingerprint exactly. Q6 explains
Q1/Q4 trees, not the Q3 mixture. No scientific deliverable was regenerated here.
Historical prose overstated the grid: **224 candidates, 1,120 fold fits plus refit**
is verified from the parameter product and 224 saved CV-result rows. The narrow
documentation correction does not change model selection or numerical evidence.
