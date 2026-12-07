> Historical record from the earlier edition. Current binary-age results, blockers and commands: [final integration audit](FINAL_INTEGRATION_AUDIT.md), [presentation guide](PRESENTATION_GUIDE.md), and [reproduction README](../../explainability/README.md). Historical values below are preserved, not current presentation results.

# Final team experiment protocol

This is the acceptance protocol for a new scientific edition. Current `57c0b28`
Q6/Q7 deliverables remain unchanged. Further environment comparisons wait for
Albar's actual environment specification.

1. **Agree inputs before fitting.** Record the full upstream commit, data SHA-256,
   ordered split IDs and labels, shared Age edges/labels/inclusivity, fold-local
   supervised preprocessing policy, true audit groups, RR joint domain, epsilon
   budgets and RNG draw order. Do not select these on test results. Upstream
   authors own official methodology changes.
2. **Freeze the actual kernel environment.** Start in a new venv; record
   `sys.executable`, `sys.version`, OS/architecture, complete package manifest,
   `pip check`, sklearn/numeric build configuration and bundled HiGHS version.
   Concrete existing reference: Python 3.12.14 with
   `requirements-explainability.lock.txt` (NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1,
   sklearn 1.9.1, Fairlearn .15.0, SHAP .54.1). This is our validated stack, not a
   reconstruction of Albar's historical environment. Agree a reference platform
   or container/wheel digest if portability matters. Record every intended delta.
3. **Run twice from empty state.** Restart the kernel, clear outputs and Run All,
   including tuning, every fairness candidate and final refits, without loading
   fitted caches. Use new empty result directories for each run. Record workers,
   folds/scoring, best parameters, selection/fallback path, sensitive-group support,
   EG defaults/termination diagnostics, oracle tree fingerprints and mixture
   weights. Q1's current grid is 224 candidates × 5 folds = 1,120 fold fits plus
   refit. Repeated seeded prediction is an additional check, not a training check.
4. **Compare before acceptance.** Preserve split/schema hashes, fitted transformer
   mappings, model fingerprints, probability/prediction hashes, and full-precision
   validation/test metrics for both runs. Check pipeline/adapter predictions and
   SHAP additivity. Inspect differences before accepting rounded metrics. Define
   cross-platform numerical tolerances in advance; do not silently substitute
   approximate results. Constraint bounds do not guarantee held-out parity.
5. **Validate and release a new edition.** Run the full tests and disclosure guards,
   compare newly computed aggregates to their actual inputs, and review figures
   and scientific claims. Keep row-level records, true-sensitive audit artifacts,
   models, raw language payloads and transcripts private. Record semantic reviewer
   judgments separately from automatic checks. Archive old editions; publish only
   reviewed aggregate evidence. Do not relabel old outputs or reuse acceptance rates.

## Artifacts to regenerate after final Age/model agreement

| Area | Required new artifacts |
|---|---|
| Upstream Q1/Q3/Q4 | Official fits and selected settings; split/label/schema manifests; true audit groups; regenerated private responses/count estimates; fitted encoders and models; fairness metrics. Include affected Q5/Q8 and sustainability results through their owners. |
| Extraction | New `team_inputs` runtime snapshots, baseline/private bundles, execution manifests, `alignment.json`, model fingerprints and source provenance. Update explicit adapter contracts if notebook objects or schemas change. |
| Q6 aggregates | All four-budget confidence/error/FP/FN tables, threshold summaries, Age/Sex/both restorations, probability/confidence deltas, introduced/corrected errors and baseline error overlaps; `five_condition_metrics`, `private_thresholds_and_restorations`, `baseline_private_comparison`, epsilon summaries/stratified summaries and fixed-model checks. |
| Q6 SHAP and visuals | Encoded/grouped SHAP and additivity checks; importance and SHAP/restoration comparisons; global sample SHAP; diagnostics, confusion/reliability tables and figures; selected cases, complete local casebook and seven illustrations/waterfalls where eligible cases exist. Do not force the historical case count. |
| Q7 structured evidence | All model/condition/audience payloads, case selections, provenance and deterministic summaries from the new Q6 evidence. Reassess the historical 18+4 case policy; do not treat reused reserved cases as new independent evaluation. |
| Q7 generated language | Fresh prose/fact-selection outputs, source/fallback labels, raw local records, automatic evaluations, independent semantic judgments and new aggregate acceptance rates. Freeze model checkpoint/quantization/runtime, prompt/schema hashes and generation settings. Historical transcripts remain historical. |
| Reader deliverables | New report tables/claims; all three canonical walkthroughs and three sanitized executed review editions; source/evidence paths, hashes/count guards, handover/README references. Read the actual newly generated aggregates rather than the old committed CSVs. Preserve every old edition. |

Scope follows dependencies: a Q3-only mixture change does not by itself require
rerunning Q1/Q4 tree-based Q6 or their Q7 payloads. Updating the shared Age definition
or Q1/Q4 models does. Q5's randomized mixtures require an agreed mixture-level
explanation method; explaining one component with TreeSHAP is not supported here.
