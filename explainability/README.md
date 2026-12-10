# Q6/Q7: running and reproducing the final results

The final entry point is [notebooks/Q6_Q7_integration.ipynb](../notebooks/Q6_Q7_integration.ipynb).

## Install and run frozen replay

From the repository root, create a Python environment and install dependencies:

```sh
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements-explainability.lock.txt
python -m pip check
python -m explainability.final_walkthroughs --execute
```

The execution helper saves outputs in the submitted notebook. Alternatively, open the notebook in Jupyter or VS Code, select the installed environment's Python kernel, and Restart and Run All. It works with a kernel started in the repository root or `notebooks/`. To save a separate executed copy, use `--output /path/to/copy.ipynb`.

Keep `ANALYSIS_MODE="frozen"`, `RUN_FRESH_LLM=False` and `Q7_PRIVATE_REPLAY_DIR=None` for public replay. No dataset, fitted model, private generation record, API key or network request is required. Q6 reads public aggregate tables and figures; Q7 checks prompt hashes and displays published summaries and four selected user-view excerpts. Frozen replay presents saved results; it does not rebuild models or independently verify every original experiment.

The lock records Python 3.12.16 on macOS ARM64, including platform-specific `appnope`. For another platform, `requirements-explainability.txt` is the broader specification. Exact cross-platform installation and bitwise reproduction have not been established.

## Q1/Q4 relationship and interpretation

The source edition is `c54a412`: `ProjectNotebook.ipynb` and `Question04_Privacy.ipynb` are byte-identical on inspected main `c75989c`. Q6 uses the actual Q1 final baseline and Q4 final train-plus-validation trees at epsilon 1, 2, 3 and 5. Q3's randomized fairness mixture and Q5/Q8 models are not inputs.

Age is exactly **≤37/>37**, using Q1's training median. Q1's supervised threshold trial at 33 is overwritten before fitting. The ordered seed-42 stratified train/validation/test sizes are 20,838/5,210/6,513. Q4 uses randomized response on four joint Age/Sex categories, one epsilon per pair, with RNG draws in order 3,1,2,5. Q1 fits its encoder before inner CV; that upstream vocabulary exposure is retained.

High confidence is predicted-class probability ≥0.90, with 0.80/0.95/0.99 sensitivity checks. At epsilon 3 there are 909 test errors and 115 high-confidence errors (12 FP, 103 FN). All 115 are also Q1 errors. Restoring both original sensitive inputs corrects 0/115; inference noise raises wrong-class probability in 10, lowers it in 2 and leaves it unchanged in 103. Across the whole test set, joint restoration corrects 22 errors and introduces 26.

TreeSHAP reconstructs P(>50K), using a tree-path-dependent reference and summing encoded contributions by source feature. Fixed-model restorations change Age/Sex/both without refitting. Q1/Q4 comparisons also change training and model selection. Confidence is uncalibrated; correlated proxies and reference choice affect attributions. Selected illustrations do not estimate population frequencies, and neither SHAP nor restoration establishes real-world causality. Sampled-global importance uses a separate 256-row sample per epsilon.

## Existing fitted objects: no retraining

Only load joblib objects produced and trusted by you; loading them can execute code. In notebook configuration select `ANALYSIS_MODE="fitted"` and set `TRUSTED_INPUTS_DIR` to an existing input directory, relative to the repository root or absolute locally. The loader requires `baseline_runtime.joblib`, `privacy_runtime.joblib`, `execution_manifest.json` and `alignment.json`. It checks source identity and the final edition's alignment metadata, then recomputes Q6 and deterministic Q7 from the original fitted objects. No fitting or new privacy draws occur. Fresh LLM generation remains disabled.

## Rebuild upstream models and reproduce the analysis

This separate procedure **trains models**. Choose a new output directory; do not overwrite the frozen run. Download `adult.data` as described in the root README and verify SHA-256 `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`.

```sh
python -m explainability.team_inputs --source-commit c54a412 --output results/reproduction_NEW/inputs
python -m explainability.team_experiments --inputs results/reproduction_NEW/inputs --output results/reproduction_NEW/analysis --evidence results/reproduction_NEW/evidence
python -m explainability.walkthrough_data --team-root results/reproduction_NEW --local results/reproduction_NEW/walkthrough --evidence results/reproduction_NEW/evidence
```

Then use fitted mode with `TRUSTED_INPUTS_DIR=Path("results/reproduction_NEW/inputs")`. Disposable upstream notebook copies are executed; teammates' notebooks remain unchanged. Every Q4 cell and Q1/Q3 cells before Q2 hardware measurements are included. Only grid workers are capped at two. Source-only exports record hashes and a declared commit without Git verification.

`final_reproduction.json` and `repeated_analysis.json` document two earlier same-stack training runs, not training performed by frozen replay. Q3's stored fairness bound differs from repeated fits (0.05 versus 0.025); Q3 supplies no explained tree. Fitted mode verifies edition-specific claims and rejects changed experimental outcomes instead of silently reusing the published conclusions.

## Q7 evidence, fallback and review

The selected evaluation has 12 primary, six extension and four reserved views: 16 auditor and six user views. Purposes and audience views overlap; these are not 22 independent people or a random population sample.

- Free prose: **22 attempts → 9 automatic passes → 7 retained after coding-assistant factuality review**. Thirteen automatic rejections plus two additional semantic rejections produce **15 labeled deterministic fallbacks**.
- Separately, Gemma makes **22/22 valid bounded fact selections**, followed by deterministic wording. Templates require no LLM.
- Independent human review is **pending**. Lexical acceptance is not semantic proof. The prompt requests 140 words and at most two features; the preserved length gate allows 180 words, and some retained prose violates the two-feature style request. The 7/22 result is not full prompt compliance or human approval.

The notebook preserves original `SYSTEM` and `FACT_SYSTEM` prompts and checks their published hashes. `language_c54a412/runtime.json` identifies the original Gemma checkpoint checksum, quantization and serving stack. `user_excerpts.json` contains four selected user-view prose/delivered/bounded excerpts and their existing deterministic templates; it is not the full evaluation sample. Original generations and delivered fallbacks are labeled separately. No fresh generation is required; any new generation would be a separate edition requiring its own factuality review.

For data holders, optional private replay uses preserved `comparison_records.json` and `assistant_review.json` with published checksum checks. `python -m explainability.human_review` builds an offline review packet from local `results/language_c54a412/comparison_records_reviewed.json`; all human decisions begin Pending. Keep the packet, full payloads, row IDs, snapshots and original/noisy values out of Git. Local serving and field removal do not establish anonymization or formal privacy.

A coding assistant helped prepare the implementation and performed the recorded factuality review. The student remains responsible for interpretation. Preserve the local-Gemma-use, fallback and coding-assistant-review disclosures in the report. Repository evidence does not establish a complete account of all development-time AI assistance.
