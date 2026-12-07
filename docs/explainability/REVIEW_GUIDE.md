> Historical record from the earlier edition. Current binary-age results, blockers and commands: [final integration audit](FINAL_INTEGRATION_AUDIT.md), [presentation guide](PRESENTATION_GUIDE.md), and [reproduction README](../../explainability/README.md). Historical values below are preserved, not current presentation results.

# What to open in VS Code

Start with [TEAM_HANDOVER.md](TEAM_HANDOVER.md) for current clean-install commands,
no-LLM structured evidence preparation, upstream-change adapters and known limits.
The independent fresh-install/reproduction check is linked there. Historical test
counts below describe their original review, not the latest handover suite.

For **online reading without setup**, open the executed review editions:
[01 Project/Age](../../notebooks/review/01_Project_and_Age_executed.ipynb),
[02 Exercise6/SHAP](../../notebooks/review/02_Exercise6_Results_executed.ipynb),
[03 Exercise7/language](../../notebooks/review/03_Exercise7_Language_executed.ipynb).
Their [disclosure/regeneration policy](../../notebooks/review/README.md) explains
the limited excerpts and independent human-review procedure. These are an explicit
publication exception; canonical sources below remain output-free.

Select the project Python environment as the notebook kernel; create `.venv` from
the lockfile as described in TEAM_HANDOVER.md.
No global kernel registration or personal configuration is required.

1. **`notebooks/01_Project_and_Age.ipynb`** — architecture, actual baseline/fairness
   and privacy results, generalized randomized response, controlled Age metrics,
   bootstrap intervals, support counts and common-versus-native fairness groups.
2. **`notebooks/02_Exercise6_Results.ipynb`** — performance/confusion matrices,
   confidence/calibration diagnostics, thresholds, grouped SHAP, real FP/FN
   waterfalls, all restoration outcome types, and checked baseline denominators.
3. **`notebooks/03_Exercise7_Language.ipynb`** — all structured inputs, old and
   repeated free-prose outputs, automatic/manual decisions, fallbacks and bounded
   fact-selection responses. Understand the difference between selected facts
   with deterministic wording and unrestricted LLM-authored prose.

The canonical notebooks have empty outputs; the separate review editions retain
publication-reviewed outputs. Run them locally; the original
notebooks remain untouched. Full-detail execution writes copies under
`results/walkthrough_notebooks/`; those copies contain auditor-only material. Do not
commit full-detail execution copies or raw case records.

Then inspect these files:

- `evidence/age_57c0b28/TEAM_AGE_SUMMARY.md`: validation results and methodological limitations. `AGE_METHOD_AUDIT.md` gives exact original code references.
- `report_draft.txt`: current Q6/Q7 report plus the separate exploratory Age and
  language-refinement sections. Prior reports are preserved under `reports/`.
- `language_quality_review.md`: before/after rates, taxonomy, validator misses,
  false positives and readability limits.
- `integration.txt`: upstream integration contracts; rerun matrix.
- `PR_DESCRIPTION.md`: description of [draft PR #2](https://github.com/albar-w/adult-income-responsible-ai/pull/2).

## Code reading order

`analysis.py` is the scientific core: alignment, probability ordering, restorations,
thresholds, SHAP and baseline comparison. `team_inputs.py` extracts actual fitted
objects without changing teammate methodology; `team_experiments.py` orchestrates
them. `age_experiment.py` is a separate validation-only exploration.
`language.py` preserves the original prose interface; `grounded_language.py` adds
bounded selection. `walkthrough_data.py` reads saved predictions and adds plots
without training. `build_walkthroughs.py` creates/executes educational copies.

## Committed versus local evidence

Committed: Python code/tests, dependency files, source-only notebooks, report and
review notes, separate executed review projections, aggregate counts/metrics/support, bootstrap results, privacy-channel
probabilities, global/error-group SHAP means, aggregate figures and provenance.

Local only: Adult download; fitted model/runtime joblib files; row IDs; per-row
predictions, true/noisy sensitive values, interventions and attributions; local
waterfalls; raw LLM payloads/responses, detailed manual casebooks; full-detail executed notebooks;
temporary source-only export and logs. These stay under ignored `results/` or a
temporary directory. The original teammate notebooks retain their existing outputs.

## Reproduction

Use TEAM_HANDOVER.md for the current safe, versioned replay procedure. The historical
workflow below uses default output paths; it should run only in an isolated checkout
to avoid replacing frozen evidence. From repository root, using Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-explainability.lock.txt
python -m pytest -q
python -m explainability.age_experiment --data /path/to/adult.data
python -m explainability.team_inputs
python -m explainability.team_experiments
python -m explainability.walkthrough_data
python -m explainability.build_walkthroughs --execute
```

Place/link the dataset as `adult.data` for the original notebook loader. For a
source-only export without `.git`, pass `--source-commit` to `age_experiment` and
`team_inputs`; its provenance explicitly says the commit is declared rather than
verified against Git blobs. Both workflows record notebook/data checksums.

`python -m explainability.source_only_check` already verified an isolated source
tree without `.git` or cached results: full actual notebook fits, all four Age
options, analysis/diagnostics, notebook execution and 45 passing tests. Metrics
matched at 1e-12. It reused the locked Python installation; it was not a fresh
package-install test and made no external network or LLM generation request. See its aggregate JSON.

Local LLM reproduction requires LM Studio with the model downloaded and loaded:

```sh
python -m explainability.language_comparison
```

This reruns methods B/C; manual review must be repeated for new output. Preserve
existing files first or set new `--output`/`--evidence` directories. The full
development sequence used the archived pilot records followed by the final
required-field schema and four reserved cases; the saved raw records provide the
exact historical comparison without pretending a fresh run is identical.

Do not rerun or refit official models merely to read these notebooks. The committed review editions can be read without local artifacts. After an approved Age change, use new
versioned paths and the integration rerun checklist instead of overwriting 57c0b28.

## Focused pre-push review

Read `pre_push_review.txt` for the assignment coverage matrix, exact Q3 discrepancy,
publication-history scope and current blockers. The three clean-kernel walkthroughs
were checked for actual outputs, including seven restoration cases and all 22 language
records. Missing optional individual evidence now produces explicit messages.

To generate a new full 22-case language comparison in a fresh checkout, first build the
real bundles and analysis as above. With local Gemma available, use separate output
paths to preserve any previous evidence:

```sh
python -m explainability.language_comparison \
  --output results/language_replay18 --evidence results/language_replay18_aggregate
python -m explainability.language_comparison \
  --bounded-only-from-records results/language_replay18/comparison_records.json \
  --add-reserved-four --output results/language_replay22 \
  --evidence results/language_replay22_aggregate
```

The second command reuses A/B for the first18, regenerates C and adds four reserved
examples. It does not recreate historical pilot failures or promise byte-identical
model text. Compare saved generations and repeat semantic review; independent human
review remains pending. A first `pytest` before creating local model/case artifacts
will explicitly skip the two artifact-replay tests; run it again afterward for full
coverage. All 49 tests pass with the existing local evidence in the reviewed environment.
