# Historical workflow for the eight band edition

Retained for provenance. For current results use FINAL_INTEGRATION_AUDIT.md and the current explainability README. Commands below describe the historical source tree and must be run in that historical checkout with explicit output paths.

# Exercises 6 and 7

**Read results online:** [01 Project/Age](../notebooks/review/01_Project_and_Age_executed.ipynb),
[02 Exercise6/SHAP](../notebooks/review/02_Exercise6_Results_executed.ipynb),
[03 Exercise7/language](../notebooks/review/03_Exercise7_Language_executed.ipynb).
These executed review projections retain aggregate outputs and selected limited
excerpts, with explicit redactions. See the [disclosure and regeneration policy](../notebooks/review/README.md).
The canonical walkthroughs remain output-free for reproduction and local auditing.

The focused [pre-push review](../docs/explainability/pre_push_review.txt) records
assignment coverage, clean-kernel walkthrough checks, scientific-claim replay,
unresolved Q3 reproduction and the exact scope of publication safety. Free-prose
Gemma remains available with `--llm-mode prose`; bounded selection is a distinct
demonstration. Independent human review and final team decisions remain pending.

Start with [the VS Code review guide](../docs/explainability/REVIEW_GUIDE.md) and
the three source-only notebooks in `notebooks/`, in numeric order. They use real
saved results and generate auditor details locally. The [Age summary](../docs/explainability/evidence/age_57c0b28/TEAM_AGE_SUMMARY.md)
contains validation results and methodological limitations.
No official Age definition has been changed or chosen for the team.

The professor's interpretation of “binarize” remains open: a two-category Age
variable and multi-band one-hot binary columns are distinct alternatives. We do
not declare the existing methods a confirmed assignment violation. The isolated
controlled comparison finds no severe binary-Age performance loss in this setup;
its paired uncertainty does not identify a clear winner.

```sh
python -m explainability.age_experiment
python -m explainability.walkthrough_data
python -m explainability.build_walkthroughs --execute
```

The first command trains four **exploratory** fixed-setting classifiers on the
training split and evaluates validation only. It neither evaluates test utility
nor modifies upstream models. The next commands read existing actual model
artifacts, add diagnostics and verify notebook copies under ignored `results/`.

The CLI now defaults to bounded language mode. With `--llm`, local Gemma selects
verified facts and templates render them; this is labeled
`local_llm_fact_selection`, not unrestricted LLM-authored prose. Without `--llm`
it is an explicit deterministic template. Use `--llm-mode prose` to reproduce
the original free-prose method. See [the quality review](../docs/explainability/language_quality_review.md)
for all methods, fixed/extension/reserved evaluations and automatic/manual
disagreements. No validator or local serving provides complete correctness or
formal privacy guarantees.

The historical source-only reproduction passed: no `.git` or cached models,
full original notebook execution, Age comparison, diagnostics, educational copies,
and 45 tests. It reused the locked Python environment rather than testing a new
dependency installation. The later fresh-install check is recorded in
[the handover](../docs/explainability/TEAM_HANDOVER.md). Ordinary-baseline/private and Age metrics matched
at 1e-12; no external network or LLM generation request occurred in that reproduction.

The implementation consumes a **fitted** private classifier. The development
fixture is isolated in `development.py`; it is not the team's Exercise 4 solution.
The official `ProjectNotebook.ipynb` and `Question04_Privacy.ipynb` remain unchanged;
the repository README documents the contribution.

## Real-team workflow (current)

Jaycie's Exercise 4 is integrated from team tree `57c0b28`. The experiments use
her actual final fitted pipelines at epsilon 1, 2, 3 and 5, together with Albar's
actual final baseline. Results are **provisional real-team results**: the existing
notebooks use different eight-group Age encodings, rather than binary Age.
The old development evidence is retained separately and is not a substitute.

From the repository root, activate the environment created from the lockfile.
Use the handover for versioned replay paths; the original default-path workflow is:

```sh
python -m explainability.team_inputs
python -m explainability.team_experiments
python -m pytest -q
```

`team_inputs` executes every original privacy cell in a disposable kernel and
snapshots models otherwise overwritten by the epsilon loop. It also reproduces
all baseline/fairness modelling cells, capping grid workers at two. Original
notebooks/outputs are not modified. The resulting joblib files are trusted local
pickle artifacts; never load an untrusted bundle.

It checks ordered split IDs, source labels/features, both Age transformations,
every privatized joint pair, and adapter/pipeline prediction equality. The
analysis verifies fitted-object fingerprints and probability-space SHAP
additivity. It includes A/B/C/D/E baseline/noisy/Age/Sex/both comparisons, changes
in true-class probability, shared/introduced errors, corrections AND new errors,
and whether inference noise raises wrong-class probability.

Actual mechanism: joint-pair 16-category randomized response, one total epsilon
for the pair; RNG seed 42 consumed in order **3,1,2,5**. Do not reset the RNG per
epsilon or substitute the earlier binary fixture. Both notebooks share the
actual ordered splits; each model receives its own fitted Age representation.

Local outputs: `results/team_57c0b28/`. Tracked aggregate evidence:
`docs/explainability/evidence/team_57c0b28/`. The current report is
`docs/explainability/report_draft.txt`; the old draft is
`development_report_draft.txt`. See `team_audit.txt`, `integration.txt` and
`language_review.txt` for method caveats and remaining team decisions.

Generate the 12 reproducibly selected real explanations on the local endpoint:

```sh
python -m explainability.evaluate_language \
  results/team_57c0b28/analysis/language_cases.json \
  --model gemma-4-e2b-it \
  --output results/team_57c0b28/language_evaluation_final.json
```

This includes six primary private cases, two separately labeled effect cases,
two user views of those cases and two baseline cases. The effect examples are
not restricted to high confidence. Review every generation against its payload.
For the saved reviewed run, six outputs pass the final policy and six use a
clearly labeled deterministic fallback. Raw/reviewed prose and the complete
auditor casebook stay local; no individual records are committed. See
`language_review.txt` for revalidation without regenerating text. Lexical checks
remain insufficient for semantic assurance and can reject faithful paraphrases.

The payload accepts positive class, attribution method and model role; baseline
examples omit restoration fields. Fairlearn's randomized mixture is not explained
with a component tree. Exercise 5 is absent and does not block this workflow.

To rebuild adapters from already executed, unchanged local snapshots:

```sh
python -m explainability.team_inputs --reuse-executed
```

Checksum validation rejects stale caches. After a teammate update, inspect and
merge safely, execute the notebooks again, and choose new versioned folders:

```sh
python -m explainability.team_inputs --output results/team_NEW/inputs
python -m explainability.team_experiments --inputs results/team_NEW/inputs \
  --output results/team_NEW/analysis --evidence docs/explainability/evidence/team_NEW
```

If variable names, epsilon loops, Age coding or model architecture change,
re-audit the adapter before rerunning; missing expected models/mappings must
fail. A binary-Age decision requires synchronized baseline/fairness/privacy
retraining before this analysis. The official original PDF's deadline also
needs confirmation.

## Earlier development-only workflow

Use Python 3.12 (the tested version is 3.12.14). Create and activate a Python 3.12 environment using TEAM_HANDOVER.md before
running the development-only commands:

```sh
python -m pytest -q
python -m explainability.cli --demo-data ../adult.data
```

For a fresh checkout:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-explainability.lock.txt
python -m explainability.cli --demo-data /path/to/adult.data
```

The lock records the tested macOS environment. For another OS, omit `appnope`
if necessary, or install `requirements-explainability.txt` and record the resolved
versions. The CLI needs no Jupyter UI or Streamlit.

Outputs are written under ignored `results/explainability/`: per-epsilon
metadata, threshold summaries, FP/FN and perturbation strata, all four predictions
for every test sample, probability/confidence deltas, flips, corrections,
restoration interaction comparisons, encoded and grouped SHAP, aggregate and
local plots, deterministic case IDs, and explanation payloads/text. Directories
contain auditor data even with `--audience user`; do not publish them wholesale.
The report evidence directory contains only selected aggregate outputs.

```sh
python -m explainability.cli --demo-data ../adult.data \
  --epsilons 0.5 1 2 4 --thresholds 0.8 0.9 0.95 0.99
python -m explainability.reproduce
```

Reproduction executes all original modelling cells, including the full 224
configuration / five-fold grid, six fairness candidates, and final refits. It
omits display-only cells and caps grid workers at two. It needs `adult.data` at
the repository root (download instructions are in TEAM_HANDOVER.md).
No teammate notebook is rewritten. See `docs/explainability/audit.txt` for caveats.

## Connect the real private classifier

Use existing notebook variables; a new training architecture is unnecessary:

```python
import joblib
from explainability.analysis import ModelView

bundle = {
    "view": ModelView(private_model, fitted_encoder, positive_label=">50K",
                      feature_groups=transformed_name_to_input_column),
    "noisy": private_test_before_encoding,
    "original": original_test_before_encoding,
    "labels": y_test,
    "metadata": {
        "provenance": "Team Exercise 4; commit ...; epsilon ...",
        "sensitive_columns": ["age", "sex"],
        "epsilon_total": 1.0,
        "mechanism": "fill in actual mechanism and budget allocation",
        "seed": 42,
        "age_definition": "fill in agreed Age definition and boundary policy",
        "dataset_sha256": "fill in source checksum",
        "split_policy": "fill in persisted split IDs and seed",
    },
}
joblib.dump(bundle, "private-bundle.joblib")  # local, trusted file only
```

```sh
python -m explainability.cli --bundle private-bundle.joblib --output results/team-epsilon-1
```

Alternatively call `explainability.cli.run(bundle, Path(...), thresholds)` directly
from the notebook, without serialization. Raw test frames must have equal ordered
columns and stable unique indices; labels must be an identically indexed Series.
Both frames use the model's actual input schema, including the agreed Age coding.
Each noisy/original pair must differ only in the sensitive columns. Reorder by an
explicit validated ID join before passing inputs; the module rejects accidental
positional pairing. See `docs/explainability/integration.txt` for the full contract.

TreeSHAP supports sklearn decision trees, random forests and extra trees, matching
the existing baseline family. Pass the final estimator and fitted preprocessor
separately, including a complete transformed-feature mapping. A Pipeline can be
used for prediction, but must be unpacked for TreeSHAP. Another classifier requires
an explicit explainer adapter, not a silent change of attribution method/scale.

## Local LLM interface

The historical run used `gemma-4-e2b-it` (Q4_K_M, about 4.41 GB).
Start LM Studio, load that model, and enable its local server. Verify the current
endpoint/model list rather than assuming those settings remain valid:

```sh
lms ls
lms ps
lms server status
lms load gemma-4-e2b-it --identifier gemma-4-e2b-it --context-length 4096
python -m explainability.cli --demo-data ../adult.data --epsilons 1 \
  --output results/with-llm --llm --model gemma-4-e2b-it \
  --endpoint http://127.0.0.1:1234/v1
python -m explainability.evaluate_language \
  results/explainability/epsilon_1/auditor_explanations.json --model gemma-4-e2b-it
```

The client permits loopback HTTP only, disables proxies and redirects, discovers
served models, uses temperature zero and JSON-schema structured output, and applies
basic numerical/direction/causal-language checks. Timeouts, API errors, invalid JSON
or rejected prose produce text labeled `deterministic_fallback`. Actual accepted
generations are labeled `local_llm` and still require semantic review. The local
model needs an output budget of 1800 tokens here; 600 exhausted the budget before
it returned structured text. These limits are configurable on `LocalClient`.

Auditor payloads include ground truth, perturbation flags and restorations. User
payloads omit those, IDs and direct Age/Sex contributions. This is disclosure
minimization, not differential privacy; correlations and inference remain possible.
No raw original Age/Sex values are sent in either payload. Attribution values are
in probability units; positive raises `P(>50K)`, regardless of predicted class.
The top contributions are partial and are not expected to sum to the prediction.

Primary references: [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)
and [LM Studio compatibility API](https://lmstudio.ai/docs/developer/openai-compat).
