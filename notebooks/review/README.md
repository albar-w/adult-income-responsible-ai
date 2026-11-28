# Executed review editions — read on GitHub

These notebooks contain actual executed outputs derived from the existing
walkthroughs and verified frozen evidence. No model was trained and no new LLM
answer was requested to create them.

1. [Project, privacy and Age comparison](01_Project_and_Age_executed.ipynb)
2. [Exercise 6 results and seven SHAP illustrations](02_Exercise6_Results_executed.ipynb)
3. [Exercise 7 actual Gemma answers and validation examples](03_Exercise7_Language_executed.ipynb)

Open them directly on GitHub. No Python environment or local model is needed for
reading. Source is team `57c0b28`, using the real Q4 epsilon1/2/3/5 models and the
accepted pre-push evidence through `ce3c4e8`. Age comparison remains an isolated
validation-only experiment with fixed classifier settings.

## Disclosure scope

Notebook1 retains aggregate performance, Age definitions, uncertainty, group
support, common-versus-native fairness comparisons, RR probabilities and count
estimation results. Notebook2 retains confusion matrices, confidence/calibration,
sample/global and error-group SHAP, restoration statistics and baseline overlap.

The seven **local illustration projections** are limited auditor-derived excerpts.
They show four permitted feature contributions, unchanged, and a combined sum of
all other contributions, explicitly labeled “Other contributions (detail withheld).”
The reference and final model probability are unchanged. No feature values, original
row IDs, actual sensitive-input pairs, ground-truth field or complete per-condition
records are embedded. The original detailed waterfalls remain local.

Notebook3 shows selected actual saved **user-view Gemma answer text**, unchanged,
plus recorded decisions and genuine deterministic fallbacks. Bounded examples are
labeled as local LLM fact selection with deterministic wording. One auditor-derived
failure example retains only a quoted sentence; the surrounding context is explicitly
withheld. No complete private input, raw API transcript, request/response metadata,
model reasoning log, row ID or full structured payload is published.

Some model outputs and selected attributions are intentionally disclosed. These
limited excerpts can still support linkage/inference; **ID removal is not
anonymization**, and this is not a formally differential-private release of the
explanations. The user-facing example designation describes the filtered input
view, not a privacy guarantee. Structural checks and coding-assistant review do
not replace independent human review.

The optional progress-widget warning that contains a local environment path is
retained in an ignored local build log and replaced by a labeled runtime note.
Unknown warnings/streams fail the build rather than being silently discarded.
Cell timing metadata, tracebacks, widget state and private paths are not published.

## Reproduce or regenerate

Use the canonical, output-free [notebooks one directory above](../) for scientific
reproduction and local auditor inspection. Keep their safety guards unchanged.
Executed full-detail copies stay under ignored `results/walkthrough_notebooks/`.

With the verified local results already present and the documented project
environment active, regenerate these review projections from repository root:

```sh
python -m explainability.review_notebooks
python -m pytest -q
```

This requires the existing local restoration casebook and reviewed language records;
it deliberately fails instead of fabricating or silently omitting them. It does
not require LM Studio to be running. For a new checkout, first follow the
[reproduction guide](../../docs/explainability/REVIEW_GUIDE.md) to produce local
artifacts. Regeneration will reflect those actual artifacts, not reproduce byte-identical
LLM responses from a fresh generation.

After an upstream/model/Age change, generate newly versioned model/results and
language evidence first; update the canonical walkthrough evidence paths and
review projection source paths/version together, then rerun execution, numeric
faithfulness checks, embedded-output inspection and human review. Do not relabel
old plots as results for a new model or override the source marker automatically.

## Independent human review of Q7

Read notebook3 first for actual wording, automatic-versus-assistant decisions,
fallbacks and the difference between free prose and bounded rendering. Check that
probability target, contribution signs, restoration scope and uncertainty are clear.
Do not assume every rejection was a hallucination. For a full fact-by-fact check,
open the canonical notebook3 locally: its 22 complete records and original structured
evidence remain local by design. Record your acceptance/rejection and rationale
separately from automatic/coding-assistant judgments; do not tune the reserved cases.

Professor interpretation of Age, shared team definition, Q3 exact reproduction,
pending Q5 integration, any resulting upstream refits/renewed Q6/Q7 evaluation,
independent human review and deadline confirmation remain finalization blockers.
