> Historical record from the earlier edition. Current binary-age results, blockers and commands: [final integration audit](FINAL_INTEGRATION_AUDIT.md), [presentation guide](PRESENTATION_GUIDE.md), and [reproduction README](../../explainability/README.md). Historical values below are preserved, not current presentation results.

# Q6/Q7 team handover

Draft PR: https://github.com/albar-w/adult-income-responsible-ai/pull/2 (do not merge
until team review). The scientific source is **57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b**.
No official Age definition is selected by this contribution. The handover check is
recorded in [independent_reproduction_check.md](independent_reproduction_check.md).

## Reproducibility closeout — 1 December 2026

**Verified:** two full fresh-kernel runs, including all 45 original code cells and
all model fitting, agree exactly on splits, Q1/Q3 trees, mixture weights,
probabilities and predictions. Q1 matches the saved notebook; Q3 remains accuracy
`0.8057730692461231`, F1 `0.5242572395637458`, intersection DPD
`0.10941558441558442`, versus saved rounded `.803163/.512918/.093954`.
No missing seed was identified. The grid contains **224 candidates / 1,120 fold
fits plus refit**; earlier documentation saying 448 / 2,240 was incorrect.

The reference stack is Python 3.12.14, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1,
scikit-learn 1.9.1 and Fairlearn 0.15.0, on macOS 26.5 ARM64; SciPy bundles HiGHS
1.12.0 and Fairlearn uses `highs-ds`. Changing only SciPy to 1.16.3 / HiGHS 1.8.0
changes nothing. Changing only sklearn to 1.7.2 changes Q3 but leaves Q1 identical;
its accuracy/F1 are `0.8051589129433441` / `0.52275291462956`. Neither alternative
reproduces Albar's saved output. Each alternative was run once.

**Plausible, unresolved explanations:** dependency/build differences in the
fairness path, and saved notebook execution state. Saved metadata says Python
3.14.6; some fairness cells retain outputs despite null execution counts. These
are provenance clues, not an established cause. Obtain Albar's actual kernel
environment, exact source/data, full fresh-run validation/test results, mixture
weights and row-aligned probabilities. **No further cross-environment reproduction
until his actual environment specification arrives.** Do not adopt a diagnostic
environment or retune on test results merely to approach saved metrics.

Q6 uses Q1/Q4 trees, not the Q3 mixture. The fresh Q1 tree fingerprint matches
Q6's cached baseline; existing Q6/Q7 results remain frozen and qualified. The
Q3 discrepancy matters to parity reporting because test DPD crosses `.10`.
Full-precision results, all model fingerprints and exact environment manifests
are preserved in [reviewed aggregate evidence](evidence/repro_followup_20261201/README.md).
Full-detail notebook runs and original manifests remain under ignored
`results/repro_followup_20261201/`; do not commit them.

Latest fetched main is `1967386425d834d352e0de4006e3feac354ec0b5`, adding Gustavo's
Q5 notebook after `8856b56` added Q8. Q1/Q3, Q4 and their requirements remain
unchanged from scientific source `57c0b28`. Q5 is now available for integration
review, not yet validated by this contribution. See the
[final experiment protocol and regeneration inventory](FINAL_REPRODUCIBILITY_PROTOCOL.md)
and [branch/publication review](FINALIZATION_REVIEW.md).

## Team responsibilities

Allocation confirmed November 28: Q1 Albar; Q2 Sofía; Q3 Albar; Q4 Jaycie;
Q5 Gustavo; Q6 Yiqing; Q7 Yiqing; Q8 Umer. Frozen notebook/source attribution
elsewhere describes the implementation observed at the recorded commit.

## What is implemented

Q6 uses the actual Q4 fitted classifiers for epsilon 1/2/3/5, aligned with Q1 on
6,513 test rows. It checks confidence thresholds, FP/FN, positive-probability
TreeSHAP, encoded-to-input grouping and additivity; restores Age, Sex and both
through the same fitted pipeline; and compares ordinary/private errors. Q7
creates structured auditor/user evidence, preserves actual Gemma free prose and
fallbacks, and offers bounded Gemma fact selection with deterministic rendering.
These modes are explicitly different. No LLM is needed for Q6 or structured Q7.

Dependencies: Albar's `ProjectNotebook.ipynb` Q1/Q3, Jaycie's
`Question04_Privacy.ipynb` Q4, their dataset/split/preprocessing conventions, a
binary probability classifier, and an explicitly supported fitted tree for SHAP.
Extraction executes disposable notebook copies and the original modelling cells;
it reproduces fitting because Git contains no fitted models. It does not change
teammate methodology. Q3 exact reproduction and Q5 remain pending. Test results
were previously inspected; this is a reproduction, not new test-set selection.

## Read the evidence without installing anything

- [Age summary and learned/fixed boundaries](evidence/age_57c0b28/TEAM_AGE_SUMMARY.md)
- [Four configurations, accuracy/F1/ROC-AUC and fairness](evidence/age_57c0b28/validation_metrics.csv)
- [Paired validation bootstrap intervals](evidence/age_57c0b28/paired_bootstrap_vs_A.csv)
- [Common audit group support](evidence/age_57c0b28/common_audit_group_support.csv)
- [Native group support](evidence/age_57c0b28/native_group_support.csv)
- [16 versus 4 joint-category RR probabilities](evidence/age_57c0b28/privacy_domain_probabilities.csv)
- [Exact original-method audit](AGE_METHOD_AUDIT.md)
- Executed review notebooks: [01 Project/Age](../../notebooks/review/01_Project_and_Age_executed.ipynb),
  [02 Q6/SHAP](../../notebooks/review/02_Exercise6_Results_executed.ipynb),
  [03 Q7/language](../../notebooks/review/03_Exercise7_Language_executed.ipynb).

Observed: the four controlled validation options have similar accuracy and slightly
higher binary F1; paired intervals include zero. This is conditional on fixed fits,
not equivalence or a prediction of private/fair utility. Native-group fairness
scores use different groups and are not directly comparable. At fixed epsilon,
changing 16 to 4 categories changes channel retention, not epsilon-LDP. Professor
interpretation and shared team Age agreement remain necessary.

## Clean installation — all commands from repository root

Use Python **3.12** (tested 3.12.14 on macOS ARM64); select an installed interpreter,
not a personal path from someone else's machine. Other OS/architectures are not
independently verified by this check. Repository access must already be configured.

```sh
git clone --branch yuki/explainability-llm https://github.com/albar-w/adult-income-responsible-ai.git
cd adult-income-responsible-ai
python3.12 -m venv .venv
source .venv/bin/activate
python -c "import sys; assert sys.version_info[:2] == (3,12); print(sys.version)"
python -m pip install --no-cache-dir -r requirements-explainability.lock.txt
python -m pip check
curl --fail --location --output adult.data https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
python -c "from pathlib import Path; import hashlib; assert hashlib.sha256(Path('adult.data').read_bytes()).hexdigest() == '5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d'"
python -m pytest -q
```

If `python3.12` is absent, install/select Python 3.12 before creating the venv.
The first test run should skip two private-artifact replay checks explicitly;
the remaining tests include the committed executed review editions. A fresh
installation downloads packages and the public dataset; it needs network access.
Do not put the Adult data in Git. Pickle/joblib files execute code on loading:
use only artifacts generated by this trusted checkout.

## Reproduce frozen Q6 and structured Q7 without an LLM

Start with no pre-existing `results/` directory. These commands never request LLM
output. Aggregate rerun evidence goes to ignored paths so frozen committed evidence
is preserved. The explicit source pin works even in a single-branch clone.

```sh
python -m explainability.team_inputs --source-commit 57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b
python -m explainability.team_experiments --evidence results/replay_57c0b28/aggregate/team
python -m explainability.walkthrough_data --evidence results/replay_57c0b28/aggregate/walkthrough
python -m explainability.language_comparison --prepare-only --add-reserved-four \
  --output results/replay_57c0b28/language --evidence results/replay_57c0b28/aggregate/language
python -m explainability.age_experiment \
  --source-commit 57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b \
  --output results/replay_57c0b28/aggregate/age
python -m explainability.build_walkthroughs --execute
python -m pytest -q
```

Success means verified ordered splits/source labels/adapter predictions, four
private bundles plus baseline under `results/team_57c0b28/inputs`, analysis under
`results/team_57c0b28/analysis`, seven cases and waterfalls under
`results/walkthrough_57c0b28`, and **22 validated structured cases** in
`results/replay_57c0b28/language/cases.json`. The first 18 contain development/schema
cases; four additional cases are reserved under the frozen historical policy.
No generated text or human approval is implied by `--prepare-only`.

Expect high-confidence errors (confidence >= .90) of 130/122/119/121 at epsilon
1/2/3/5. At epsilon 3, both-restoration corrects 0/119 high-confidence errors;
ordinary baseline shares 118/119 errors, 59/119 high-confidence errors. Across all
934 private errors, 62 are corrected and 57 errors are introduced. Compare generated
aggregate CSVs with committed evidence, not only command exit status. The clean
check records the actual numerical comparisons and any deviations.

`build_walkthroughs --execute` writes full-detail executed copies only under
`results/walkthrough_notebooks`; canonical notebooks remain output-free. Its
aggregate sections read **committed frozen evidence**, not the separately generated
`results/replay_57c0b28/aggregate` files. Reproduction therefore also needs explicit
CSV comparisons. Notebook 03 reports missing private historical language records;
that is expected until new generations/reviews exist, not a completed language replay.

## Configure Q7 and verify genuine local generation

In LM Studio, download/load the intended **Gemma `gemma-4-e2b-it`** model and start
its OpenAI-compatible HTTP server on loopback port 1234. Use the exact served model
ID (and record the actual checkpoint/quantization/runtime versions); an identifier
alone does not fix all generation behavior. Never switch individual payloads to a
remote provider. No external LLM API or API credential is required.

```sh
python -c "from explainability.language import LocalClient; print(LocalClient('http://127.0.0.1:1234/v1',timeout=5).models())"
python -m explainability.language_comparison \
  --endpoint http://127.0.0.1:1234/v1 --model gemma-4-e2b-it \
  --output results/q7_new18 --evidence results/q7_new18_aggregate
python -m explainability.language_comparison \
  --endpoint http://127.0.0.1:1234/v1 --model gemma-4-e2b-it \
  --bounded-only-from-records results/q7_new18/comparison_records.json \
  --add-reserved-four --output results/q7_new22 --evidence results/q7_new22_aggregate
```

The second command reuses A/B for the first 18, regenerates C and adds four cases.
It is the documented historical evaluation protocol, not a promise of identical
responses or historically independent reserved data for a newly changed model.
Generation preflight now fails when the server/model is unavailable; per-call
failures are still explicitly labeled deterministic fallback. Inspect `raw_text`,
`source`, `issues` and the actual selection response locally before claiming a live
LLM result. Temperature 0 and max_tokens 1800 do not guarantee byte-identical prose.

Exact old full transcripts and previous assistant annotations cannot be reconstructed
from GitHub; they are deliberately uncommitted. The published sanitized notebook
03 preserves selected authentic historical text and aggregate counts. A new run
requires new semantic review and new versioned aggregate evidence. Historical rates
are not fresh human-reviewed rates.

## Human review and reconciliation

Read online notebook 03, then inspect the newly generated local `comparison_records.json`
against each payload. Check predicted-class confidence versus P(>50K), attribution
sign/reference/target, input-only restoration, unsupported claims and audience
restrictions. Review every development and reserved answer; never tune on reserved
cases or the test set. Record reviewer, decision, rationale, automatic issues and
actual delivery source separately in a new local review file. Reconcile disagreements
by checking the original evidence, keeping both judgments and the final rationale.
Report automatic acceptance, human semantic acceptance and fallback delivery as
separate counts with denominators. Do not relabel coding-assistant review as human.

## After an approved upstream Age/model change

1. Agree the source commit, Age edges, inclusivity/labels, train-fold fitting policy,
   stable split IDs, sensitive columns and joint RR domain with the upstream model authors.
   They refit their official classifiers, noise and affected fairness/sustainability
   results. Do not edit their implementations independently.
2. Use a separate checkout at the agreed source and port this contribution there.
   Preserve the old branch/evidence. Inspect changed source cells and exported names.
3. Update `team_inputs.py`: baseline cell list, `add_age_bin`/`bins`/`age_tree`, Q4 fit
   hooks/export names, `encode`/`tree` pipeline steps, raw Age column names, `pd.cut`
   inclusivity and alignment reconstruction. Binary/fixed Age **is not automatically
   extracted** if Albar removes the learned-Age objects. Runtime diagnostics identify
   missing contracts; agree explicit replacements with the author.
4. Fitted OHE output grouping already handles 2 versus 8 Age categories and renamed
   transformer labels (tested synthetically). Q4 pair-count metadata already derives
   RR probabilities from `len(pairs)`. This does not change the upstream noise draws.
   Dropped/grouped OHE, arbitrary transformers, new schema names or changed split
   conventions require explicit adapter work and fresh alignment checks.
5. Choose new paths, for example `results/team_NEW/inputs`, `results/team_NEW/analysis`,
   `results/walkthrough_NEW` and `results/evidence_NEW/*`. Run `team_inputs --output
   results/team_NEW/inputs --source-commit AGREED_SHA`; then `team_experiments --inputs
   results/team_NEW/inputs --output results/team_NEW/analysis --evidence
   results/evidence_NEW/team`; then `walkthrough_data --team-root results/team_NEW
   --local results/walkthrough_NEW --evidence results/evidence_NEW/walkthrough`.
   These paths are placeholders to replace deliberately. New directories must be empty.
6. `walkthrough_data` currently expects epsilons 1/2/3/5 and primary epsilon 3;
   `language_comparison` also assumes primary epsilon 3 and the current case policy.
   Update these explicitly if budgets/eligible cases change. Missing outcome cases
   must be reported, not invented to force seven examples. Generic `cli --bundle`
   supports a compatible trusted bundle independently of these fixed walkthroughs.
7. Regenerate structured Q7 with `--team-root results/team_NEW`; generate/review
   fresh language evidence only after scientific checks. Language provenance now
   reads the actual alignment source instead of silently stamping `57c0b28`.
8. Update `build_walkthroughs.py`, `review_notebooks.py` source markers and evidence
   paths, their source-hash/count tests and documentation together. Inspect all
   scientific labels. Do not merely relabel old plots or reuse old acceptance rates.
   Publish new aggregate evidence only after review; keep all old versioned evidence.

## Q5 integration boundary

Q5 is now present on main at `1967386` as `Question05_PrivacyFairness.ipynb`.
It has been inspected statically, not executed or integrated here. Verify its
fitted model/preprocessor,
original/noisy frames, ordered IDs/labels, sensitive definition and provenance.
A supported sklearn probability tree with identical input-restoration semantics can
be wrapped in `ModelView` and a trusted bundle, checked with `check_alignment`, then
run through `python -m explainability.cli --bundle PATH --output results/q5_NEW`.
That generic CLI does not automatically add Q5 to four-budget comparison charts or
baseline-language evaluation. Add explicit orchestrator cases/labels and tests.
Fairlearn randomized mixtures and arbitrary model families are **not supported by
TreeSHAP** here; do not explain one component as the full randomized classifier.
Agree a valid mixture-level explanation method separately if Q5 needs one.

## Regenerating online review editions

The current published review notebooks are self-contained and need no private files
for reading. `python -m explainability.review_notebooks` can rebuild all three only
when the exact verified local restoration casebook and reviewed historical language
records exist at the paths in that module. It intentionally fails without them.
A clean checkout can recreate the Q6 casebook but **cannot reproduce the complete
historical review build** because the full old language records are restricted.
Fresh generations require an explicitly reviewed replacement example selection,
new source paths/version and new judgments; they must not masquerade as the old text.
The single-sentence failure guard deliberately rejects a changed historical answer.
Follow [the disclosure policy](../../notebooks/review/README.md), execute in clean
kernels, inspect PNG/HTML/metadata, compare quoted text and rerun publication tests.
Never commit a full-detail executed canonical notebook to make this command pass.

## Troubleshooting and publication restrictions

- Wrong dataset/hash or notebook source: stop and establish the intended version;
  do not bypass alignment assertions. Use `--source-commit` in single-branch clones.
- Missing joblib/results: execute extraction first. `--reuse-executed` is only for
  trusted snapshots with matching dataset/notebook execution manifests.
- Missing/renamed objects, capture hooks or transformer schema: update the explicit
  adapter with the author; never silently substitute the development model.
- No localhost kernel ports in a restricted runner: allow local kernel communication
  or run in a normal terminal. This is different from an external LLM request.
- LM Studio connection/model error: check server, port, exact `/v1/models` ID and
  supported strict JSON schema. `--prepare-only` works offline; fallback is not LLM prose.
- Q3 differs from stored metrics: reproduce/coordinate with Albar. Local accuracy
  .805773 versus stored .803163; F1 .524257 versus .512918; intersection DPD .109416
  versus .093954. Cause remains unproven and does not drive Q6/Q7 private counts.

Keep data, source-row IDs, individual predictions/truth/sensitive pairs, full SHAP
records/casebooks, full auditor profiles, raw payloads/transcripts/API logs, fitted
models, local environment paths and full-detail executed notebooks under ignored
`results/` or outside Git. Publish only reviewed aggregate evidence and the explicit
limited excerpts authorized by the review policy. ID removal is not anonymization
or formal DP. Inspect `git diff --cached` and run the full tests before any push.

Final blockers: professor interpretation of `binarize Age`, one shared Age rule,
Albar's environment and Q3 resolution, validation/integration of the now-available
Q5 implementation, coordinated refits/renewed Q6/Q7 after changes,
independent human scientific/language review and submission/deadline confirmation.
