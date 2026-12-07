> Historical record from the earlier edition. Current binary-age results, blockers and commands: [final integration audit](FINAL_INTEGRATION_AUDIT.md), [presentation guide](PRESENTATION_GUIDE.md), and [reproduction README](../../explainability/README.md). Historical values below are preserved, not current presentation results.

# Reproducibility and publication finalization — 1 December 2026

No additional environment experiment, model fit, generation, commit, push or PR
operation was performed during this finalization. Further environment reproduction
waits for Albar's actual kernel specification. The scientific source stays
`57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b`.

## Exact Git status at review

| Ref / comparison | Status |
|---|---|
| Current branch | `yuki/explainability-llm` |
| HEAD and `origin/yuki/explainability-llm` | `75ec8f79761df6409a7f3a0fdb5a89ec540a3afb` |
| Ahead / behind its tracking branch | **0 / 0**; no local-only commits |
| Latest fetched `origin/main` | `1967386425d834d352e0de4006e3feac354ec0b5` |
| HEAD versus latest main | **9 ahead / 2 behind**, merge base `57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b` |
| Local `main` | `15f6dfdb7ec7139318a3f3bffd1ca419ae9e1f80`, **4 commits behind** remote main |
| Other remote head | `question4` at `500ef4758c6669e700684a734dc8237bd5912a9f` |
| Index / merge state | Nothing staged; no unmerged entries; no merge in progress |
| Working changes | Seven documentation corrections/updates; four new documentation/evidence files listed below; no code or notebook edits |

The nine commits unique to this branch relative to main are **already published
on its tracking branch**. They are not nine unpushed commits:

| Commit | Reviewed contribution / disposition |
|---|---|
| `8d52a66` | Fitted-tree explainability and local language interface. Retain; development fixtures/results are explicitly exploratory. |
| `48f738b` | Incorporates upstream Q4 at `57c0b28`. Retain integration history. |
| `87dffe6` | Actual Q1/Q4 model integration and versioned Q6/Q7 evidence. Retain frozen, source-qualified results. |
| `e6727e4` | Validation-only Age comparison and bounded language refinements. Retain as exploratory/provisional, not the final team Age decision. |
| `ce3c4e8` | Publication guards and focused pre-push review. Retain. |
| `d18b703` | Deliberately sanitized executed review editions. Retain authorized limited excerpts; full local notebooks stay private. |
| `da60a67` | Adapter contract checks and no-LLM preparation. Retain. |
| `a6d2f36` | Independent fresh-install reproduction and handover. Retain historical execution record. |
| `75ec8f7` | Publication wording/ownership cleanup with scientific outputs preserved. Retain. |

No history rewriting or cherry-pick is recommended merely to remove exploratory
work already clearly separated from official results. Scientific acceptance and
merge readiness remain distinct from the ability to share a qualified draft.

## Latest upstream changes and merge preview

`8856b56e2a540c3536be72d242a9814d878fde50` adds Q8 exploration, two `aidocs`
documents and the `umersdocs` ignore entry. `1967386425d834d352e0de4006e3feac354ec0b5`
adds Gustavo's `Question05_PrivacyFairness.ipynb`. Q1/Q3 and Q4 source notebooks,
their Age definitions, root requirements and README remain unchanged from `57c0b28`.
Q5/Q8 were read statically; their numerical outputs were not independently executed
or accepted here.

`git merge-tree HEAD origin/main` reports exactly one conflict: **`.gitignore`**.
There is no code/notebook conflict. A later real merge should retain upstream
`umersdocs` AND this branch's `results/`, `.pytest_cache/`, `*.joblib`, `*.pkl` and
`.DS_Store` rules, plus existing dataset/venv/checkpoint rules. Use a final newline.
Do not resolve this by taking main's ignore file wholesale. No merge was applied.

Q5 availability removes the old "implementation absent" blocker, not integration
validation. Static issues to reconcile with its author before claiming final results:

- Uses fixed Q4 Age bands and a randomized Fairlearn mixture; current Q6's tree
  adapter does not explain that whole mixture.
- Fits the final private+fair model with fixed `fairness_bound=.01` before the
  later sweep computes `best_bound`; the selected bound is not used in that final
  fit. Confirm which fit/selection policy is intended.
- Includes a literal manually entered epsilon 2/3/4 results table, not a loop that
  regenerates those results. Obtain versioned execution evidence for those rows.
- One real-attribute fairness cell has a null execution count despite later saved
  outputs. Confirm fresh full-kernel execution and ordered-ID alignment. Its
  fairness baseline uses Q4 bands/tree parameters, so it is not automatically
  identical to Q3's differently represented baseline.

These are source observations and integration questions, not new reproduced
failures. Q8 additionally contains its own model reproduction/audits; align these
with the final shared models instead of treating copied training code as proof of
identical fitted objects. Do not silently substitute either notebook into Q6/Q7.

## Ready for a small documentation/evidence commit

The current reviewable set, pending the user's next publication instruction:

- `TEAM_HANDOVER.md`: verified findings, hypotheses/unknowns, actual Q5 availability,
  and explicit pause on further cross-environment work.
- `FINAL_REPRODUCIBILITY_PROTOCOL.md`: minimal final-run protocol and full Q6/Q7
  regeneration inventory.
- `FINALIZATION_REVIEW.md`: this status/disposition review.
- `evidence/repro_followup_20261201/{README.md,summary.json}`: reviewed aggregate
  evidence with exact environments, full-precision results and model fingerprints.
- Narrow grid-count errata in `audit.txt`, `team_audit.txt`, `report_draft.txt`,
  archived `reports/{team_audit_87dffe6,report_draft_87dffe6}.txt`, and
  `../../explainability/README.md`: **224 candidates / 1,120 fold fits plus refit**.
  Original historical text remains recoverable from `75ec8f7`; no numerical result
  or selected configuration changed.

Nothing new can be pushed until these uncommitted changes are deliberately
committed. Nothing is staged now. Do not add raw results or rebuild reader
deliverables just for this documentation correction.

## Keep experimental or private

Keep the validation-only Age options, development fixtures, diagnostic sklearn/
SciPy environments and one-run alternate-stack outcomes labeled experimental.
They are evidence about sensitivity, not recommended replacements for final fits.
Keep existing Q6/Q7 deliverables pinned to `57c0b28`; no final scientific acceptance
is implied while Age/model agreements and independent review remain outstanding.

Confidential/local artifacts do exist under ignored `results/`: source-row IDs,
individual inputs/predictions/sensitive attributes, trusted fitted model caches,
full SHAP/casebooks, language payloads/transcripts and full executed notebook copies.
The diagnostic venvs/install logs also remain ignored. They are not publication
candidates. Upstream notebooks already contain individual data previews; these
are upstream disclosures, not artifacts newly introduced by this contribution.

A fresh scan of **all 180 contribution-history blobs across nine commits**, excluding
objects already reachable from latest main, found **no credential, personal-path,
restricted-artifact filename or unexpected-binary flags**. It includes 14 notebook
blobs and nine standalone aggregate PNGs. Notebook text, metadata and non-image
MIME were decoded for scanning; existing disclosure tests cover current curated
review outputs. Prior PNG visual review remains applicable because images are
unchanged. Authorized selected excerpts are not anonymization. Pattern checks and
tests complement review and are not an absolute secrecy guarantee.

## Validation and blockers

- `python -m pytest -q`: **59 passed in 13.13 s**, including adapter, SHAP,
  canonical-output and executed-review disclosure guards. Existing ignored caches
  support the two private replay tests; this is not another training or environment
  reproduction. No new LLM requests.
- `git diff --check`: passes. All six canonical/review notebooks, upstream source
  notebooks, runtime source code, dependency locks and pre-existing aggregate
  CSV/JSON/PNG evidence remain byte-identical to the starting checkout.
- All original follow-up files, exact environment records, fingerprints and
  full-precision results remain intact under ignored `results/repro_followup_20261201`.
  A reviewed projection is provided for future sharing, not as a replacement.

Remaining blockers: Albar's actual environment/fresh-run artifacts and unresolved
Q3 cause; professor/team agreement on Age; validated Q5 integration and any required
mixture-level explanation method; coordinated final refits and renewed affected
Q6/Q7 artifacts; independent scientific/language review and deadline confirmation.

Recommended next actions: review and later commit only the listed documentation/
aggregate evidence; obtain Albar's specification before reproducing another
environment; agree the final modelling contract; then merge main while preserving
all ignore protections, validate Q5/Q8 integration, and run a new scientific edition
under the protocol. Preserve existing source-qualified deliverables and history.
No push or new PR is requested by this document.
