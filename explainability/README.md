# Q6/Q7 reproduction and interpretation

Q6 explains the Q4 private decision trees and compares Q1 on identical test rows. Q7 converts Q6 evidence to natural language. Source edition c54a412 is immutable: Q1/Q4 blobs are identical on latest inspected main 7de15c4. Q5 changed to binary Age in 5d4ffc2 (also epsilon 4 and bound 0.05); Q8 was updated in 7de15c4. Neither supplies a Q6/Q7 runtime dependency. Their full correctness was not validated here.

Age is exactly ≤37/>37, using Q1's training median. Ordered train/validation/test splits are 20,838/5,210/6,513, stratified with seed 42. The adapter verifies split IDs/labels, source features, binary membership and pipeline predictions. Q4 uses four-category joint-pair randomized response, total epsilon per pair, seed 42 consumed in order 3,1,2,5. Q1 and Q4 final models refit on train+validation after training-only model search. Q1 fits its unsupervised encoder before inner CV; this upstream vocabulary exposure is retained and disclosed. The discarded supervised threshold 33 is not used.

## Read and execute results

Each notebook in `notebooks/` is the single source and saved-output copy. It reads committed aggregates, figures and selected language excerpts. Clean-kernel execution requires no dataset, trained model or running LLM:

```sh
python -m pip install -r requirements-explainability.lock.txt
python -m pip check
python -m explainability.final_walkthroughs --execute
python -m pytest -q
```

The lock records the verified Python 3.12.16 macOS ARM64 environment, including platform-specific appnope. Cross-platform installation and bitwise reproducibility have not been established. requirements-explainability.txt is the broader dependency specification; choose the recorded stack for exact scientific replay.

## Reproduce the models and Q6

Download adult.data as described in the root README and verify SHA-256 5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d. Run from repository root. Trust only your own local joblib snapshots. Source-only exports record hashes and a declared commit without Git verification.

```sh
python -m explainability.team_inputs --source-commit c54a412
python -m explainability.team_experiments
python -m explainability.walkthrough_data
python -m explainability.final_walkthroughs --project-figures --execute
```

Q4 executes every code cell; Q1/Q3 execute all cells before Q2 hardware measurements. Only grid worker count changes to two. The default experiment writers can recreate optional aggregate outputs excluded from this minimal submission. Generate in fresh paths when preserving the frozen edition:

```sh
python -m explainability.team_inputs --source-commit c54a412 --output results/fresh/inputs
python -m explainability.team_experiments --inputs results/fresh/inputs --output results/fresh/analysis --evidence results/fresh/evidence
```

For an optional independent repeat, use results/team_c54a412_repeat/inputs and run explainability.final_audit only after both runs exist. The committed final_reproduction.json and repeated_analysis.json describe earlier repeated training, not new training performed by reading a notebook. Some redundant outputs named by the historical repeat manifest are archived and regenerable. Q3's stored fairness bound is 0.05 versus 0.025 in the two repeated fits; this does not change the Q1/Q4 trees explained here.

## Q6 result and interpretation

High confidence means predicted-class probability ≥0.90, with 0.80/0.95/0.99 sensitivity checks. At epsilon 3 there are 909 test errors, including 115 high-confidence errors: 12 FP and 103 FN. Restoring both original sensitive inputs corrects 0/115; inference noise raises wrong-class probability in 10, lowers it in 2 and leaves it unchanged in 103. All 115 are also Q1 errors. Across all rows both-input restoration fixes 22 errors and introduces 26. This supports a limited inference-noise effect in this cohort, not absence of private-training effects or a causal conclusion.

TreeSHAP decomposes P(>50K) using a tree-path-dependent reference and groups encoded contributions by source feature. A positive contribution raises P(>50K), including for a negative-class prediction. Fixed-model restorations change Age/Sex/both at inference without refitting. Comparing Q1 and Q4 also changes training and model selection. Confidence is uncalibrated; correlated proxies and reference choice affect attributions. Illustrations use test labels retrospectively and do not estimate population frequencies. Global importance uses a separate random 256-row sample.

## Local language interface

Prompts are preserved verbatim as SYSTEM in language.py and FACT_SYSTEM in grounded_language.py; provenance binds both hashes. Actual selected generated answers are in language_c54a412/user_excerpts.json. The runtime manifest records the Gemma GGUF checksum and engine. No fallback is presented as generated prose. Bounded fact selection uses deterministic wording and is a narrower task than free prose.

To generate a new edition, start LM Studio locally with the recorded model and context 4096:

```sh
lms load gemma-4-e2b-it --identifier gemma-4-e2b-it --context-length 4096
lms server start
python -m explainability.final_language --generate --output results/language_NEW --evidence results/language_NEW/evidence
```

The output directory must be new. Generation uses temperature 0 and max_tokens 1800; outputs are not promised bitwise reproducible. New generations require their own semantic review before excerpts can be exported. The assistant_review.json record has records_sha256 and ordered judgments containing case_index and semantically_faithful; it must match comparison_records.json exactly. Re-run final_language with the same --output and --evidence after review. Preserve raw generations and review decisions separately.

Full payloads, original/noisy values, row IDs, fitted models, complete auditor records and review packets remain under ignored results/. Only aggregates and limited selected excerpts are in this submission. Removing direct sensitive fields is not anonymization or a formal DP release. Local serving is not a formal privacy guarantee.

## AI use and review status

A coding assistant performed the recorded factuality review used to retain seven prose answers. This is distinct from automatic validation and independent human review, which remains pending. Actual local Gemma generation, deterministic templates, fallbacks and bounded rendering are labeled separately. Preserve these disclosures in the group report. The repository alone does not establish a complete account of all development-time AI assistance.

# Q7 results and independent human review

The three reported counts describe two different language methods on the same 22 selected evaluation cases. These include 12 primary, six extension and four reserved language cases, with 16 auditor views and six user views. They are not 22 independent people or a random population sample; selected purposes and audience views can overlap.

| Result | What was checked | What it does not establish |
| --- | --- | --- |
| 22/22 valid bounded selections | Local Gemma selected allowed fact IDs; each selection passed catalog rules and its text exactly matched deterministic rendering of those facts. No bounded fallback was needed. | Human readability, completeness, classifier correctness, causal truth, or the quality of unrestricted prose. |
| 9/22 automatic prose passes | Separately generated free prose passed the existing lexical gates for supplied numbers, exact confidence, feature directions, audience restrictions and restoration language. | Complete factual or semantic correctness, or compliance with every prompt/style instruction. |
| 7/22 deliveries after assistant review | Of those nine automatic passes, seven were retained under the existing coding-assistant factuality policy. Two more were rejected for ambiguous meaning. | Independent human approval, flawless style, or a seven-case bounded-selection subset. |

The relationship is **22 prose attempts → 9 automatic passes → 7 retained prose answers**. The other 15 prose-mode answers use labeled deterministic fallbacks: 13 automatic rejections plus two additional assistant rejections. Bounded selection is a separate branch with 22 valid selections. The deterministic template also passes its fact checks for all 22 cases, without an LLM. No independent human review has been completed.

## Why prose was rejected

The 13 automatic rejections contain overlapping issue categories: six unsupported numerical-token flags, six ambiguous “lowered by a negative amount” flags, one perturbation/restoration confusion, one claim of restoring outputs rather than inputs, and one possible contribution-direction mismatch. These counts sum to more than 13 because a response can have several flags. Some unsigned magnitudes are faithful paraphrases of negative contributions but are rejected by the conservative exact-token rule; an automatic rejection is not necessarily a factual hallucination.

The two extra assistant rejections concern an ambiguous “prediction lowered” when the explained target is P(>50K), and ambiguous wording about unchanged output scores rather than restoration of sensitive inputs. Several automatically retained responses mention more than the prompt’s two requested feature contributions. Such style violations are recorded separately and are not counted as new factual rejections. The seven retained answers therefore should not be called fully prompt-compliant or human-approved.

## Compact checklist

Use this checklist beside each original generated answer, its supplied evidence, and its labeled fallback or bounded alternative:

- **Class and numbers:** predicted class, confidence and P(>50K) agree; confidence is the predicted-class probability, not always P(>50K).
- **Feature meaning:** names, signs and directions match the supplied positive-class SHAP values, including when the prediction is ≤50K.
- **Restoration:** only the named inputs are restored; model and encoder stay fixed; claimed probability changes and class flips match the evidence.
- **Claims and audience:** no invented data, demographic inference, causal/certainty/privacy/fairness claims, or auditor-only facts in a user answer.
- **Readability and style:** clear English, no ambiguous signed decreases, suitable length, and at most two feature contributions as requested by the prose prompt. Record style separately from factuality.
- **Provenance:** distinguish actual Gemma prose, a deterministic fallback, and Gemma fact selection followed by deterministic wording.

Record **accept / revise / reject / pending**, factual concerns, style concerns and reviewer name. Review fallback and bounded wording too; valid fact IDs do not replace a readability and disclosure check. If a judgment changes, preserve the original generation and add a separate decision rather than editing the evidence or silently changing the published counts.

## Explanations to review

The executed [Q7 notebook](../notebooks/03_Exercise7_Language.ipynb) contains four selected user-view excerpts with their actual generated prose, delivered answer and bounded wording. These are presentation examples, not the complete evaluation sample.

For the complete existing 22-case evaluation, run:

```sh
python -m explainability.human_review
```

Open the resulting **local** `results/q7_human_review/index.html`. Every case includes structured model evidence, original prose, delivered prose-mode answer, bounded wording, template wording and checklist fields. All human decisions begin Pending. Previous automatic and assistant judgments are collapsed to support your own review first. Download the decision JSON before closing the page. The packet uses no network calls and contains auditor material; keep it out of Git. Its source is the preserved local `results/language_c54a412/comparison_records_reviewed.json`; no generation is needed.

A fresh clone intentionally lacks those full private records. The committed excerpts, aggregate tables and provenance remain available for team review; the data holder retains the complete local packet. Human-review completion must be reported separately from the existing 9/22 and 7/22 figures.
