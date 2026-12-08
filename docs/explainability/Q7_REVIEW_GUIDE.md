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

The executed [Q7 notebook](../../notebooks/review/03_Exercise7_Language_executed.ipynb) contains four selected user-view excerpts with their actual generated prose, delivered answer and bounded wording. These are presentation examples, not the complete evaluation sample.

For the complete existing 22-case evaluation, run:

```sh
python -m explainability.human_review
```

Open the resulting **local** `results/q7_human_review/index.html`. Every case includes structured model evidence, original prose, delivered prose-mode answer, bounded wording, template wording and checklist fields. All human decisions begin Pending. Previous automatic and assistant judgments are collapsed to support your own review first. Download the decision JSON before closing the page. The packet uses no network calls and contains auditor material; keep it out of Git. Its source is the preserved local `results/language_c54a412/comparison_records_reviewed.json`; no generation is needed.

A fresh clone intentionally lacks those full private records. The committed excerpts, aggregate tables and provenance remain available for team review; the data holder retains the complete local packet. Human-review completion must be reported separately from the existing 9/22 and 7/22 figures.
