# Language quality: templates, original prose, bounded fact selection

All inputs are real source-`57c0b28` model evidence. Raw payloads and generations
remain local. The previous prompts, outputs, reviews and aggregate evidence are
preserved; `reports/` contains the prior written review. The original prose client
and validator remain unchanged as method B. One worded response differed on repeat
generation despite temperature zero; the other11 fixed-case responses matched.

## What changed

Method A renders deterministic evidence templates. Method B asks local Gemma for
free prose, then applies the original lexical checks. Method C asks the **same
local Gemma** to select evidence fact IDs, then renders those facts deterministically.
It is labeled `local_llm_fact_selection`, with `rendering=deterministic_verified_facts`.
It is not unrestricted LLM-authored prose, and its acceptance cannot be used as
evidence of improved free-form reasoning or writing ability.

C binds each rendered number to a named feature, probability target and restoration
condition. The catalog checks probability domains and contribution signs. The schema
requires prediction/probability fields; checks still reject unsupported IDs,
duplicates, missing facts and excess feature/restoration selections. User catalogs
contain no auditor restoration facts or true sensitive values. No larger model or
external LLM API was introduced.

The first catalog pilot allowed a list of IDs and relied on the prompt to require
the prediction/probability facts. It produced valid selections on only3/12 fixed
and2/6 extension cases. Missing mandatory facts correctly caused fallback. The
final schema uses separately required, enumerated fields; it does not silently
insert missing model selections or loosen the acceptance criteria. Pilot aggregates,
prompt and local records are retained under `pilot/` and local results. Failed
pilot responses did not retain raw JSON in that early client; their issues remain
recorded. The final client retains raw selection JSON even on rejection.

## Actual comparison

| Cases | n | A valid templates | B automatic acceptance | B accepted after manual delivery review | C valid local selections |
|---|---:|---:|---:|---:|---:|
| Fixed development cases |12|12|6|6|12|
| Extension cases used during schema work |6|6|3|2|6|
| Reserved after final schema freeze |4|4|3|3|4|

Thus C needs no fallback in the final22-case run; A has no generation step.
The four reserved cases were chosen only after freezing the final schema: first
unused string ID per FP/FN in confidence bands[.8,.9) and[.9,1]. Two are user
views. They were not selected by whether the method succeeded. This is a small,
deterministic language evaluation, not an independent population sample or reader
study. The six extension cases are no longer described as held out because pilot
results informed the schema work.

Raw B mean word counts are53.3/48.2/44.5 across the three sets; C rendered means
are74.3/76.0/63.3. C is more formulaic and often longer. Explicit target/direction
wording avoids known ambiguities but does not establish better human readability.
No readability study was performed. Counts for delivered text, including fallbacks,
are in `method_comparison.csv`; raw-prose counts are in `manual_review_summary.json`.

## Failures and automatic/manual disagreement

With the restricted historical local records present, every fixed-case input, saved
original response, repeated B response, automatic result, final review and fallback
is inspectable in canonical notebook 03. Those full records are not included in Git. For the previous
12-case review, see `language_review.txt` and archived notes. Do not label every
rejection a hallucination: one user response correctly converted a signed negative
attribution to a positive decrease magnitude but violated exact-token policy.

The repeated B fixed cases retained six deliveries. Their rejection categories
remain ambiguous signed decreases, wrong input/output-restoration scope, wrong
feature direction, wrong probability target, and the strict-token false positive.
The changed wording in case5 remains faithful to its evidence.

Among extension B outputs, one accepted response says “Restorations for prediction,
probability, and confidence were evaluated.” Those are outputs, not the sensitive
inputs that were restored. The original scope regex misses the preposition “for.”
Manual review rejects it: an explicit validator false negative. The unchanged
control validator is not weakened or retroactively credited with catching it.
Other extension/reserved rejections use ambiguous decreases by signed negatives.

Manual review found no unsupported causal claim, invented sensitive value or
auditor-only disclosure in the user outputs. Those observations are limited to
these records and one coding-assistant review. The review taxonomy and a per-case
decision index (without individual evidence) are in `manual_review_summary.json`.

All A/C rendered assertions matched their supplied catalog values and associations
under this review. Valid IDs cannot establish that the upstream model, SHAP method,
auditor data or facts themselves are correct. The method also offers less freedom
than prose and may omit useful facts. Human review remains required. Successful
automatic validation is not complete semantic correctness or formal privacy.

## Use and inspect

Prefer `--llm-mode bounded` for a reviewable explanation interface (now the CLI
default). `--llm-mode prose` preserves the original configuration for comparison.
Without `--llm`, bounded mode gives an explicitly deterministic template.

```sh
python -m explainability.cli --bundle results/team_57c0b28/inputs/private_epsilon_3.joblib \
  --output results/bounded-demo --llm --llm-mode bounded --model gemma-4-e2b-it
```

Open `notebooks/03_Exercise7_Language.ipynb` to inspect all 22 cases when the relevant
local generation/review records are available; see TEAM_HANDOVER.md for fresh runs. Sources
contain no stored outputs. The complete local comparison and manual review are
under `results/language_refinement_57c0b28/`; aggregate evidence is under
`evidence/language_refinement_57c0b28/`. No individual record should be committed.
