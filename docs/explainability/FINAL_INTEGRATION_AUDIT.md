# Final binary Age integration audit

The three contribution notebooks and Q6/Q7 have been regenerated against the merged binary-age Q4 implementation. Their numerical results are ready for presentation with the stated limitations. Whole-project submission readiness remains conditional on Q5/Q8 updates, resolution or agreed disclosure of Q3’s saved-output discrepancy, and independent human language review.

## Git and upstream inspection

Fetched `origin` with pruning. Latest inspected remote main is `c54a4126a52b183b58591bd5b3d5ae48fecdf518` (merge of PR 3); the full immutable SHA is in [final_reproduction.json](evidence/team_c54a412/final_reproduction.json). The fetched remote branches are main, `question4` at `500ef47`, `question4-age37` at `eca3df3`, and `yuki/explainability-llm` at `75ec8f7`.

The previous audit’s main was `1967386`. Changes since then:

| Commit | Change and effect |
| --- | --- |
| `d7fd612` | Adds Q2 sustainability implementation, dependencies and documentation. No Q6/Q7 dependency on power measurements. |
| `7772755` | Q1/Q3 change Age to binary. The supervised threshold trial is followed by the final training median of 37. Changes encoders, baseline tree, fairness fits and predictions. |
| `eca3df3` | Q4 changes eight bands to ≤37/>37, reduces joint RR domain from 16 to 4, reruns models using the same splits. |
| `c54a412` | Merges the Q4 update into main. Jaycie’s requested dependency is present in main, not merely announced. |

Relative to the older scientific source `57c0b28`, main also contains Q8 (`8856b56`) and Q5 (`1967386`). Those implementations are present but still use old age bands. All upstream notebook changes have been inspected; none is silently treated as a final validated result.

Integration branch: `yuki/final-age37-integration`, created from the previous contribution branch. The existing nine contribution commits remain ancestors. The uncommitted December 1 documentation/evidence was committed first (`d50ed08`). Main was then merged locally (`693f817`), preserving `.gitignore` protections and both sets of README changes. There was no code/notebook conflict. No history was rewritten. Publication was subsequently authorized on December 8: the finalized branch may be pushed and a PR opened, while remote merging remains unauthorized. See PUBLICATION_AUDIT.md for the publication check.

## Upstream contracts and blockers

**Q1/Q3:** final bins are `(-inf,37]` and `(37,inf]`, using the training median. The exploratory threshold 33 is overwritten before final Age encoding and fitting. Q3 sensitive groups are captured before one-hot encoding and use those same binary groups. Age remains one binary variable encoded into two indicator columns. The final parameter grid is 224 candidates × five folds, plus refit.

**Q4:** uses `age_threshold=37`, right-inclusive bins and labels `≤37`, `>37`. Q1/Q3/Q4 agree in ordered training/validation/test row IDs and labels. Runtime checks reconstruct both encodings from source ages, verify membership at the boundary, and compare untouched non-sensitive source columns. Train/validation/test sets are disjoint and cover all source rows. RR uses a four-category joint pair, seed 42, draws in order 3,1,2,5. The instrumentation captures each actual final epsilon-specific model before its variable is overwritten.

**Q5:** unchanged since `1967386`; still eight bands. It correctly uses private sensitive groups during mitigation and real sensitive groups in the final fairness evaluation. Its validation sweep uses private groups; final original-group auditing is explicitly separate. However, the final private+fair fit occurs with fixed bound 0.01 before `best_bound` is selected, and the multi-epsilon comparison is a literal entered table. Its fair comparator is separately trained with Q4-derived parameters and fixed 0.01 rather than Q3’s selected final model. One relevant real-attribute fit has a null saved execution count. Owner action: adopt binary 37, confirm matching splits, correct final selection/refit, regenerate the epsilon table from execution and compare against an actual aligned Q3 model. Dimitris’s correction makes the reference to Exercise 2 in Q5 refer to Exercise 3.

**Q8:** uses old fixed eight-band `age_band`, including multiclass reconstruction and copied classifier/fairness settings. Its split procedure is compatible with seed-42 stratification, but its fitted models and age-based numerical claims are not the current Q1/Q3/Q4 models. Owner action: align Age and shared model dependencies, rerun affected sections and update conclusions. It is not executed or accepted as final evidence here.

**Dependency scope:** Q6 explains Q4 and compares against Q1. Q7 consumes Q6 payloads. Q3 provides contextual metrics only. Q5 and Q8 supply no imports, files, models or predictions to the three contribution notebooks. No mixture-level explainer is needed to fulfill Q6/Q7’s actual assignment scope. The introductory Age notebook was also affected and has been updated; the old validation-only Age experiment remains historical rather than being rerun as another final model.

## Reproduction results

[Alignment evidence](evidence/team_c54a412/alignment.json) binds the source notebook hashes, dataset SHA-256 and ordered split hashes. Source data SHA-256 is `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`. Split sizes are 20,838 / 5,210 / 6,513. All four teammate notebooks remain byte-identical to fetched main. No upstream change was made to simplify extraction.

Two separate empty result directories were used. Each run executes all Q4 code and all Q1/Q3 code, including EDA and the discarded threshold trial, in fresh kernels. Q2 hardware sustainability cells are outside the reproduction scope; they require the owner’s hardware assumptions, CodeCarbon and Impact Framework. Only Q1 grid parallel workers were capped at two. No algorithm, parameter search, RNG order or prompt was changed.

The environment is Python 3.12.16 on macOS ARM64. Every package in the unchanged explainability lockfile matches the installed version; `pip check` passes. NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, sklearn 1.9.1, Fairlearn 0.15.0 and SHAP 0.54.1 are recorded with the complete package manifest. This is a same-stack reproduction, not a fresh installation or recreation of Albar’s kernel.

Both runs agree exactly in fitted encoders, every named fitted tree field, predictions, probabilities, Q3 candidate metrics, selected bound, final mixture weights, oracle trees and mixture probabilities. SHAP is repeated on 32 records per tree and checked for probability additivity. The full Q6 analysis is repeated from the independently fitted models: [all 22 common aggregate CSVs match exactly](evidence/team_c54a412/repeated_analysis.json). Fixed-model fingerprints also prove that restoration analysis does not modify a fitted model or encoder.

Raw joblib tree hashes differ for ε=2 and ε=5 because the structured node arrays have unused padding bytes with different values. All named fields and predictions are identical. The audit hashes all named fields and fitted attributes, excluding only unused padding; a regression test verifies that changing a real threshold still changes that fingerprint. These differences are serialization artifacts, not retraining disagreement.

**Saved versus fresh upstream results:** Q1 and Q4 match their saved rounded results. Q3 does not. Stored Q3 selects bound 0.05; both new runs select 0.025. The 0.05 candidate has fresh validation intersection DPD 0.100591, exceeding the 0.10 cutoff, while saved DPD is 0.099911. Fresh final Q3 accuracy/F1/intersection DPD are 0.8298787041 / 0.5831452220 / 0.0547636333; stored rounded values are 0.8399 / 0.6121 / 0.0953. The cause remains unresolved, consistent with the earlier need for the author’s exact environment and execution evidence. Repeated local agreement does not validate the stored fairness values. This discrepancy is separate from the expected Q1/Q4 differences after replacing Age.

## Old and new Q6 results

See [the full A/B/C/D/E comparison](evidence/team_c54a412/old_new_metrics.csv), [prediction changes](evidence/team_c54a412/old_new_prediction_changes.csv), and [presentation guide](PRESENTATION_GUIDE.md). The old edition remains source-qualified to `57c0b28`; no old evidence was relabeled.

| Model | Old accuracy | New accuracy | Old positive F1 | New positive F1 | Confident errors old → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 | .860433 | .858130 | .681834 | .677599 | 117 → 114 |
| Q4 ε=1 | .855673 | .857362 | .673384 | .676194 | 130 → 128 |
| Q4 ε=2 | .856902 | .858591 | .669972 | .674443 | 122 → 107 |
| Q4 ε=3 | .856595 | .860433 | .674564 | .684485 | 119 → 115 |
| Q4 ε=5 | .852142 | .855213 | .664577 | .673589 | 121 → 120 |

At ε=3, 909 test errors include 115 with confidence ≥0.90: 12 FP and 103 FN. Both-input restoration corrects 0/115. Noise raises wrong-class probability in 10 of those errors, lowers it in 2 and leaves it unchanged in 103. All 115 are also Q1 errors. Across all rows, both-input restoration fixes 22 errors and introduces 26. At ε=1/2/3/5 the confident-error correction counts are 3/0/0/0 (denominators 128/107/115/120).

All seven local illustration policies select different rows after the update. Q1 changes 403 labels; Q4 changes 327/337/423/378 labels and 3,547/3,660/3,967/4,042 probabilities at ε=1/2/3/5. New selected cases, probabilities, grouped SHAP, waterfalls, sampled-global importance, confidence/reliability plots, restoration tables and baseline overlaps were regenerated. Comparisons of selected-example probabilities concern different selected rows and are not paired treatment effects.

The binary joint domain raises true-pair retention at ε=3 from about .572 to .870. Multiple encodings, noise realizations and fitted models changed, so utility differences cannot be attributed solely to one preprocessing choice. Q4’s saved Q1 comparison row is manually entered and rounded; Q6 uses the actual reproduced Q1 predictions. The smaller Q4 clean-control grid and feature order produce a separate comparator.

## Updated Q7 results

All Q7 structured cases and generations use the new Q6 outputs. Existing deterministic primary/effect/baseline and confidence-stratified extension/reserved selection policies are reapplied without prompt tuning. Original local Gemma prose, deterministic templates and bounded fact selection are all retained.

The model is the installed `gemma-4-e2b-it` served only on loopback, with context 4096, temperature 0 and output budget 1800. The installed GGUF identity/runtime details are recorded with the language provenance. Prompts are unchanged and SHA-256 bound. No sensitive record was sent to an external LLM endpoint.

| Set | Cases | Prose automatic passes | Prose after assistant review | Final fallbacks | Valid bounded selections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 12 | 6 | 6 | 6 | 12 |
| Extension | 6 | 1 | 0 | 6 | 6 |
| Reserved language cases | 4 | 2 | 1 | 3 | 4 |
| Total | 22 | 9 | 7 | 15 | 22 |

Templates also pass fact checks in 22/22. Assistant review rejects two automatically accepted ambiguous descriptions: a negative-class “prediction lowered” rather than P(>50K), and ambiguous language about modifying output scores rather than restoring inputs. Other observed issues include negative signed decreases, incorrect directions, output-restoration claims and exact-token false rejections of unsigned magnitudes. Feature-count style violations are recorded separately from factual faithfulness. Independent human review remains pending. The prose path is 22 attempts → 9 automatic passes → 7 retained after assistant factuality review, with 15 fallbacks (13 + 2). Bounded selection is a separate method, and seven retained prose answers are not full prompt-style compliance. The [Q7 review guide](Q7_REVIEW_GUIDE.md) and complete local 22-case packet provide the remaining checklist.

The former 22-case edition, retained locally and in Git history, had 12 automatic prose passes, 11 deliveries after assistant review and 22 valid bounded selections. The evidence and selected cases differ, so the change is not an estimate of declining LLM ability. Bounded selection constrains facts and wording and does not demonstrate improved unrestricted prose. Local generations are not assumed bitwise deterministic, even at temperature zero. Reviewed decisions are bound to exact raw-record hashes and cannot be reused for a new run.

## Assignment coverage and leakage review

The original `Project.pdf` asks Q6 to explain confident errors of the private classifier and investigate the role of noisy Age/Sex with auditor access to original values. The renewed analysis supplies confident FP/FN cases, probability-space SHAP and separate/joint fixed-model restorations. Q7 asks for a natural-language interface to an explanation method; actual local prose and bounded selection are both demonstrated with explicit fallback provenance. Your first notebook explains dependencies and the final Age contract.

The supplied authoritative clarification resolves “binarize” to exactly two categories and corrects Q5’s Exercise 2 reference to Exercise 3. The PDF’s printed December 10, 2025 upload date is historical; this audit uses the user’s stated upcoming presentation rather than treating that printed date as the current schedule.

Test data is used for final performance and retrospective error/explanation analysis, not hyperparameter selection, age-median selection or fairness-bound selection. Q1 fits its unsupervised encoder on the full training split before inner CV, exposing vocabulary across folds; this upstream limitation is disclosed rather than refactored. Q4’s pipeline fits encoders within CV and refits on train+validation. Original Age is removed before classification; no true sensitive attributes replace noisy training data in Q6. Auditor restorations deliberately use original values at inference only.

Reader notebooks contain aggregates and limited selected excerpts, without original IDs, input profiles, sensitive values, model binaries, full payloads or raw language logs. Seven public waterfall projections preserve the total probability contribution while combining restricted details. Selected user-view prose is unchanged and labeled accepted/rejected/fallback. Disclosure minimization does not establish anonymity or formal DP. Historical exploratory Age results are clearly separated from the final threshold.

## Validation and release scope

All three updated canonical notebooks execute from clean kernels; review editions bind their canonical source hashes. A separate export without `.git`, datasets, model caches or local results checks that the reader notebooks run from committed evidence alone. Automated tests cover the original methods, historical publication guards, final source/age contracts, numerical claims, serialization-padding handling and current output disclosure. The original verification record is [validation.json](evidence/team_c54a412/validation.json); final publication counts and checks are in [publication_check.json](evidence/team_c54a412/publication_check.json).

Local private records remain under ignored `results/team_c54a412`, `results/team_c54a412_repeat`, `results/walkthrough_c54a412` and `results/language_c54a412`. Earlier directories remain intact. Historical notebooks/evidence and former documentation remain locally at their original paths and in a byte-identical ignored backup under `results/publication_archive_9705f11/`; they are excluded from the final PR file set. Git history is preserved. Compact old/new comparisons remain published. No models, raw records or credentials belong in the PR.

Q6/Q7 are ready for a scoped review/merge with the documented limitations; a whole-project submission claim remains blocked by upstream Q5/Q8 alignment and the Q3 discrepancy. Human semantic review of the selected new language examples is recommended before delivery. The user has authorized pushing and opening a PR after publication checks. Remote merging is not authorized. Independent human review remains pending.
