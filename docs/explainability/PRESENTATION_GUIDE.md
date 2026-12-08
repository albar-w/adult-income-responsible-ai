# Adult Income presentation preparation

Use the three executed notebooks in `notebooks/review/`. They describe the final binary-age models from upstream `c54a412`. The previous eight-band edition is preserved locally and in Git history; duplicate old notebooks/evidence are excluded from the final PR. Its numerical results are historical.

## Your three notebooks

| Notebook | Purpose and dependency |
| --- | --- |
| 01 Project and Age | Explains the final Age contract, preprocessing, split checks, model results and changes from the previous audit. Reads the reproduced Q1/Q3 and Q4 results. The exploratory threshold 33 is not used. |
| 02 Exercise6 Results | Finds confident errors of Q4, explains them using TreeSHAP, and restores original Age, Sex or both while holding the fitted model fixed. Compares Q4 against Q1. |
| 03 Exercise7 Language | Converts the new SHAP and sensitivity evidence into English using templates, local Gemma prose, and bounded fact selection. Separates automatic checks, assistant review and fallback text. |

Q1 supplies the ordinary decision tree, Q3 supplies fairness context, and Jaycie’s Q4 supplies the private trees at ε=1,2,3,5. Q6 explains Q4, not Q5’s private+fair model. Q7 consumes Q6’s structured evidence. Neither Q5 nor Q8 is a runtime dependency. We do not apply TreeSHAP to a single component and claim it explains a Fairlearn randomized mixture.

## Methods to explain

**Binary Age.** The final threshold is the training median, 37. Ages ≤37 form one group; ages >37 form the other. The same row IDs and labels are used throughout Q1/Q3/Q4: 20,838 training, 5,210 validation and 6,513 test records. Two one-hot columns encode the two age categories. Q1 still contains the discarded supervised threshold experiment; a later cell replaces it with the median before fitting.

**Privacy.** Q4 applies generalized randomized response to the joint Age/Sex pair. Two age groups × two sexes means four possible reports. The true pair is reported with probability `exp(ε)/(exp(ε)+3)`, and each alternative with probability `1/(exp(ε)+3)`. At ε=3 these are about 0.870 and 0.0433. This protects the reported pair; other attributes and labels are not thereby privatized. Releasing multiple reports for the same person also requires privacy composition accounting.

**Confidence.** We use the probability of the predicted class. A confidence of 1 in an uncalibrated tree means a pure fitted leaf, not certainty about a person. The main reporting threshold is ≥0.90; 0.80, 0.95 and 0.99 are sensitivity checks retained from the previous method.

**TreeSHAP.** It decomposes P(>50K) into a reference plus feature contributions. We use the tree-path-dependent reference and sum one-hot column contributions into their original features. A positive contribution raises P(>50K), including for a prediction of ≤50K. Correlation and the reference convention affect attribution. It is not a real-world causal explanation.

**Restoration.** Compare B, the private model on noisy inputs, against C/D/E, the same private model and encoder with Age/Sex/both replaced by their original values. No fitting occurs during this check. Comparing Q1 against Q4 also changes training and model selection, so it cannot isolate inference noise. Restoring both is not necessarily the sum of the two separate effects in a tree.

**Language interface.** The original Gemma prose method generates words from structured evidence. Automatic gates check numbers, directions and disclosure. The bounded method lets Gemma choose permitted fact IDs and uses deterministic wording. The template uses no LLM. They solve different language tasks and must be labeled accurately.

## Verified final results

Accuracy and F1 below are percentages; high-confidence errors use ≥0.90 on the same 6,513 test rows.

| Model | Old accuracy | New accuracy | Old F1 | New F1 | Old → new confident errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 ordinary tree | 86.04 | 85.81 | 68.18 | 67.76 | 117 → 114 |
| Q4 ε=1 | 85.57 | 85.74 | 67.34 | 67.62 | 130 → 128 |
| Q4 ε=2 | 85.69 | 85.86 | 67.00 | 67.44 | 122 → 107 |
| Q4 ε=3 | 85.66 | 86.04 | 67.46 | 68.45 | 119 → 115 |
| Q4 ε=5 | 85.21 | 85.52 | 66.46 | 67.36 | 121 → 120 |

At ε=3 there are 909 errors overall, including 115 confident errors: 12 false positives and 103 false negatives. Restoring both sensitive inputs corrects **0 of those 115**. For this cohort, noise raises wrong-class probability in 10 cases, lowers it in 2 and leaves it unchanged in 103. All 115 are also Q1 errors. Across all test rows, restoring both fixes 22 errors and creates 26 new errors; its effects are not uniformly beneficial.

At ε=1,2,3,5, both-input restoration corrects respectively 3/128, 0/107, 0/115 and 0/120 confident errors. The corresponding historical values were 0/130, 1/122, 0/119 and 1/121. Avoid generalizing from one selected illustration.

At ε=3, marital status and education level have the largest mean absolute grouped SHAP contributions within the confident-error cohort (about 0.1580 and 0.0982 probability units). These are error-conditioned importance summaries, separate from the random 256-row global diagnostic sample.

All seven outcome-selected illustrations now select different source rows. Q1 changes 403 predicted labels; Q4 changes 327/337/423/378 labels at ε=1/2/3/5. Old explanations and waterfalls cannot be reused. At ε=3, 3,967 positive-class probabilities change.

The existing language run has 22 selected cases: 12 primary, six extensions and four reserved language cases (16 auditor views and six user views). Views and purposes can overlap, so these are not 22 independent people. For **free prose**, 22 attempts lead to 9 automatic passes and then 7 retained answers after coding-assistant factuality review; 13 automatic rejections plus two additional semantic rejections yield 15 labeled fallbacks. For the **separate bounded method**, all 22 fact-ID selections are valid and render from supplied facts. The template also passes its fact checks for all 22 cases.

The automatic prose flags include signed-number exact-match rejections, ambiguous negative decreases, direction errors and input/output-restoration confusion. The two extra assistant rejections concern an ambiguous attribution target and wording about output scores. Some retained answers exceed the two-feature style instruction. Thus seven is not a full prompt-compliance score, and 22 valid bounded selections is not a free-prose quality or human-review score. Previous assistant-retained prose was 11/22 on different selected evidence; that does not establish a change in LLM ability.

**Independent human review remains pending.** Use the [compact review checklist](Q7_REVIEW_GUIDE.md) alongside the four published user-view examples or the complete local 22-case packet generated by `python -m explainability.human_review`. Check class and numbers, SHAP directions, input-restoration meaning, audience disclosure, readable style and provenance. Record factual issues separately from style and do not call the assistant’s judgments human approval.

## What the binary change means

The four-category mechanism retains the true joint pair more often than the old sixteen-category mechanism at the same ε (about 0.870 versus 0.572 at ε=3). Models were retrained and random reports changed. The new private metrics improve modestly in this run while Q1 declines slightly. This is a joint preprocessing and retraining change, not a controlled estimate that binary Age improves utility or that privacy improves learning. The Q4 clean control uses a different, smaller search than Q1.

Both fresh executions agree exactly on predictions and probabilities, fitted semantic tree fields, preprocessors and Q3 mixture weights/oracles. Repeated SHAP checks reconstruct the new probabilities. Clean-kernel executions of your three notebooks read only the final aggregate evidence.

## Important limitations and upstream issues

Q3’s saved results still do not reproduce on the recorded local stack. The saved notebook selects bound 0.05; both fresh runs select 0.025. The 0.05 candidate has fresh validation intersection DPD 0.100591, just above the 0.10 cutoff, versus 0.099911 in the saved output. Fresh final Q3 accuracy/F1/DPD are 82.99% / 58.31% / 0.054764; stored values are 83.99% / 61.21% / 0.0953. The cause remains unresolved. This does not change the tree models explained in Q6/Q7.

Q5 still uses eight Age bands. It correctly supplies privatized groups for mitigation and real groups for its final fairness audit, but its final fit uses fixed 0.01 before the sweep chooses `best_bound`; it also includes a literal table for other ε values. Its real-attribute fair comparator is not the final Q3 fit. Q8 uses old bands and copied model settings. Their owners must update and validate them before a whole-project submission claim. In Q5, the assignment reference to Exercise 2 means Exercise 3, as Dimitris clarified.

Tree probabilities are uncalibrated. Correlated proxies remain. Test-selected cases are retrospective diagnostics. Inference restoration does not remove noise from training. Language fact checks are not complete semantic assurance; local serving and removal of direct Age/Sex fields do not provide formal privacy. Q1 fits its encoder on all training rows before inner CV; that exposes category vocabulary across folds, although median binning is unsupervised and no held-out test data is used for model selection. We retain upstream methodology and disclose this limitation.

## Likely professor questions

**Why 37 and not 33?** 37 is the team’s final training-median decision. 33 was an exploratory supervised split that is overwritten before final preprocessing. We verify the final bins and their boundary membership against the source ages.

**Does one-hot encoding still count as binary Age?** Yes: Age has exactly two categories, ≤37 and >37. One-hot encoding changes how those two categories enter the tree; it does not introduce additional age groups.

**Did privacy cause the confident errors?** For the fixed ε=3 tree, restoring both inputs fixes none of the 115 confident errors, though probabilities sometimes change. This supports a limited inference-noise effect in this cohort. Private training can still affect the fitted tree.

**Why does restoration sometimes hurt?** The tree was fitted on noisy inputs and uses interactions. Original values can send a row to a different, less suitable leaf. Original inputs do not guarantee a better prediction from that fitted private model.

**Why can an Age SHAP value be nonzero when restoring Age has no effect?** SHAP compares contributions against its attribution reference across feature coalitions/tree paths. Restoration compares one specific noisy input against its original value. These are different contrasts.

**Why is ε=3 better than ε=5 here?** One seeded private dataset and independently tuned trees do not guarantee monotonic test utility in ε. We report all prespecified budgets without selecting a final privacy level on test performance.

**What does a 1.0 tree probability mean?** The fitted leaf contains only one class under the tree’s frequency estimate. It is not calibrated certainty or a guarantee.

**Why not explain the fair model with one tree?** ExponentiatedGradient is a randomized mixture. One oracle tree is not the whole predictor. Q6 asks for the private Q4 classifier, so mixture explanations are outside this contribution.

**Does bounded mode demonstrate fluent LLM reasoning?** It demonstrates local fact selection and deterministic rendering. Free prose is evaluated separately and can require fallback.

**Is the whole project final?** My Q6/Q7 update and all three reader notebooks are reproduced against merged Q4. Q5/Q8 age alignment and the Q3 saved-output discrepancy remain team issues; independent human language review is pending.

## Short English oral script

“My contribution covers explainability and the language interface. I first integrated Albar’s baseline and Jaycie’s updated private classifiers using the same data splits. Age is now strictly binary: at most 37, or above 37. The threshold is the training median.

“For Exercise 6, I identify errors where the private tree assigns at least 90 percent confidence. TreeSHAP explains the probability of income above fifty thousand. I then keep the model fixed and replace noisy Age, Sex, or both with their original values. This separates inference sensitivity from changes caused by retraining.

“At epsilon three, the private model has 86.04 percent accuracy and 68.45 percent F1. It makes 115 high-confidence errors. Restoring both sensitive inputs corrects none of them, although it changes some probabilities. All 115 are also errors of the ordinary baseline. This suggests that inference noise alone explains little of this cohort. It does not rule out effects of private training.

“For Exercise 7, I turn these explanations into English. I compare a template, local Gemma prose, and bounded fact selection with deterministic wording. On twenty-two selected cases, nine prose answers pass automatic checks, and seven remain after coding-assistant factuality review; the others use a labeled fallback. All twenty-two bounded selections are valid, but this is a narrower task than free prose and does not establish human approval. Independent human review is pending.

“I reproduced the fitted models twice and reran all three notebooks from clean kernels. The main limitations are uncalibrated tree confidence, correlated features, retrospective example selection, and incomplete language validation. Q3’s saved fairness output and the remaining Q5 and Q8 age updates still require team resolution.”
