# Age representation comparison — validation only

Exploratory results; no official model or team method has been changed.

All four use the same 20,838 training / 5,210 validation rows, cleanup, one-hot encoding and fixed entropy tree (depth unrestricted, leaf minimum20, seed42). No per-option tuning or test-set selection.

Albar: training-fitted entropy depth3 age tree, min leaf5%; cuts20.5,23.5,26.5,28.5,30.5,35.5,61.5; original outer edges use min/max across splits. Our controlled A uses infinite outer edges to avoid that test influence.
Jaycie: predefined left-inclusive edges25,30,35,40,50,60,70, with infinite outer bounds. The notebook gives no rationale for choosing these specific cutoffs.

| Option | Categories | Inner cuts | Accuracy | Precision >50K | Recall >50K | F1 >50K | ROC-AUC | Min native Age×Sex n |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| A learned 8 bands | 8 | [20.5, 23.5, 26.5, 28.5, 30.5, 35.5, 61.5] | 0.8514 | 0.7503 | 0.5745 | 0.6507 | 0.8906 | 81 |
| B fixed 8 bands | 8 | [25, 30, 35, 40, 50, 60, 70] | 0.8501 | 0.7380 | 0.5857 | 0.6530 | 0.8954 | 42 |
| C learned binary | 2 | [28.5] | 0.8543 | 0.7510 | 0.5912 | 0.6616 | 0.8963 | 623 |
| D fixed binary35 | 2 | [35] | 0.8509 | 0.7289 | 0.6064 | 0.6620 | 0.8917 | 862 |

## Empirical interpretation

Compared with A, C learned binary changes accuracy by +0.29 percentage points and F1 by +1.09 points.
Compared with A, D fixed binary35 changes accuracy by -0.06 percentage points and F1 by +1.13 points.
In this controlled setup, neither binary option shows severe performance degradation: accuracy is similar and positive-class F1 is slightly higher. This does not establish equivalence or guarantee the same result after privacy/fairness mitigation.
C learned binary minus A, accuracy: paired 95% bootstrap interval [-0.42, +0.96] percentage points.
C learned binary minus A, positive_f1: paired 95% bootstrap interval [-0.48, +2.73] percentage points.
D fixed binary35 minus A, accuracy: paired 95% bootstrap interval [-0.61, +0.48] percentage points.
D fixed binary35 minus A, positive_f1: paired 95% bootstrap interval [-0.18, +2.47] percentage points.
Paired validation-bootstrap intervals are in paired_bootstrap_vs_A.csv. They condition on these fitted models, do not include training-set variability, and are exploratory. Do not generalize a small difference into a universal performance claim.

## Conditional recommendations — team/professor decision remains open

The PDF says 'binarize Age' without defining it. Distinguish a two-category Age variable from multiple categories subsequently encoded as one-hot binary columns; the professor has not confirmed which interpretation is intended.
If two Age categories are required: compare C's supervised, training-only split with D's simple predeclared35 rule. C can adapt to the training cohort but must be saved and fitted inside folds if used in CV; D is easier to explain/reproduce but is not universally meaningful. Agree one rule before adopting it.
If multi-band one-hot is accepted: B is simple and already used in Q4; A is adaptive but has fold-fitting/provenance requirements. Use the same definition in all classifiers/protected-group evaluations, not a performance-only automatic winner.
A and B preserve more age detail but create16 Age×Sex groups, including smaller support. Binary options have4 joint groups and are simpler but lose within-bin detail. Native-group fairness scores change meaning with the grouping; compare the common true audit grouping separately.
At fixed epsilon, a4-category rather than16-category randomized-response domain changes true-pair retention and count-estimation conditioning, not the formal epsilon-LDP level. That alone does not guarantee better prediction utility.

Albar/Jaycie/Umer need a shared edge list, boundary inclusivity, labels, fixed split IDs and metadata for the noise mechanism. A change requires refitting classifiers, regenerating privatized responses, updating fairness groups, repeating affected sustainability measurements, and rerunning6/7. Umer's Q5 is not reimplemented here.

## WhatsApp draft

Quick validation-only Age check: same rows/tree/settings, no tuning or test selection. Learned8 bands: acc 0.8514, F1 0.6507; fixed8: 0.8501/0.6530; learned binary (cut [28.5]): 0.8543/0.6616; binary35: 0.8509/0.6620. These results test the 'binary is horrible' concern for this fixed setup, not every model. We still need the professor's interpretation and one agreed definition for Q1/3/4/5. No official model changed. I saved support counts, paired uncertainty and privacy-domain probabilities too.
