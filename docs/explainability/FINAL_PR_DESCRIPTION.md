The shared Age definition is now **≤37/>37**, and Jaycie’s Q4 update is merged in main. This consolidated PR includes the prior unmerged Q6/Q7 implementation and updates all three contribution notebooks against the actual Q1/Q4 fits from `c54a4126a52b183b58591bd5b3d5ae48fecdf518`. It includes the earlier work represented by draft #2; review this PR rather than merging both separately.

At ε=3, the private model has **86.04% accuracy and 68.45% positive-class F1**. Of 115 errors with confidence ≥0.90, restoring both sensitive inputs corrects 0; all 115 are also Q1 errors. Selected SHAP illustrations, sensitivity tables and natural-language evidence use the updated fitted models.

### Q7 evaluation and pending human review

- **22/22 bounded selections:** Gemma selected allowed evidence-fact IDs and deterministic wording rendered those facts. This is a separate method, not a free-prose quality or human-review score.
- **9/22 automatic prose passes:** 22 separately generated prose answers passed conservative lexical checks in nine cases.
- **7/22 retained prose answers:** seven of those nine survive the existing coding-assistant factuality review. Thirteen automatic rejections plus two additional semantic rejections produce 15 labeled deterministic fallbacks. Some retained answers still exceed the prompt’s two-feature style limit.

Main issues are exact-token rejection of unsigned magnitudes, ambiguous negative decreases, contribution-direction errors and input/output-restoration confusion. Independent human review remains pending. `Q7_REVIEW_GUIDE.md` provides the compact checklist; a complete 22-case review packet is generated locally without new LLM requests and stays out of Git.

### Validation and publication scope

Remote main has no changes since the verified source, so this publication reuses the existing evidence without retraining or new generations. Earlier evidence contains two fresh Q1/Q3/Q4 training runs, identical model predictions/probabilities and 22 matching Q6 aggregate tables, plus SHAP/additivity checks.

Publication checks: **64 tests pass locally**; **62 pass and two cache-dependent tests skip** in an export containing only tracked files, without data or local caches. All three notebooks execute from clean kernels. Their executable cells and scientific outputs are identical to the verified edition; Markdown clarifies Q7 counts and review limitations. Source hashes, dependency consistency, whitespace, archive retention, publication content and links are checked.

The final tree excludes 108 historical/duplicate files, including old notebook copies and evidence editions. Original files remain locally with byte-identical backups and checksums; previous commits are preserved. Current aggregate evidence and required figures remain to support source-only notebook execution and saved online outputs. No dataset, fitted model, raw auditor record, temporary log, secret or machine-specific absolute path is published. **No teammate notebook is changed relative to main.**

### Remaining whole-project issues

Q5/Q8 remain on old age bands. Q5’s final bound and literal epsilon table need owner validation. Q3’s saved fairness output differs from two reproducible local fits. These issues do not feed the Q1/Q4 trees explained here and remain explicitly documented; this PR does not certify whole-project readiness or human-review completion.

See `docs/explainability/PRESENTATION_GUIDE.md`, `Q7_REVIEW_GUIDE.md`, `FINAL_INTEGRATION_AUDIT.md` and `PUBLICATION_AUDIT.md` for the verified results, English oral script and exact scope. This PR is open for team review; no remote merge has been performed.
