# Final Q6 and Q7 publication audit

The December 8 publication uses the existing verified binary-age experiment edition. Remote main remains `c54a4126a52b183b58591bd5b3d5ae48fecdf518`; there are no new Q5, Q8 or upstream model commits since that source. No model was retrained, no new LLM generation was requested, and no scientific method or evaluation policy changed during publication preparation.

## Complete scope and preservation

This consolidated PR includes all previously unmerged Q6/Q7 implementation, the age-37 extraction update, current aggregate evidence, three canonical notebooks, three saved review notebooks, tests and presentation documentation. It contains the earlier work represented by draft PR #2; review this consolidated PR rather than merging both separately. The older draft is left untouched.

The full diff was reviewed against fetched main. All four teammate notebooks, their source outputs, sustainability requirements and `aidocs` files remain byte-identical to main. The README retains the team’s installation and sustainability instructions. All existing commits remain ancestors; no history is rewritten and no remote merge is authorized.

To keep the final PR file set focused, **107 historical or duplicate files totaling 2,069,792 bytes** were removed from the publication index, including six historical notebook copies, old experimental evidence, duplicate reports and one unused standalone current SHAP image. Every original file remains at its original local path. Byte-identical backup copies and their SHA-256 manifest are under ignored `results/publication_archive_9705f11/`. Original model caches, raw generations and auditor records remain untouched. Existing Git history also retains earlier editions; final-tree cleanup does not erase historical Git objects.

The published old/new comparison tables retain the relevant historical results without duplicating whole editions. Current PNG inputs are retained because the source-only reader notebooks use them; the saved notebook outputs deliberately embed those figures for online reading. This duplication serves the requested offline reproduction and saved-output use cases. The largest changed file is the current Q6 executed notebook, below 1 MB. No dataset, model binary, cache, temporary log or full auditor review packet belongs in the final tree.

## Q7 review meaning

The saved generation evidence is unchanged. Revalidation confirms **22 separate bounded fact selections**, each valid under its fact-ID rules and exactly rendered from supplied evidence. Separately, free prose has **22 attempts → 9 automatic passes → 7 retained under the existing assistant factuality policy**. The 15 prose fallbacks consist of 13 automatic rejections plus two additional semantic rejections. Some retained answers violate the prompt’s two-feature style limit. These counts do not claim independent human approval or full prompt compliance.

The [Q7 review guide](Q7_REVIEW_GUIDE.md) explains the overlapping rejection categories and provides a compact checklist. The Q7 notebook includes the same definitions beside four unchanged selected user-view excerpts. The complete existing 22-case packet can be generated with `python -m explainability.human_review`; it stays under ignored `results/q7_human_review/`, with every independent-human decision initially Pending. No human review has been marked complete.

## Validation and consistency

The three reader notebooks execute from clean kernels. Their executable cells and saved scientific outputs are exactly identical to the verified edition at `9705f11`; only explanatory Markdown is clarified. That includes all numerical tables, predictions/probabilities shown, figures and generated explanation excerpts. A misleading sentence denying test-based explanation selection was corrected: test labels do select retrospective error illustrations, while they do not select models or the Age threshold.

The local suite passes 64 tests, including the actual final binary-age model-cache and casebook replay checks. A separate export containing only tracked submission files, without `.git`, datasets, model caches, untracked historical files or preexisting results, executes all three notebooks and passes 62 tests with two expected cache-dependent skips. The current publication guards test the current review notebooks rather than requiring archived duplicates. A review-packet test checks escaping of generated markup and Pending human decisions.

The existing two-training-run and 22-identical-Q6-table evidence is reused unchanged. Publication adds no training or generation claims. The full final tree and the unmerged commit-history text/notebook outputs are scanned for secrets and machine-specific paths. All published Markdown links and figure dependencies are checked against the tracked file set. Git whitespace, package consistency, source/evidence hashes and archive retention are checked separately. Exact inventory, sizes and check results are in [publication_check.json](evidence/team_c54a412/publication_check.json); raw diagnostics stay local.

## Readiness

Q6/Q7 are ready for a scoped team PR and presentation with the documented language-review qualification. Independent human review is still pending. Whole-project readiness remains conditional on Q5/Q8 binary-age alignment and owner validation, and resolution or agreed disclosure of Q3’s saved-versus-reproduced fairness discrepancy. Those contributions are not silently replaced or certified by this PR. The user authorized pushing this branch and opening a PR targeting main, but not remote merging.
