# Publication hygiene review

Publication-only cleanup of the Q6/Q7 contribution after `a6d2f36`, compared with
upstream `57c0b28`. No scientific rerun, model training, SHAP calculation, LLM
request or evaluation decision change was performed.

## Scope and findings

All **128 existing contribution paths** added/modified relative to `origin/main`
were inspected: 22 Python files, six notebooks, 38 CSVs, 23 JSON documents, nine
standalone PNGs, 29 Markdown/text documents and one ignore file. Inspection covered
full notebook sources, non-image output MIME data, metadata and embedded images;
all standalone images were visually checked. The PR title/description were also
reviewed. The title remains appropriate; the description corrects Q5 attribution.

Findings were internal message drafts/references in current and archived documents,
obsolete Q5 ownership, direct personal address, unnecessary authentication/access
notes, local-machine assumptions, ambiguous canonical-versus-review output wording,
old publication/test status presented without temporal context, and prose spacing.
Confirmed responsibilities are Q1 Albar, Q2 Sofía, Q3 Albar, Q4 Jaycie, Q5 Gustavo,
Q6/Q7 Yiqing and Q8 Umer. Scientific author/source attribution remains intact.
Actual LLM prompts, coding-assistant review disclosures, original commit references,
numeric results and methodological limitations are retained.

## Modified files and disposition

Repository-relative paths below enumerate every cleanup file; this review record
is the one additional documentation file.

| File | Correction |
|---|---|
| `docs/explainability/AGE_METHOD_AUDIT.md` | Repair prose spacing without changing numeric values or code references. |
| `docs/explainability/PR_DESCRIPTION.md` | Remove obsolete Q5 attribution; retain integration blocker. |
| `docs/explainability/REVIEW_GUIDE.md` | Remove message-draft reference and local-machine assumptions; distinguish canonical/review outputs and historical/default-path replay. |
| `docs/explainability/TEAM_HANDOVER.md` | Record all confirmed Q1–Q8 owners; use neutral upstream coordination language. |
| `docs/explainability/audit.txt` | Remove unnecessary authentication/access notes and conversational attribution; retain dated source audit. |
| `docs/explainability/development_report_draft.txt` | Mark development fixture as historical; remove personal publication-approval instruction. |
| `docs/explainability/evidence/age_57c0b28/TEAM_AGE_SUMMARY.md` | Remove entire internal message section and obsolete Q5 ownership; retain scientific summary. |
| `docs/explainability/integration.txt` | Replace communication-draft references and obsolete Q5 ownership with technical integration requirements. |
| `docs/explainability/language_quality_review.md` | Clarify that complete historical case inspection requires restricted local records; repair prose spacing. |
| `docs/explainability/pre_push_review.txt` | Mark dated pre-publication status; remove obsolete approval/push proposal; neutralize Q5 attribution and repair prose spacing. |
| `docs/explainability/report_draft.txt` | Replace personal push-approval wording, neutralize Q5 scope, clarify the language-reproduction limit and mark original validation counts as historical. |
| `docs/explainability/report_short.txt` | Replace obsolete Q5 owner with role-based coordination. |
| `docs/explainability/reports/integration_87dffe6.txt` | Replace archived private-message draft with durable technical requirements; mark historical record. |
| `docs/explainability/reports/report_draft_87dffe6.txt` | Remove obsolete personal publication instruction; label original validation section as historical. |
| `docs/explainability/reports/team_audit_87dffe6.txt` | Replace unsent-request wording with coordination requirements; distinguish historical publication state and current ownership. |
| `docs/explainability/team_audit.txt` | Correct Q5 attribution; replace unsent requests; label historical publication state and retain source observations. |
| `explainability/README.md` | Remove message reference and machine-specific environment assumptions; correct README-status and ambiguous metric-match claims and distinguish historical replay. |
| `explainability/age_experiment.py` | Correct summary renderer so removed communication section and Q5 attribution cannot regenerate. |
| `explainability/build_walkthroughs.py` | Correct ownership, reader address, scope and spacing in notebook generator; retain all scientific computations. |
| `notebooks/01_Project_and_Age.ipynb` | Regenerate corrected Markdown and presentation text; remain output-free. Notebook 02 changes only spacing in a casebook-status message. |
| `notebooks/02_Exercise6_Results.ipynb` | Regenerate corrected Markdown and presentation text; remain output-free. Notebook 02 changes only spacing in a casebook-status message. |
| `notebooks/03_Exercise7_Language.ipynb` | Regenerate corrected Markdown and presentation text; remain output-free. Notebook 02 changes only spacing in a casebook-status message. |
| `notebooks/review/01_Project_and_Age_executed.ipynb` | Regenerate corrected narration from canonical source and refresh source hashes; every stored output object remains identical. |
| `notebooks/review/02_Exercise6_Results_executed.ipynb` | Regenerate corrected narration from canonical source and refresh source hashes; every stored output object remains identical. |
| `notebooks/review/03_Exercise7_Language_executed.ipynb` | Regenerate corrected narration from canonical source and refresh source hashes; every stored output object remains identical. |
| `docs/explainability/PUBLICATION_HYGIENE.md` | Scope, complete change inventory, checks and retained limits. |

## Verification and limits

- **59 tests pass**, including canonical-output and executed-disclosure guards.
- All three review editions were regenerated from existing verified local evidence.
  Every stored output object is exactly unchanged: 13 PNGs, all table/HTML/text data,
  nine displayed quotations, automatic decisions and fallback/selection records.
- All **70 existing CSV/JSON/PNG evidence files are byte-identical**. Only the Age
  summary's non-scientific narrative changed within the evidence directory.
- Age experiment computational function ASTs are identical; only its summary
  renderer changes. Canonical notebooks 01/03 change no code-cell sources;
  notebook 02 changes only spacing in its casebook-status message.
- Both official upstream notebooks are byte-identical. No model/schema/configuration,
  prompt, reserved-case selection, source version or disclosure restriction changes.
- All 41 pre-existing relative Markdown links resolve. Sources, output MIME data,
  image/notebook metadata and branch-history blobs were checked for credentials,
  personal paths, private payloads and unexpected binary artifacts; no unresolved
  disclosure finding was identified. Scans complement inspection, not a secrecy proof.
- Earlier source-hash/test-count evidence remains a historical execution record;
  its hashes are not rewritten to pretend it describes this wording cleanup.
- This audits the contribution, not already-published upstream individual previews.
  Prior commits retain their earlier wording because history is not rewritten.
  Scientific blockers and the restricted historical-language rebuild limitation
  remain documented in TEAM_HANDOVER.md. PR #2 remains draft and unmerged.

## Inspected existing contribution paths

The baseline inventory below is relative to `origin/main` before adding this audit
record. Entries retained without edits passed the scoped inspection.

- `.gitignore`
- `README.md`
- `docs/explainability/AGE_METHOD_AUDIT.md`
- `docs/explainability/PR_DESCRIPTION.md`
- `docs/explainability/REVIEW_GUIDE.md`
- `docs/explainability/TEAM_HANDOVER.md`
- `docs/explainability/audit.txt`
- `docs/explainability/development_report_draft.txt`
- `docs/explainability/evidence/age_57c0b28/TEAM_AGE_SUMMARY.md`
- `docs/explainability/evidence/age_57c0b28/age_validation_comparison.png`
- `docs/explainability/evidence/age_57c0b28/common_audit_group_support.csv`
- `docs/explainability/evidence/age_57c0b28/native_group_support.csv`
- `docs/explainability/evidence/age_57c0b28/paired_bootstrap_vs_A.csv`
- `docs/explainability/evidence/age_57c0b28/privacy_domain_probabilities.csv`
- `docs/explainability/evidence/age_57c0b28/provenance.json`
- `docs/explainability/evidence/age_57c0b28/validation_metrics.csv`
- `docs/explainability/evidence/development_comparison.csv`
- `docs/explainability/evidence/development_epsilon1_sensitivity.png`
- `docs/explainability/evidence/development_epsilon1_shap_importance.csv`
- `docs/explainability/evidence/development_epsilon1_shap_importance.png`
- `docs/explainability/evidence/development_epsilon1_shap_intervention.json`
- `docs/explainability/evidence/handover_da60a67/reproduction.json`
- `docs/explainability/evidence/language_refinement_57c0b28/bounded_selection_prompt.txt`
- `docs/explainability/evidence/language_refinement_57c0b28/manual_review_summary.json`
- `docs/explainability/evidence/language_refinement_57c0b28/method_comparison.csv`
- `docs/explainability/evidence/language_refinement_57c0b28/original_prompt_87dffe6.txt`
- `docs/explainability/evidence/language_refinement_57c0b28/pilot/bounded_selection_prompt.txt`
- `docs/explainability/evidence/language_refinement_57c0b28/pilot/method_comparison.csv`
- `docs/explainability/evidence/language_refinement_57c0b28/pilot/original_prompt_87dffe6.txt`
- `docs/explainability/evidence/language_refinement_57c0b28/pilot/provenance.json`
- `docs/explainability/evidence/language_refinement_57c0b28/provenance.json`
- `docs/explainability/evidence/llm_evaluation_summary.json`
- `docs/explainability/evidence/pre_push_e6727e4/claims_verification.json`
- `docs/explainability/evidence/pre_push_e6727e4/fairness_stored_vs_reproduced.csv`
- `docs/explainability/evidence/pre_push_e6727e4/history_publication_scan.json`
- `docs/explainability/evidence/pre_push_e6727e4/notebook_output_verification.json`
- `docs/explainability/evidence/refinement_provenance.json`
- `docs/explainability/evidence/reproduction_fairness_validation.csv`
- `docs/explainability/evidence/reproduction_parameters.json`
- `docs/explainability/evidence/reproduction_test_summary.csv`
- `docs/explainability/evidence/source_only_57c0b28/reproduction.json`
- `docs/explainability/evidence/team_57c0b28/alignment.json`
- `docs/explainability/evidence/team_57c0b28/baseline_fairness_test_summary.csv`
- `docs/explainability/evidence/team_57c0b28/baseline_fairness_validation.csv`
- `docs/explainability/evidence/team_57c0b28/baseline_private_comparison.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_1_shap_importance.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_1_shap_intervention_relationship.json`
- `docs/explainability/evidence/team_57c0b28/epsilon_1_stratified_summary.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_1_summary.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_2_shap_importance.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_2_shap_intervention_relationship.json`
- `docs/explainability/evidence/team_57c0b28/epsilon_2_stratified_summary.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_2_summary.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_3_sensitivity.png`
- `docs/explainability/evidence/team_57c0b28/epsilon_3_shap_importance.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_3_shap_importance.png`
- `docs/explainability/evidence/team_57c0b28/epsilon_3_shap_intervention_relationship.json`
- `docs/explainability/evidence/team_57c0b28/epsilon_3_stratified_summary.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_3_summary.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_5_shap_importance.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_5_shap_intervention_relationship.json`
- `docs/explainability/evidence/team_57c0b28/epsilon_5_stratified_summary.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_5_summary.csv`
- `docs/explainability/evidence/team_57c0b28/epsilon_baseline_comparison.png`
- `docs/explainability/evidence/team_57c0b28/execution_environment.json`
- `docs/explainability/evidence/team_57c0b28/five_condition_metrics.csv`
- `docs/explainability/evidence/team_57c0b28/fixed_model_checks.json`
- `docs/explainability/evidence/team_57c0b28/language_evaluation_summary.json`
- `docs/explainability/evidence/team_57c0b28/privacy_count_results.csv`
- `docs/explainability/evidence/team_57c0b28/privacy_estimated_counts.csv`
- `docs/explainability/evidence/team_57c0b28/privacy_reported_counts.csv`
- `docs/explainability/evidence/team_57c0b28/privacy_test_summary.csv`
- `docs/explainability/evidence/team_57c0b28/privacy_true_counts.csv`
- `docs/explainability/evidence/team_57c0b28/private_model_provenance.json`
- `docs/explainability/evidence/team_57c0b28/private_thresholds_and_restorations.csv`
- `docs/explainability/evidence/walkthrough_57c0b28/confidence_distributions.png`
- `docs/explainability/evidence/walkthrough_57c0b28/confusion_counts.csv`
- `docs/explainability/evidence/walkthrough_57c0b28/diagnostic_provenance.json`
- `docs/explainability/evidence/walkthrough_57c0b28/private_diagnostics.csv`
- `docs/explainability/evidence/walkthrough_57c0b28/reliability_bins.csv`
- `docs/explainability/evidence/walkthrough_57c0b28/reliability_diagnostic.png`
- `docs/explainability/evidence/walkthrough_57c0b28/sample_global_shap.csv`
- `docs/explainability/evidence/walkthrough_57c0b28/sample_global_shap_epsilon3.png`
- `docs/explainability/independent_reproduction_check.md`
- `docs/explainability/integration.txt`
- `docs/explainability/language_quality_review.md`
- `docs/explainability/language_review.txt`
- `docs/explainability/pre_push_review.txt`
- `docs/explainability/report_draft.txt`
- `docs/explainability/report_short.txt`
- `docs/explainability/reports/integration_87dffe6.txt`
- `docs/explainability/reports/language_review_87dffe6.txt`
- `docs/explainability/reports/report_draft_87dffe6.txt`
- `docs/explainability/reports/team_audit_87dffe6.txt`
- `docs/explainability/review_publication_check.md`
- `docs/explainability/team_audit.txt`
- `explainability/README.md`
- `explainability/__init__.py`
- `explainability/age_experiment.py`
- `explainability/analysis.py`
- `explainability/build_walkthroughs.py`
- `explainability/cli.py`
- `explainability/development.py`
- `explainability/evaluate_language.py`
- `explainability/grounded_language.py`
- `explainability/language.py`
- `explainability/language_comparison.py`
- `explainability/reproduce.py`
- `explainability/review_notebooks.py`
- `explainability/source_only_check.py`
- `explainability/team_experiments.py`
- `explainability/team_inputs.py`
- `explainability/walkthrough_data.py`
- `notebooks/01_Project_and_Age.ipynb`
- `notebooks/02_Exercise6_Results.ipynb`
- `notebooks/03_Exercise7_Language.ipynb`
- `notebooks/review/01_Project_and_Age_executed.ipynb`
- `notebooks/review/02_Exercise6_Results_executed.ipynb`
- `notebooks/review/03_Exercise7_Language_executed.ipynb`
- `notebooks/review/README.md`
- `requirements-explainability.lock.txt`
- `requirements-explainability.txt`
- `tests/test_age_and_grounding.py`
- `tests/test_executed_review_publication.py`
- `tests/test_explainability.py`
- `tests/test_handover.py`
- `tests/test_team_integration.py`
- `tests/test_walkthrough_publication.py`
