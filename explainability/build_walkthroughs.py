"""Create source-only educational notebooks; execute copies under ignored results."""
import argparse
from pathlib import Path
import sys
import hashlib

import nbformat as nbf


SETUP = '''from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image, JSON
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'explainability').is_dir() and (p/'ProjectNotebook.ipynb').exists())
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
E = ROOT/'docs/explainability/evidence'
TEAM = E/'team_57c0b28'
LOCAL = ROOT/'results'
pd.set_option('display.max_columns', 16)
'''


def notebook(cells):
    contents=[]
    for i,(kind,text) in enumerate(cells):
        cell=nbf.v4.new_markdown_cell(text) if kind=='md' else nbf.v4.new_code_cell(text)
        cell.id='h420-'+hashlib.sha256(f'{i}|{text}'.encode()).hexdigest()[:12]
        contents.append(cell)
    return nbf.v4.new_notebook(cells=contents, metadata={'kernelspec':{'display_name':'Python 3 (project environment)','language':'python','name':'python3'},
                                         'language_info':{'name':'python'}})


def definitions():
    one = [
        ('md', '# 1. Project architecture, privacy, and the Age decision\n\nOpen this notebook first. It reads saved aggregate evidence and the existing Python modules; it does not train an alternative official model. Source notebooks have no stored outputs. Use the project Python environment in VS Code.\n\nSource rows → stable split IDs → actual fitted baseline/private pipelines → frozen-model predictions → SHAP/restorations → structured evidence → local language interface.\n\nThe PDF says **binarize Age** without clarifying whether two categories or multi-band one-hot encoding is intended. The professor has not confirmed the interpretation. Our experiment informs a team decision; it does not make that decision.'),
        ('code',SETUP),
        ('md','## What the team implemented\n\nAt frozen source 57c0b28, Albar supplies Q1 classification/Q3 fairness and Jaycie supplies Q4 privacy; no Q5 implementation is visible. Q6/Q7 are implemented in this contribution. Confirmed team responsibilities are documented in docs/explainability/TEAM_HANDOVER.md. The official source files are preserved. The current private models below are the **actual final notebook fits**, not development scaffolding.'),
        ('code',"display(pd.read_csv(TEAM/'privacy_test_summary.csv',index_col=0))\ndisplay(pd.read_csv(TEAM/'baseline_fairness_test_summary.csv',index_col=0))"),
        ('md','The baseline matches its stored metrics. The reproduced fair classifier differs from its stored notebook values; see team_audit.txt. A Fairlearn randomized mixture is not explained by pretending its component tree is the final decision. The test set has already been inspected by the team; do not describe it as blind.'),
        ('md','## Jaycie’s actual privacy channel\n\nEight Age bands × two Sex categories =16 joint categories. The true pair is reported with p=exp(epsilon)/(exp(epsilon)+k−1); every particular alternative has q=1/(exp(epsilon)+k−1). The ratio p/q=exp(epsilon) provides the stated pair-level epsilon-LDP guarantee. Other columns, labels and auditor outputs are not covered by that claim.\n\nChanging to binary Age makes k=4. At the same epsilon the guarantee is still epsilon-LDP for that chosen domain, while retention probabilities and the count-inversion conditioning change.'),
        ('code',"prob = pd.read_csv(E/'age_57c0b28/privacy_domain_probabilities.csv')\ndisplay(prob.query('epsilon_pair == 3').drop(columns='formal_guarantee'))\ndisplay(pd.read_csv(TEAM/'privacy_count_results.csv',index_col=0))"),
        ('md','At epsilon 3, true-pair retention is about 57.25% for 16 categories versus 87.00% for 4. This is not a stronger formal privacy level at the same epsilon. Smaller-domain statistics also refer to different groups; count errors and model utility must not be conflated. Q4 uses one seeded RNG stream in order 3,1,2,5. Resetting it independently per budget changes the experiment.'),
        ('md','## Controlled Age representation comparison\n\nWe use only training/validation rows, no test evaluation. Freeze cleanup, split IDs, encoder procedure and tree hyperparameters (entropy, unlimited depth, leaf minimum20, seed42). A learns its seven inner cuts from training only; outer bounds become infinite. B is Jaycie’s fixed grid. C is an entropy depth-one split learned from training only. D is the predeclared round-number35 rule, not a universal or professor-approved threshold. There is no representation-specific tuning.'),
        ('code',"age = pd.read_csv(E/'age_57c0b28/validation_metrics.csv')\ndisplay(age[['configuration','age_categories','inner_boundaries','accuracy','positive_precision','positive_recall','positive_f1','roc_auc']])\ndisplay(Image(filename=str(E/'age_57c0b28/age_validation_comparison.png')))"),
        ('md','The binary options do not show severe degradation in this fixed setup. Similar observed scores do not prove equivalence. The next intervals quantify validation resampling uncertainty conditional on these trained models; they do not cover retraining variability or establish a universal winner.'),
        ('code',"ci = pd.read_csv(E/'age_57c0b28/paired_bootstrap_vs_A.csv')\ndisplay(ci[ci.configuration.str.startswith(('C','D'))][['configuration','metric','delta_ci_low','delta_ci_high']].assign(delta_ci_low=lambda x:100*x.delta_ci_low,delta_ci_high=lambda x:100*x.delta_ci_high))"),
        ('md','## Group support and fairness meaning\n\nAge as a feature is distinct from Age as an audit grouping. Native group definitions differ, so their demographic-parity ranges have different meanings. Compare models on the **same true audit groups**: Jaycie’s fixed eight bands × Sex on the identical validation individuals. Native scores are also shown, explicitly labeled non-comparable. Smaller groups make disparity estimates less stable.'),
        ('code',"support = pd.read_csv(E/'age_57c0b28/native_group_support.csv')\ndisplay(support.query(\"split=='validation'\").pivot(index=['configuration','age_group'],columns='sex',values='n'))\ndisplay(age[['configuration','min_native_age_validation_n','min_native_intersection_validation_n','common_audit_age_dpd','common_audit_intersection_dpd','native_intersection_dpd_NOT_CROSS_COMPARABLE']])"),
        ('md','If the professor requires two categories, C offers a saved adaptive split and D an easier fixed rule. If multiple one-hot bands are permitted, B is simpler to reproduce and already used in Q4, while A needs fold-local supervised fitting in any future CV. The team must choose one definition and coordinate Q1/Q3/Q4/Q5, repeat affected sustainability measurements, and rerun Q6/Q7. Read TEAM_AGE_SUMMARY.md for the validation results and methodological limitations. No official classifier changed.')]
    two = [
        ('md','# 2. Exercise 6: inspect the real scientific evidence\n\nRead notebook 01 first. This notebook consumes frozen results at source 57c0b28. It does not retrain models or retune against the already inspected test set. Detailed examples are **auditor only** and generated locally; do not commit executed copies.'),
        ('code',SETUP),
        ('md','## Performance and confusion matrices\n\nPositive class is >50K. Precision asks how many predicted positives are positive; recall asks how many true positives are recovered. F1 balances those two. ROC-AUC concerns ranking and does not guarantee calibration.'),
        ('code',"diagnostics=E/'walkthrough_57c0b28'\ndisplay(pd.read_csv(diagnostics/'private_diagnostics.csv'))\ncm=pd.read_csv(diagnostics/'confusion_counts.csv')\ndisplay(cm)\nimport matplotlib.pyplot as plt\nfig,axes=plt.subplots(2,2,figsize=(9,7))\nfor ax,(_,r) in zip(axes.ravel(),cm.iterrows()):\n    z=np.array([[r.TN,r.FP],[r.FN,r.TP]],dtype=int);ax.imshow(z,cmap='Blues')\n    for i in range(2):\n        for j in range(2):ax.text(j,i,str(z[i,j]),ha='center',va='center')\n    ax.set_xticks([0,1],['<=50K','>50K']);ax.set_yticks([0,1],['<=50K','>50K']);ax.set_xlabel('Predicted');ax.set_ylabel('True');ax.set_title(f'epsilon {int(r.epsilon)}')\nfig.tight_layout();plt.show()"),
        ('md','## Confidence is not guaranteed correctness\n\nConfidence is probability assigned to the predicted class, selected through classes_. A decision tree can output1.0 on a wrong leaf. Histograms condition separately on correct/incorrect groups. Brier scores and the reliability diagram are diagnostics only; no calibrator has been fitted and no new tuning is performed.'),
        ('code',"display(Image(filename=str(diagnostics/'confidence_distributions.png')))\ndisplay(Image(filename=str(diagnostics/'reliability_diagnostic.png')))"),
        ('md','## High-confidence errors and threshold sensitivity\n\nThe primary group contains wrong predictions with predicted-class confidence≥0.90. FP predicts >50K incorrectly; FN predicts <=50K incorrectly. fraction_test uses6513 as denominator; fraction_errors uses all errors of that private model. Restoration correction rates use the original high-confidence error cohort, not the complete test set.'),
        ('code',"summary=pd.read_csv(TEAM/'private_thresholds_and_restorations.csv')\ndisplay(summary.query(\"threshold==0.9 and condition=='noisy'\")[[\"epsilon_total\",\"n_test\",\"n_errors\",\"n_high_confidence_errors\",\"false_positives\",\"false_negatives\",\"fraction_test\",\"fraction_errors\"]])\ndisplay(summary.query(\"condition=='both'\")[[\"epsilon_total\",\"threshold\",\"n_high_confidence_errors\",\"corrected\",\"correction_rate\"]])"),
        ('md','## SHAP: reference, target and grouping\n\nThe target is P(>50K), even when the prediction is <=50K. Positive contributions raise that target; negative contributions lower it. Tree-path-dependent TreeSHAP uses fitted training leaf counts as reference. Encoded feature names are mapped through fitted transformer categories/output slices and summed by original input. This is grouped encoded-space attribution, not a newly computed raw-feature Shapley game. Additivity to P(>50K) is checked.\n\nThe high-confidence-error summary uses every selected error. The approximate global summary uses the same fixed random256 test IDs across epsilons, without selecting on outcomes; it is not whole-population importance.'),
        ('code',"global_shap=pd.read_csv(diagnostics/'sample_global_shap.csv')\nhc=[]\nfor eps in [1,2,3,5]:\n    z=pd.read_csv(TEAM/f'epsilon_{eps}_shap_importance.csv',index_col=0);z.columns=['hc_mean_absolute_shap'];z['epsilon']=eps;z['feature']=z.index;hc.append(z)\ncomparison=global_shap.merge(pd.concat(hc,ignore_index=True),on=['epsilon','feature'])\ndisplay(comparison.query(\"feature in ['age_band','sex']\"))\ndisplay(comparison.query('epsilon==3').sort_values('hc_mean_absolute_shap',ascending=False))\ndisplay(Image(filename=str(diagnostics/'sample_global_shap_epsilon3.png')))\ndisplay(Image(filename=str(TEAM/'epsilon_3_shap_importance.png')))"),
        ('md','Age and Sex are smaller than marital status/education among high-confidence errors, but smaller average attribution does not mean individual noise cannot matter. SHAP compares to a reference distribution; restoration compares to a particular paired input. Their values need not equal. Neither establishes real-world causality.'),
        ('md','## Four controlled input conditions\n\nNoisy input, restore Age only, restore Sex only, restore both. The fitted classifier and preprocessor stay fixed; no other feature changes. A perturbation flag tells whether an attribute actually changed. Predicted-class confidence can change its class when a label flips, so also inspect probability of the fixed wrong class, defined from ground truth.'),
        ('code',"display(summary.query(\"epsilon_total==3 and threshold==.9\")[[\"condition\",\"n_high_confidence_errors\",\"age_perturbed\",\"sex_perturbed\",\"flips\",\"corrected\",\"mean_delta_p_positive\",\"mean_delta_confidence\"]])\nbaseline=pd.read_csv(TEAM/'baseline_private_comparison.csv')\nr=baseline.query(\"epsilon_total==3 and condition=='both' and cohort=='private_error_confidence_ge_0.9'\").iloc[0]\na=baseline.query(\"epsilon_total==3 and condition=='both' and cohort=='all_test'\").iloc[0]\nassert r.n==119 and r.shared_baseline_private_errors==118 and r.shared_high_confidence_errors_at_0_9==59\nassert a.corrected_from_noisy==62 and a.new_errors_from_noisy==57\nassert np.isclose(r.mean_noise_delta_p_wrong_among_noisy_errors,.031312,atol=1e-6)\ndisplay(pd.DataFrame([r,a]))"),
        ('md','At epsilon 3, 118/119 high-confidence private errors already exist in Q1; only 59/119 are high-confidence in both models. Restoring both corrects 0/119 but reduces mean wrong-class probability by 3.13 percentage points. Across 934 private errors it corrects 62 and creates 57 errors among 5579 originally correct predictions: net reduction 5. Do not confuse these denominators or conclude that privacy has no effect. The between-model comparison also changes tuning, Age representation and training data. Only within-private restoration is a controlled input check; it does not isolate training-time effects.'),
        ('md','## Actual local cases and waterfall plots — auditor only\n\nThe primary FP/FN examples use highest confidence, then string-ID ties. Other examples are explicitly selected for largest restoration effects within each outcome type; they illustrate possibilities, not frequencies. Aggregate findings above use all eligible rows. True sensitive values below are auditor-only. Restoring true inputs can hurt because a tree learned splits from noisy inputs and because correlations/paths change; this is a model-level explanation, not a causal story about a person.'),
        ('code',"casefile=LOCAL/'walkthrough_57c0b28/restoration_casebook.json'\nif not casefile.exists():\n    display(Markdown('Run `python -m explainability.walkthrough_data` after extracting the real fitted objects.'))\nelse:\n    for c in json.loads(casefile.read_text()):\n        display(Markdown('### '+c['purpose']+'\\n\\n'+c['selection_rule']))\n        display(pd.DataFrame({'noisy':c['sensitive_noisy'],'original_auditor_only':c['sensitive_original']}))\n        z=pd.DataFrame(c['conditions']);z['p_wrong']=np.where(z.truth=='>50K',1-z.p_positive,z.p_positive)\n        display(z[['condition','truth','prediction','p_positive','confidence','p_wrong','age_perturbed','sex_perturbed','flip','corrected','error']])\n        display(Image(filename=str(LOCAL/'walkthrough_57c0b28'/(c['purpose']+'_waterfall.png'))))"),
        ('md','After the final Age decision: retrain upstream models/regenerate private data as agreed, preserve source IDs, extract fresh fitted objects into a new versioned folder, rerun analysis and language cases. Core SHAP/restoration logic does not depend on eight Age groups. Notebook extraction remains an explicit interface that must be re-audited if variable names/model families change.')]
    three = [
        ('md','# 3. Exercise 7: evidence, local language, and failure review\n\nRead notebooks1 and2 first. This notebook shows real local generations and their structured evidence. Detailed records are auditor-only, generated locally, and not committed. A local LLM is not a formal privacy guarantee. No remote LLM API is used.'),
        ('code',SETUP),
        ('md','## Three methods, and what the comparison means\n\nA is an explicit deterministic template. B is the original Gemma free-prose configuration from87dffe6 with unchanged conservative checks. C uses Gemma to select facts from an evidence catalog, then renders verified templates. C is **not unrestricted LLM-authored prose**. It trades freedom for bounded factual association; a higher acceptance rate does not prove a better free-form language model. All three use the same supplied model evidence.\n\nThe fixed12 are development cases. Six extension cases were used during schema debugging; the final four were reserved after the schema was frozen. The sample is small and deterministic, not an independent reader study.'),
        ('code',"lang=E/'language_refinement_57c0b28'\nif (lang/'method_comparison.csv').exists():display(pd.read_csv(lang/'method_comparison.csv'))\ndisplay(JSON(json.loads((TEAM/'language_evaluation_summary.json').read_text())))"),
        ('md','The historical12-case review delivered6 local outputs and6 fallbacks. Some failures concern target/direction/scope, not invented numbers. One rejected user paraphrase correctly converted a signed negative contribution to a positive decrease magnitude but violated the exact-token policy: a conservative false positive. Inspect accepted B texts too; passing a lexical checker is not a semantic guarantee.'),
        ('code',"old_file=LOCAL/'team_57c0b28/language_evaluation_reviewed.json'\nold=json.loads(old_file.read_text()) if old_file.exists() else []\nfor r in old:\n    display(Markdown(f\"**Historical case {r['case_index']}** — {'retained' if r['accepted'] else 'fallback'}: {r.get('manual_findings','review unavailable')}\"))"),
        ('md','## Every new evaluated case\n\nFor each case: inspect audience and selection policy; then the structured input, original saved/repeated B output, automatic issues, any historical manual decision, template, and actual C selection JSON plus deterministic rendering. A selected valid fact is still only as reliable as the upstream structured explanation. The canonical notebook stores no case-level outputs. Separate review editions publish only explicitly limited excerpts.'),
        ('code',"record_file=LOCAL/'language_refinement_57c0b28/comparison_records_reviewed.json'\nif not record_file.exists():record_file=record_file.with_name('comparison_records.json')\nrecords=json.loads(record_file.read_text()) if record_file.exists() else []\nfrom explainability.language import fallback\nfor r in records:\n    i=r['case_index'];display(Markdown(f\"### Case {i}: {r['evaluation_set']} / {r['payload']['audience']} / {r['payload']['model_role']}\"))\n    display(JSON(r['payload']))\n    if i<len(old):\n        display(Markdown('**Original saved Gemma output:** '+old[i]['raw_text']))\n        display(Markdown('**Original final review:** '+old[i].get('manual_findings','unavailable')))\n    display(Markdown('**A — deterministic template:** '+r['A_template']['text']))\n    b=r['B_original_prose'];display(Markdown('**B — actual repeated free prose:** '+b.get('raw_text','API failure')))\n    display(JSON({'automatic_issues':b['issues'],'automatic_delivery_source':b['source'],'final_manual_review':r.get('manual_review','pending')}))\n    c=r['C_bounded_selection'];display(Markdown('**C — actual local selection response:**'))\n    display(JSON({'raw_selection':c.get('raw_selection'),'issues':c['issues'],'source':c['source']}))\n    display(Markdown('**C — deterministic rendering of selected facts:** '+c['text']))\n    rejected=not r.get('manual_review',{}).get('B_policy_delivery_allowed',not bool(b['issues']))\n    if rejected:display(Markdown('**B final fallback:** '+fallback(r['payload'])))"),
        ('md','## Privacy boundary and scientific limits\n\nUser payloads omit IDs, ground truth, error flags, perturbation flags, restorations and direct Age/Sex attributions. Correlated features/predictions can still reveal information. The bounded client sends only audience and permitted fact sentences; the original client uses its already filtered structured payload. Neither approach supplies a formal privacy guarantee.\n\nThe interface is reusable for baseline/private classifiers and probability-scale explanations. Do not apply one tree’s SHAP values to a fairness-adjusted randomized final decision. The Q5 implementation can be integrated when available and scientifically compatible; it is outside this notebook’s scope.\n\nRead docs/explainability/language_quality_review.md for method comparisons, manual/automatic disagreements and required review before sharing explanations.')]
    # Optional auditor artifacts must never disappear silently in a fresh clone.
    # Keep generated sources and their executable definitions synchronized.
    for cell_index,(kind,text) in enumerate(two):
        if kind=='code' and text.startswith('casefile='):
            text=text.replace("    for c in json.loads(casefile.read_text()):",
                "    cases=json.loads(casefile.read_text())\n    if not cases:\n        display(Markdown('The local restoration casebook is empty. Run `python -m explainability.walkthrough_data`; no cases are being shown.'))\n    else:\n        display(Markdown(f'Loaded **{len(cases)} auditor cases** (expected 7 for source 57c0b28).'))\n    for c in cases:")
            text=text.replace("        display(Image(filename=str(LOCAL/'walkthrough_57c0b28'/(c['purpose']+'_waterfall.png'))))",
                "        plot=LOCAL/'walkthrough_57c0b28'/(c['purpose']+'_waterfall.png')\n        if plot.exists():display(Image(filename=str(plot)))\n        else:display(Markdown('Missing local waterfall: '+plot.name+'. Regenerate with `python -m explainability.walkthrough_data`.'))")
            two[cell_index]=(kind,text)
    for cell_index,(kind,text) in enumerate(three):
        if kind!='code':continue
        if text.startswith('lang='):
            text=text.replace("if (lang/'method_comparison.csv').exists():display(pd.read_csv(lang/'method_comparison.csv'))",
                "if (lang/'method_comparison.csv').exists():display(pd.read_csv(lang/'method_comparison.csv'))\nelse:display(Markdown('Optional aggregate language comparison is missing. See docs/explainability/language_quality_review.md for generation and review instructions.'))")
        if text.startswith('old_file='):
            text=text.replace('for r in old:',
                "if not old:display(Markdown('Historical individual language records are not included in Git. The aggregate historical review remains in docs/explainability/language_review.txt. No historical individual records are shown.'))\nelse:display(Markdown(f'Loaded **{len(old)} historical language records**.'))\nfor r in old:")
        if text.startswith('record_file='):
            text=text.replace("if not record_file.exists():record_file=record_file.with_name('comparison_records.json')",
                "if not record_file.exists():\n    record_file=record_file.with_name('comparison_records.json')\n    if record_file.exists():display(Markdown('Manual-review records are unavailable: displaying unreviewed generations. Automatic acceptance is not final approval.'))")
            text=text.replace('from explainability.language import fallback',
                "if not records:display(Markdown('No local language comparison records are available. Raw individual records stay out of Git. To generate them, follow docs/explainability/language_quality_review.md and run `python -m explainability.language_comparison` with the local model; manual review is then required. No cases are being shown.'))\nelse:display(Markdown(f'Loaded **{len(records)} language comparison records**, including reserved cases when available.'))\nfrom explainability.language import fallback")
        three[cell_index]=(kind,text)
    return {'01_Project_and_Age.ipynb':one,'02_Exercise6_Results.ipynb':two,'03_Exercise7_Language.ipynb':three}


def main():
    if '--historical' not in sys.argv:
        from .final_walkthroughs import main as final_main
        return final_main()
    sys.argv.remove('--historical')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    out=Path('notebooks/history/57c0b28');out.mkdir(exist_ok=True)
    for name,cells in definitions().items():
        source=notebook(cells);nbf.write(source,out/name)
        if args.execute:
            from nbclient import NotebookClient
            from jupyter_client import KernelManager
            manager=KernelManager(kernel_name='python3')
            manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
            client=NotebookClient(source,km=manager,timeout=180,resources={'metadata':{'path':str(Path.cwd())}})
            try:client.execute()
            finally:
                if manager.has_kernel:manager.shutdown_kernel(now=True)
            local=Path('results/walkthrough_notebooks');local.mkdir(parents=True,exist_ok=True)
            nbf.write(source,local/name)
            print('Executed local copy:',name,flush=True)


if __name__=='__main__':main()
