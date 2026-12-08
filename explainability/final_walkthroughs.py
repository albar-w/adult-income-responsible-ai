"""Build the three final binary-age walkthroughs and clean-kernel review copies.

Reads reviewed aggregate evidence. No fitting or LLM generation. Historical notebooks/evidence remain local and in Git history; the PR contains
only the current reader edition and required aggregates.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import nbformat
from .build_walkthroughs import notebook
from .review_notebooks import redact_execution_diagnostics

NAMES=['01_Project_and_Age','02_Exercise6_Results','03_Exercise7_Language']
SETUP='''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown, Image, HTML
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'explainability').is_dir() and (p/'ProjectNotebook.ipynb').exists())
E = ROOT/'docs/explainability/evidence'
TEAM = E/'team_c54a412'
WALK = E/'walkthrough_c54a412'
LANG = E/'language_c54a412'
pd.set_option('display.max_columns', 16)
'''


def definitions():
    one=[('md', '# 1. Final project dependencies and binary Age\n\nFinal team source: `c54a412`. Age is one binary variable: **≤37 / >37**. The threshold is the Q1 training median; 33 was an exploratory supervised threshold, overwritten before final fitting. Two one-hot columns encode these two categories. The earlier eight-band experiments remain historical.\n\nQ1 and Q4 supply the fitted trees used in Q6/Q7. Q3 supplies fairness context; its randomized mixture is not explained by a component tree. Q5 and Q8 still require their owners to adopt the final age contract. They are not inputs to these three notebooks.'),('code',SETUP),
    ('md','## Verified preprocessing and splits\n\nThe full upstream notebooks remain unchanged. Two new runs execute every Q4 cell and every Q1/Q3 code cell in fresh kernels. Q2 power measurements require the owner’s hardware and are outside this reproduction. Train, validation and test have 20,838 / 5,210 / 6,513 records, with identical ordered IDs and labels across Q1/Q3/Q4. Grid workers are capped at two; search spaces, seeds, RNG order and final fits are unchanged.'),
    ('code',"alignment=json.loads((TEAM/'alignment.json').read_text())\ndisplay(pd.DataFrame({'check':list(alignment['verified']), 'passed':list(alignment['verified'].values())}))\ndisplay(pd.Series(alignment['split_sizes'],index=['train','validation','test'],name='records').to_frame())"),
    ('md','## Model results\n\nThe Q4 saved Q1 row is rounded and manually entered upstream. Use the separately reproduced Q1 table below for exact baseline comparisons. The Q4 clean control uses a smaller grid and a different feature order; it is a separate model. ε is the total budget for the joint Age/Sex pair. With two age groups and two sexes the randomized-response domain has four categories. At ε=3, the true-pair probability is about 0.870; the old 16-category mechanism gave about 0.572. Both the domain and retrained models changed, so differences are not a controlled causal estimate of binarization.'),
    ('code',"display(pd.read_csv(TEAM/'privacy_test_summary.csv',index_col=0))\ndisplay(pd.read_csv(TEAM/'baseline_fairness_test_summary.csv',index_col=0))\ndisplay(pd.read_csv(TEAM/'privacy_count_results.csv',index_col=0))"),
    ('md','## What changed\n\nThe same test rows allow paired prediction comparisons, but different Age representations, random responses and refitted trees explain expected differences. The median uses training ages only. No test labels select models or the Age threshold. Test labels are used for retrospective error identification and illustrative example selection. Q1 fits its unsupervised encoder before inner CV; vocabulary is therefore visible across its training folds, a limitation retained from upstream. The former supervised multiband binning is absent from the final fit.'),
    ('code',"oldnew=pd.read_csv(TEAM/'old_new_metrics.csv')\ndisplay(oldnew.query(\"condition in ['A_baseline_original','B_private_noisy']\")[[ 'epsilon_total','condition','accuracy_old','accuracy_new','positive_f1_old','positive_f1_new','high_confidence_errors_ge_0_9_old','high_confidence_errors_ge_0_9_new']])\ndisplay(pd.read_csv(TEAM/'old_new_prediction_changes.csv'))"),
    ('code',"display(Image(filename=str(TEAM/'epsilon_baseline_comparison.png')))"),
    ('md','## Reproducibility and remaining team work\n\nTwo fresh fits agree in all named tree node fields, preprocessing, predictions, probabilities, Q3 mixture weights/oracles and selected bound. Q1 and Q4 match their saved rounded results. Q3 does not: fresh runs select bound 0.025 (accuracy 0.829879, F1 0.583145, intersection DPD 0.054764), whereas the saved notebook selects 0.05 (accuracy 0.8399, F1 0.6121, intersection DPD 0.0953). The 0.05 candidate crosses the validation cutoff in the fresh run (DPD 0.100591 versus stored 0.099911). Its cause remains unresolved; these are reproduced context values, not confirmation of the stored Q3 results. SHAP was repeated on 32 records per tree and checked for additivity. Raw tree serialization may differ only in unused dtype padding bytes. See final_reproduction.json and FINAL_INTEGRATION_AUDIT.md. This establishes same-stack reproducibility, not cross-platform bitwise equality. Q5 mitigation correctly uses private groups and final auditing uses real groups, but its age bands, bound selection and literal epsilon table still need owner updates. Q8 reproduces old models with old bands; its numerical claims are historical.')]
    two=[('md','# 2. Exercise 6 explainability of the updated private classifier\n\nAll results use Jaycie’s merged Q4 models at ε=1,2,3,5. We retain the original method: confidence thresholds 0.80/0.90/0.95/0.99; deterministic FP/FN selection; TreeSHAP in probability space; and fixed-model restoration of Age, Sex or both. Confidence is the probability of the predicted class, not calibrated correctness.'),('code',SETUP),
    ('md','## Frozen model sensitivity\n\nA is Q1 on original inputs. B is Q4 on noisy inputs. C/D/E reuse exactly the same Q4 tree and fitted encoder while restoring Age/Sex/both at inference. The B–E difference isolates input sensitivity for that fitted tree. Comparing A and B also changes training and model selection. A correction does not prove that noise was the real-world cause of an error.'),
    ('code',"summary=pd.read_csv(TEAM/'private_thresholds_and_restorations.csv')\ndisplay(summary.query('threshold == 0.9')[['epsilon_total','condition','n_high_confidence_errors','false_positives','false_negatives','age_perturbed','sex_perturbed','corrected','correction_rate','mean_absolute_delta_p_positive']])\ndisplay(pd.read_csv(TEAM/'five_condition_metrics.csv'))"),
    ('md','## Interpretation at epsilon 3\n\nThere are 909 test errors, including 115 with confidence ≥0.90: 12 FP and 103 FN. Restoring both sensitive inputs corrects 0/115. Of those errors, inference noise raises wrong-class probability in 10, lowers it in 2 and leaves it unchanged in 103. All 115 are also Q1 errors. This supports a limited role for inference noise in these high-confidence errors; it does not exclude effects of private training. Across all test rows, restorations can both fix and introduce errors.'),
    ('code',"comparison=pd.read_csv(TEAM/'baseline_private_comparison.csv')\ndisplay(comparison.query(\"cohort == 'private_error_confidence_ge_0.9' and condition == 'both'\")[[ 'epsilon_total','n','shared_baseline_private_errors','introduced_private_pipeline_errors','corrected_from_noisy','noise_increases_wrong_probability','noise_decreases_wrong_probability','noise_unchanged_wrong_probability']])\ndisplay(pd.read_csv(WALK/'private_diagnostics.csv'))\ndisplay(pd.read_csv(WALK/'confusion_counts.csv'))"),
    ('md','## TreeSHAP and diagnostic plots\n\nTreeSHAP uses a tree-path-dependent reference. Grouped contributions sum encoded columns back to original input features. The reference plus all contributions reconstructs P(>50K). Positive contributions raise that probability even when the predicted class is ≤50K. Correlated features can share attribution; this is not a causal explanation. Global importance uses the retained random sample of 256 test rows, separate from error-selected local explanations.'),
    ('code',"display(pd.read_csv(TEAM/'epsilon_3_shap_importance.csv'))\nfor filename in ['confidence_distributions.png','reliability_diagnostic.png','sample_global_shap_epsilon3.png']:\n    display(Image(filename=str(WALK/filename)))\ndisplay(Image(filename=str(TEAM/'epsilon_3_sensitivity.png')))"),
    ('md','## Updated selected examples\n\nEach illustration is selected again from the new outputs using the existing outcome-based policy. The examples demonstrate possible behaviors and do not estimate their frequency. Original IDs, ground-truth labels, input values and direct sensitive-feature details are withheld. Four allowed feature contributions are unchanged; all others are summed into the remainder. These excerpts are not anonymization or a formal DP release.'),
    ('code',"cases=json.loads((WALK/'public_illustrations.json').read_text())\nfor case in cases:\n    display(Markdown('### Illustration '+case['title']))\n    display(Image(filename=str(WALK/case['figure'])))\ndisplay(pd.read_csv(TEAM/'old_new_case_selection.csv'))"),
    ('md','## Limits\n\nOriginal sensitive values are available only in the auditor scenario. Restorations do not retrain the model or undo private training. Higher confidence is not necessarily better evidence for the true class. Counts depend on the chosen confidence threshold. Test-based illustrations are retrospective diagnostics, not generalization evidence for a new selection rule.')]
    three=[('md','# 3. Exercise 7 natural language from updated explanations\n\nThe language interface consumes the new Q6 evidence, not the old saved predictions. It formats model class, confidence, positive-class probability, selected SHAP contributions and auditor-only restorations. It supports a deterministic template, original local Gemma prose, and bounded local Gemma fact selection with deterministic wording. The methods are retained without prompt or algorithm changes.'),('code',SETUP),
    ('md','## Generation and validation\n\nFresh generations use local `gemma-4-e2b-it`, temperature 0, context 4096 and output budget 1800. The existing deterministic case policies are reapplied to the new fitted models: primary errors, largest restoration effects, baseline examples, confidence-stratified extensions and four reserved language cases. The underlying test data was already inspected, so these are not an independent population evaluation. Numeric, direction, audience and restoration checks can reject outputs; automatic acceptance is not semantic correctness.'),
    ('code',"display(pd.read_csv(LANG/'method_comparison.csv'))\ndisplay(pd.read_csv(LANG/'review_summary.csv'))"),
    ('md','## Actual new user view excerpts\n\nOnly selected user-view excerpts are included here. Raw payloads, IDs, ground truth, real/noisy sensitive values and auditor records remain local. Prose is explicitly labeled generated; bounded wording is explicitly labeled deterministic. Rejected text is shown for diagnosis and is replaced by a labeled fallback for delivery. Removing fields limits disclosure but does not prevent proxy inference or provide differential privacy.'),
    ('code',"excerpts=json.loads((LANG/'user_excerpts.json').read_text())\nimport html\nfor e in excerpts:\n    display(Markdown('### '+e['title']+'\\n\\n'+e['note']))\n    for key,label in [('prose','Actual local Gemma prose'),('delivered','Delivered prose mode answer'),('bounded','Gemma fact selection with deterministic wording')]:\n        display(Markdown('**'+label+'**'))\n        display(HTML('<blockquote>'+html.escape(e[key])+'</blockquote>'))"),
    ('md','## Conclusions and limitations\n\nSeparate language quality from the classifier’s correctness. Faithful wording can describe a wrong model prediction. Free prose can alter numbers or restoration meanings; exact-token validators can also reject faithful paraphrases. Bounded selection constrains facts and wording, and therefore tests a narrower task than prose generation. Local serving is not a formal privacy guarantee. Assistant review is recorded separately from automatic checks; independent human review remains pending. Earlier rates and examples remain in local historical archives and Git history and must not be presented as this edition’s results.')]
    three.insert(5,('md','## Meaning of the Q7 evaluation counts\n\nThe two methods use the same 22 selected cases, including overlapping purposes and audience views. Bounded mode has **22/22 valid fact-ID selections**, each rendered deterministically; this is not a prose or human-review score. Separately, free prose has **22 attempts → 9 automatic passes → 7 retained after coding-assistant factuality review**. Thirteen automatic rejections plus two additional semantic rejections yield 15 labeled fallbacks. Main flags include unsigned numerical tokens rejected by exact matching, ambiguous negative decreases, direction errors and confusion between restoring inputs and outputs. The two extra assistant rejections concern an ambiguous attribution target and output-score wording. Some retained answers exceed the two-feature style instruction, so seven is not a full prompt-compliance score. **Independent human review remains pending.**'))
    three.insert(6,('md','## Human review checklist\n\nCheck class/confidence/P(>50K); feature signs and directions; input-restoration scope and outcomes; unsupported claims and audience disclosure; readable wording and prompt style; and correct labeling of prose/fallback/bounded wording. Record factual issues separately from style and accept/revise/reject/pending for each case. The four excerpts below are selected examples. The complete local 22-case packet is generated with `python -m explainability.human_review`; it contains auditor evidence and stays outside Git. See `docs/explainability/Q7_REVIEW_GUIDE.md` for exact definitions and instructions.'))
    for cells in [one,two,three]:
        if 'c54a412' not in cells[0][1]:
            cells[0]=('md',cells[0][1]+'\n\n**Source:** `c54a412`, final binary Age ≤37/>37.')
    return dict(zip(NAMES,[one,two,three]))


def project_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import shap
    from .review_notebooks import public_waterfall, CASE_LABELS
    from .cli import write_json
    out=Path('docs/explainability/evidence/walkthrough_c54a412')
    cases=json.loads(Path('results/walkthrough_c54a412/restoration_casebook.json').read_text())
    manifest=[]
    for i,c in enumerate(cases):
        ref,values=public_waterfall(c)
        shap.plots.waterfall(shap.Explanation(values=values.to_numpy(),base_values=ref,feature_names=list(values.index)),max_display=5,show=False)
        fig=plt.gcf();fig.set_size_inches(10,5);plt.title(CASE_LABELS[c['purpose']]+'; P(>50K)',fontsize=11)
        fig.tight_layout();name='public_'+c['purpose']+'.png';fig.savefig(out/name,dpi=140);plt.close(fig)
        manifest.append({'title':chr(65+i)+' — '+CASE_LABELS[c['purpose']],'figure':name})
    write_json(out/'public_illustrations.json',manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true');p.add_argument('--project-figures',action='store_true')
    a=p.parse_args()
    if a.project_figures:project_figures()
    for name,cells in definitions().items():
        canonical=Path('notebooks')/(name+'.ipynb');nbformat.write(notebook(cells),canonical)
        if not a.execute:continue
        from nbclient import NotebookClient
        from jupyter_client import KernelManager
        book=copy.deepcopy(nbformat.read(canonical,as_version=4))
        manager=KernelManager(kernel_name='python3');manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        try:NotebookClient(book,km=manager,timeout=180,resources={'metadata':{'path':str(Path.cwd())}}).execute()
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
        redact_execution_diagnostics(book,Path('results/team_c54a412')/(name+'_diagnostics.txt'))
        for c in book.cells:
            c.metadata={}
            for o in c.get('outputs',[]):
                o.pop('transient',None)
                if 'metadata' in o:o['metadata']={}
        book.metadata['review_publication']={'source_commit':'c54a412','canonical_source_sha256':hashlib.sha256(canonical.read_bytes()).hexdigest(),'disclosure':'aggregates and limited reviewed explanation excerpts; no IDs or sensitive input values'}
        nbformat.validate(book)
        nbformat.write(book,Path('notebooks/review')/(name+'_executed.ipynb'))
        print('Executed final walkthrough',name,flush=True)


if __name__=='__main__':main()
