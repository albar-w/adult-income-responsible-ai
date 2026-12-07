"""Execute publication projections of existing walkthroughs and frozen evidence.

No model fitting, new SHAP computation, LLM request or experimental re-analysis.
Canonical notebooks remain output-free. Review copies intentionally retain only
aggregate outputs and explicitly limited explanation excerpts, never full records.
"""
import argparse
import copy
import hashlib
import html
import json
from pathlib import Path
import sys

import nbformat
import numpy as np
import pandas as pd

SOURCE = '57c0b28'
HIDDEN_FEATURES = {'age','age_band','age_bin','sex','race','native-country','relationship'}
CASE_LABELS = {
    'corrected_error':'Error corrected after restoration',
    'introduced_error':'New error after restoration',
    'reduced_wrong_confidence_same_prediction':'Lower confidence, same wrong prediction',
    'increased_wrong_confidence':'Higher confidence in a wrong prediction',
    'no_effect_on_error':'No change for this error',
    'high_confidence_FP':'High-confidence false positive',
    'high_confidence_FN':'High-confidence false negative',
}


def load_json(path):
    return json.loads(Path(path).read_text())


def public_waterfall(case, top=4):
    """Retain top nonrestricted contributions; combine EVERY other contribution.

    Withholding values/IDs does not imply anonymity. The combined bar is a sum,
    not a newly estimated attribution, and the sum still explains the same P(>50K).
    """
    values=pd.Series(case['grouped_shap'],dtype=float)
    allowed=[c for c in values.index if c.lower() not in HIDDEN_FEATURES
             and not c.lower().startswith(('age','sex'))]
    selected=values[allowed].sort_values(key=abs,ascending=False).head(top)
    hidden=[c for c in values.index if c not in selected.index]
    projected=selected.copy()
    projected.loc['Other contributions (detail withheld)']=float(values[hidden].sum())
    reference=float(case['reference_probability'])
    assert np.isclose(projected.sum(),values.sum(),rtol=0,atol=1e-12)
    assert np.isfinite(projected).all() and np.isfinite(reference)
    return reference,projected


def display_public_cases(root):
    import matplotlib.pyplot as plt
    import shap
    from IPython.display import display,Markdown
    path=Path(root)/'results/walkthrough_57c0b28/restoration_casebook.json'
    if not path.exists():
        raise FileNotFoundError('Publication illustrations require the verified local casebook; run walkthrough_data first. No empty review copy will be published.')
    cases=load_json(path)
    if len(cases)!=7 or {c['purpose'] for c in cases}!=set(CASE_LABELS):
        raise ValueError('Expected the seven reviewed source57c0b28 illustrations; review any changed case selection before publication')
    for i,case in enumerate(cases):
        reference,values=public_waterfall(case)
        display(Markdown(f"### Illustration {chr(65+i)} — {CASE_LABELS[case['purpose']]}\n\n"
            'Auditor-derived explanatory excerpt. Original row identifier, ground-truth label, '
            'all feature values, sensitive-input pairs and complete intervention record are withheld. '
            'Four permitted feature contributions are shown unchanged; every other contribution, '
            'including restricted-feature details, is summed into the labeled remainder. '
            'The reference and final model probability are unchanged.'))
        exp=shap.Explanation(values=values.to_numpy(),base_values=reference,feature_names=list(values.index))
        shap.plots.waterfall(exp,max_display=5,show=False)
        fig=plt.gcf();fig.set_size_inches(10,5)
        plt.title('Illustration '+chr(65+i)+' — P(>50K); restricted detail combined',fontsize=11)
        fig.tight_layout();plt.show();plt.close(fig)
    display(Markdown('**Omitted intentionally:** the seven full source-row records, real/noisy Age and Sex, '
        'per-condition labels and the original detailed waterfalls stay local. These partial illustrations '
        'may still support inference or linkage; removing IDs is not anonymization and this is not a formal DP release.'))


def answer_quote(text):
    """HTML escaping preserves the answer's words while preventing active markup."""
    from IPython.display import display,HTML
    display(HTML('<blockquote><p>'+html.escape(text).replace('\n','<br>')+'</p></blockquote>'))


def language_examples(root):
    path=Path(root)/'results/language_refinement_57c0b28/comparison_records_reviewed.json'
    if not path.exists():
        raise FileNotFoundError('Historical reviewed language records are intentionally absent from Git. Read the committed review notebook for saved excerpts. For a new edition, generate/review new records and explicitly update the example selection and source paths; see docs/explainability/TEAM_HANDOVER.md. Structured evidence or deterministic fallback cannot recreate historical Gemma prose.')
    records=load_json(path)
    # Selected excerpts, not raw request/response logs or complete case payloads.
    # User-view examples never contain truth, source IDs or sensitive restorations.
    specs=[(9,'Readable actual Gemma prose','Retained user-view answer; fixed development set.'),
           (8,'Conservative validator rejection','User-view answer; fixed development set. Signed-magnitude paraphrase was semantically faithful but rejected by the exact-token policy.'),
           (12,'Ambiguous negative decrease','User-view answer; schema-development extension set. Rejected wording is retained verbatim.'),
           (19,'Reserved user-view answer','User-view answer from the four reserved language cases; not used to tune the final schema.')]
    examples=[]
    forbidden={'sample_id','truth','error_type','age_perturbed','sex_perturbed','restorations'}
    for index,title,note in specs:
        record=records[index];payload=record['payload']
        if payload['audience']!='user' or forbidden&set(payload):
            raise ValueError('An expected user-view example contains auditor fields')
        if any(f['feature'].lower() in HIDDEN_FEATURES and f['feature'].lower().startswith(('age','sex')) for f in payload['contributions']):
            raise ValueError('Direct sensitive attribution is not permitted in this user-view excerpt')
        examples.append({'title':title,'note':note,'answer':record['B_original_prose']['raw_text'],
            'automatic_issues':record['B_original_prose']['issues'],
            'assistant_delivery_allowed':record['manual_review']['B_policy_delivery_allowed'],
            'fallback':record['B_original_prose']['text'] if record['B_original_prose']['issues'] else None,
            'bounded_text':record['C_bounded_selection']['text'] if index in [9,19] else None,
            'evaluation_set':record['evaluation_set']})
    return examples,records[13]['B_original_prose']['raw_text']


def display_language_examples(root):
    from IPython.display import display,Markdown
    examples,audit_answer=language_examples(root)
    for i,e in enumerate(examples):
        display(Markdown(f"### Language excerpt {chr(65+i)} — {e['title']}\n\n{e['note']}\n\n"
            '**Actual saved Gemma-generated prose — unchanged text.** Inputs, payload, row ID and raw API log are not published.'))
        answer_quote(e['answer'])
        decision='Retained after coding-assistant review' if e['assistant_delivery_allowed'] else 'Fallback required under the recorded delivery policy'
        display(Markdown('**Automatic issues:** '+(', '.join(e['automatic_issues']) or 'none')+'. '
            '**Recorded review:** '+decision+'. **Independent human review:** pending.'))
        if e['fallback']:
            display(Markdown('**Actual deterministic fallback text — not LLM-generated prose:**'))
            answer_quote(e['fallback'])
        if e['bounded_text']:
            display(Markdown('**Bounded mode:** local Gemma selected permitted evidence facts. '
                'The following wording was rendered deterministically; it is not free-form LLM prose. '
                'The selected ID response and input catalog remain local.'))
            answer_quote(e['bounded_text'])
    sentence='Restorations for prediction, probability, and confidence were evaluated.'
    if sentence not in audit_answer:
        raise ValueError('Frozen semantic-failure excerpt changed; inspect before publishing')
    display(Markdown('### Language excerpt E — a missed semantic error\n\n'
        'Auditor-derived **single-sentence excerpt** from the schema-development extension set. '
        '**Redaction:** all surrounding context, true label, numerical feature contributions and inputs are withheld. '
        'The sentence below is copied exactly, not rewritten.'))
    answer_quote(sentence)
    display(Markdown('The original automatic check accepted this response; coding-assistant review rejected it. '
        'Inputs were restored, not predictions/probabilities/confidence. The complete audit answer and fallback '
        'are omitted because they contain restricted audit context. The original prose implementation and '
        'all full records remain local and reproducible; this excerpt is not a complete case record.'))


def review_copy(canonical,number):
    book=copy.deepcopy(nbformat.read(canonical,as_version=4))
    for cell in book.cells:
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
    banner=nbformat.v4.new_markdown_cell(
        '# Executed review edition — read online\n\n'
        '**Frozen source:** team `57c0b28`, experiments/accepted pre-push review through `ce3c4e8`. '
        'Existing results only: no retraining, new SHAP estimates or LLM generation. '
        'The canonical notebook one directory above is output-free and intended for reproduction.\n\n'
        '**Disclosure scope:** aggregate results and explicitly limited model-explanation excerpts. '
        'No original row IDs, input profiles, real/noisy sensitive values, full private payloads, raw LLM logs '
        'or fitted models are included. Excerpts are not anonymization, a formal privacy guarantee or '
        'independent human approval. Scientific limitations and team finalization blockers remain open.')
    banner.id='review-disclosure';book.cells.insert(0,banner)
    if number==2:
        for cell in book.cells:
            if cell.cell_type=='markdown' and cell.source.startswith('# 2.'):
                cell.source=cell.source.replace('Detailed examples are **auditor only** and generated locally; do not commit executed copies.',
                    'This review edition contains limited disclosure-reviewed illustrations. Complete auditor records remain local; use the output-free canonical notebook for reproduction.')
            if cell.cell_type=='markdown' and cell.source.startswith('## Actual local cases'):
                cell.source=('## Seven limited SHAP illustrations\n\n'
                    'These are publication projections of the verified seven local cases, not new cases. '
                    'They include error correction, a new error, confidence decreases/increases, no effect and '
                    'high-confidence FP/FN. The source-row profiles and sensitive-input attribution details are withheld. '
                    'Outcome-selected illustrations are not estimates of how frequently each outcome occurs. '
                    'SHAP explains P(>50K), not real-world causality. See the displayed redaction policy below.')
            if cell.cell_type=='code' and cell.source.startswith('casefile='):
                cell.source='from explainability.review_notebooks import display_public_cases\ndisplay_public_cases(ROOT)'
    if number==3:
        for cell in book.cells:
            if cell.cell_type=='code' and cell.source.startswith('lang='):
                cell.source=("lang=E/'language_refinement_57c0b28'\n"
                    "with pd.option_context('display.max_colwidth',None):\n"
                    "    display(pd.read_csv(lang/'method_comparison.csv').rename(columns={'accepted_without_fallback':'automatic_accept_without_fallback','fallbacks':'automatic_fallbacks'}))\n"
                    "review=json.loads((lang/'manual_review_summary.json').read_text())\n"
                    "rates=pd.DataFrame(review['groups'])\n"
                    "rates['B_reviewed_fallbacks']=rates['n']-rates['B_manual_delivery_allowed']\n"
                    "display(rates[['evaluation_set','n','B_automatic_accept','B_manual_delivery_allowed','B_reviewed_fallbacks','C_valid_selections','A_valid_templates']].rename(columns={"
                    "'evaluation_set':'Evaluation set','n':'Cases','B_automatic_accept':'Prose: auto accept',"
                    "'B_manual_delivery_allowed':'Prose: assistant review','B_reviewed_fallbacks':'Prose: final fallback',"
                    "'C_valid_selections':'Bounded: valid selections','A_valid_templates':'Valid templates'}))")
            if cell.cell_type=='code' and cell.source.startswith('old_file='):
                cell.source="display(Markdown('Full historical records are intentionally not embedded. Aggregate historical results and the representative excerpts below preserve the scientific review without disclosing full audit inputs.'))"
            if cell.cell_type=='markdown' and cell.source.startswith('## Every new evaluated case'):
                cell.source=('## Selected actual language examples\n\n'
                    'Four user-view excerpts and one redacted auditor-derived failure sentence are shown. '
                    'They are selected for presentation, not a new evaluation sample. Full 22-case rates above '
                    'include both retained and rejected outputs. User-view answer words are unchanged; every '
                    'omission and rendering mode is labeled. No full structured input or raw API response is embedded. '
                    'The first table reports automatic checks; the second separates recorded assistant review and final fallback policy. Independent human review is pending.')
            if cell.cell_type=='code' and cell.source.startswith('record_file='):
                cell.source='from explainability.review_notebooks import display_language_examples\ndisplay_language_examples(ROOT)'
    book.metadata={'kernelspec':{'display_name':'Python 3 (project environment)','language':'python','name':'python3'},
        'language_info':{'name':'python'},'review_publication':{'source_commit':SOURCE,'canonical_source_sha256':hashlib.sha256(Path(canonical).read_bytes()).hexdigest(),
        'disclosure':'aggregate outputs and explicitly limited excerpts; not anonymity or a formal DP release'}}
    for i,cell in enumerate(book.cells):cell.id='review-'+hashlib.sha256(f'{i}|{cell.source}'.encode()).hexdigest()[:12]
    return book


def redact_execution_diagnostics(book,local_log):
    """Only the known optional UI warning is replaceable, with an explicit note.

    Unknown streams fail closed: a new warning/stdout could be scientific output
    or contain a private path. Never silently erase it to pass publication checks.
    """
    diagnostics=[]
    for cell in book.cells:
        cleaned=[]
        for output in cell.get('outputs',[]):
            if output.output_type=='stream':
                if (output.get('name')!='stderr' or 'TqdmWarning: IProgress not found' not in output.text):
                    raise ValueError('Unexpected execution stream: inspect locally before publication')
                diagnostics.append(output.text)
                cleaned.append(nbformat.v4.new_output('display_data',data={'text/markdown':
                    '**Runtime presentation note — diagnostic redacted:** an optional progress-widget '
                    'warning included a local environment path. Its full text is retained only in the '
                    'ignored local build log. This affects progress display, not the scientific results.'}))
            else:cleaned.append(output)
        if cell.cell_type=='code':cell.outputs=cleaned
    if diagnostics:
        local_log=Path(local_log);local_log.parent.mkdir(parents=True,exist_ok=True)
        local_log.write_text('\n'.join(diagnostics))
    return len(diagnostics)


def main():
    if '--historical' not in sys.argv:
        from .final_walkthroughs import main as final_main
        if '--execute' not in sys.argv: sys.argv.append('--execute')
        return final_main()
    sys.argv.remove('--historical')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('notebooks/history/57c0b28'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    for i,name in enumerate(['01_Project_and_Age','02_Exercise6_Results','03_Exercise7_Language'],1):
        canonical=Path('notebooks/history/57c0b28')/(name+'.ipynb');original=canonical.read_bytes()
        book=review_copy(canonical,i)
        manager=KernelManager(kernel_name='python3')
        manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        client=NotebookClient(book,km=manager,timeout=180,resources={'metadata':{'path':str(Path.cwd())}})
        try:client.execute()
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
        redact_execution_diagnostics(book,Path('results/review_publication')/(name+'_diagnostics.txt'))
        # NotebookClient may add execution timing metadata. It is unnecessary for
        # online review; keep only portable cells, counts and reviewed outputs.
        for cell in book.cells:
            cell.metadata={}
            for output in cell.get('outputs',[]):
                output.pop('transient',None)
                if 'metadata' in output:output['metadata']={}
        nbformat.validate(book)
        target=args.output/(name+'_executed.ipynb');nbformat.write(book,target)
        assert canonical.read_bytes()==original,'Canonical source unexpectedly changed'
        print('Executed publication projection:',target,flush=True)


if __name__=='__main__':main()
