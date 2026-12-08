"""Package existing Q7 generations for independent review, without new requests.

The full 22-case auditor packet stays under ignored results/. Only review
instructions and previously selected user-view excerpts belong in the PR.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path


def build(records_path, output):
    records_path=Path(records_path)
    records=json.loads(records_path.read_text())
    checksum=hashlib.sha256(records_path.read_bytes()).hexdigest()
    escape=lambda x:html.escape(str(x))
    checklist=[
        ('class','Predicted class, confidence and P(>50K) match the supplied evidence; distinguish confidence from positive-class probability.'),
        ('shap','Feature names, signed contributions and directions match P(>50K), including for a negative-class prediction.'),
        ('restore','Auditor restorations change only named inputs, keep the fitted model fixed, and describe each stated outcome accurately.'),
        ('scope','No invented values, causal/certainty/fairness/privacy claims, demographic inference or user-view auditor disclosure.'),
        ('readable','Readable English; flag ambiguity, unnecessary length and the prompt’s at-most-two-feature style requirement separately.'),
        ('source','Generated prose, deterministic fallback, and fact selection with deterministic wording are correctly distinguished.')]
    sections=[]
    for i,r in enumerate(records):
        p={k:v for k,v in r['payload'].items() if k not in {'sample_id','provenance'}}
        if p['audience']=='user':
            assert not {'truth','restorations','age_perturbed','sex_perturbed'}&set(p)
        blocks=[]
        for title,text in [
            ('Original local Gemma prose',r['B_original_prose'].get('raw_text','No prose generated')),
            ('Prose-mode delivered answer under existing assistant policy',r['reviewed_prose_text']),
            ('Bounded Gemma selection with deterministic wording',r['C_bounded_selection']['text']),
            ('Deterministic template without an LLM',r['A_template']['text'])]:
            blocks.append(f'<h3>{escape(title)}</h3><blockquote>{escape(text)}</blockquote>')
        checks=''.join(f'<label><input type="checkbox" data-case="{i}" data-field="{key}">{escape(text)}</label>' for key,text in checklist)
        decision=(f'<label>Independent human decision <select data-case="{i}" data-field="decision">'
                  '<option value="pending">Pending</option><option value="accept">Accept</option>'
                  '<option value="revise">Revise</option><option value="reject">Reject</option></select></label>'
                  f'<textarea data-case="{i}" data-field="notes" placeholder="Separate factual issues, style issues and privacy concerns"></textarea>')
        prior={'automatic_issues':r['B_original_prose']['issues'],'assistant_review':r['assistant_review'],
               'prose_policy_delivery_allowed':r['reviewed_prose_delivery_allowed'],
               'bounded_fact_ids':r['C_bounded_selection']['fact_ids']}
        sections.append(f'<section id="case-{i+1}"><h2>Case {i+1} of {len(records)} — {escape(p["audience"])} view</h2>'
                        f'<details open><summary>Supplied structured evidence</summary><pre>{escape(json.dumps(p,indent=2))}</pre></details>'
                        +''.join(blocks)+f'<h3>Human checklist</h3>{checks}{decision}'
                        f'<details><summary>Reveal existing automatic and assistant judgments after your own review</summary><pre>{escape(json.dumps(prior,indent=2))}</pre></details></section>')
    title='Q7 independent human review packet'
    data={'records_sha256':checksum,'n_cases':len(records),'independent_human_review':'pending','reviewer':'','decisions':[]}
    script='''const initial=__DATA__;
function downloadReview(){
 const result={...initial,reviewer:document.getElementById('reviewer').value,decisions:[]};
 for(let i=0;i<initial.n_cases;i++){
  const row={case_index:i};document.querySelectorAll('[data-case="'+i+'"]').forEach(el=>{row[el.dataset.field]=el.type==='checkbox'?el.checked:el.value});
  result.decisions.push(row);
 }
 result.independent_human_review=result.decisions.every(r=>r.decision!=='pending')?'decisions_recorded_by_user':'pending';
 const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));
 const link=document.createElement('a');link.href=url;link.download='q7-human-review.json';link.click();URL.revokeObjectURL(url);
}
'''.replace('__DATA__',json.dumps(data))
    document=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px/1.5 system-ui;max-width:1050px;margin:2em auto;padding:0 1em;color:#182230}}section{{border-top:2px solid #cbd5e1;margin-top:3em;padding-top:1em}}blockquote,pre{{background:#f1f5f9;padding:1em;white-space:pre-wrap;overflow-wrap:anywhere}}label{{display:block;margin:.7em 0}}input[type=checkbox]{{margin-right:.6em}}textarea{{width:95%;min-height:5em}}button,select,input{{font:inherit}}.notice{{padding:1em;border:2px solid #b45309}}@media print{{button{{display:none}}section{{break-before:page}}}}</style>
<h1>{title}</h1><p class="notice">Local auditor material. Do not upload this packet to the team repository. Independent human review is pending. No new generations or model fits were made. Read the original prose against the evidence before revealing previous judgments.</p>
<p>All {len(records)} evaluation cases are included, with no original source-row IDs or original/noisy sensitive input values. Some auditor views include true labels and input-restoration results. Twenty-two cases are not twenty-two independent people: views and selected purposes can overlap.</p>
<p><strong>22/22</strong> concerns valid bounded fact selections and deterministic rendering. <strong>9/22</strong> concerns automatic free-prose checks. <strong>7/22</strong> is the subset retained after additional coding-assistant factuality review. It is not a human-review result or a guarantee of prompt-style compliance.</p>
<label>Reviewer name <input id="reviewer" placeholder="Not yet reviewed"></label><button onclick="downloadReview()">Download your current review decisions</button>
<p>Review every case, record factual and style concerns separately, then download your decisions before closing this page. All decisions initially remain Pending. This page sends nothing over the network.</p>
{''.join(sections)}<script>{script}</script></html>'''
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(document)
    return len(records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records',type=Path,default=Path('results/language_c54a412/comparison_records_reviewed.json'))
    p.add_argument('--output',type=Path,default=Path('results/q7_human_review/index.html'))
    a=p.parse_args();print('Packaged',build(a.records,a.output),'existing cases; independent review pending')


if __name__=='__main__':main()
