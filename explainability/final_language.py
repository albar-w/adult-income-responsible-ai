"""Reapply existing Q7 methods/case policies to the final Q4 edition.

Fresh stochastic generations require a new output directory. Review decisions
are local records tied to the exact generated-file checksum, never inferred
from automatic acceptance or reused for new generations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import pandas as pd
from .language_comparison import prepare_cases, reserved_cases, compare_case, summarize
from .language import LocalClient, SYSTEM, fallback
from .grounded_language import FACT_SYSTEM, fact_catalog, render
from .cli import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generate',action='store_true')
    p.add_argument('--team-root',type=Path,default=Path('results/team_c54a412'))
    p.add_argument('--output',type=Path,default=Path('results/language_c54a412'))
    p.add_argument('--evidence',type=Path,default=Path('docs/explainability/evidence/language_c54a412'))
    p.add_argument('--model',default='gemma-4-e2b-it')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);a.evidence.mkdir(parents=True,exist_ok=True)
    target=a.output/'comparison_records.json'
    if a.generate:
        if target.exists():raise FileExistsError('Preserve existing generations: select a new --output directory')
        if a.model not in LocalClient(model=a.model).models():raise ValueError('Requested local model is not served')
        cases=prepare_cases(a.team_root)+reserved_cases(a.team_root,[])
        for i,c in enumerate(cases):c['evaluation_set']='updated_primary12' if i<12 else 'updated_extension6' if i<18 else 'updated_reserved4'
        write_json(a.output/'cases.json',cases)
        records=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            fs=[pool.submit(compare_case,i,c,'http://127.0.0.1:1234/v1',a.model) for i,c in enumerate(cases)]
            for f in fs:
                records.append(f.result());write_json(target,records)
                print('Generated case',records[-1]['case_index'],flush=True)
    records=json.loads(target.read_text())
    pd.DataFrame(summarize(records)).to_csv(a.evidence/'method_comparison.csv',index=False)
    checksum=hashlib.sha256(target.read_bytes()).hexdigest()
    provenance={'source_commit':json.loads((a.team_root/'inputs/alignment.json').read_text())['team_commit'],
        'n_cases':len(records),'model':a.model,'temperature':0,'max_tokens':1800,'context_length':4096,
        'original_prompt_sha256':hashlib.sha256(SYSTEM.encode()).hexdigest(),
        'bounded_prompt_sha256':hashlib.sha256(FACT_SYSTEM.encode()).hexdigest(),
        'local_records_sha256':checksum,'selection':'unchanged policies reapplied to new models; no new tuning; inspected test data, not independent evaluation',
        'independent_human_review':'pending'}
    reviewfile=a.output/'assistant_review.json'
    if not reviewfile.exists():
        write_json(a.evidence/'provenance.json',dict(provenance,assistant_review='pending'))
        print('Generation summary ready; assistant semantic review required before excerpts');return
    review=json.loads(reviewfile.read_text())
    assert review['records_sha256']==checksum,'Review cannot be reused for changed generations'
    assert len(review['judgments'])==len(records)
    rows=[]
    for r,j in zip(records,review['judgments']):
        assert r['case_index']==j['case_index']
        facts=fact_catalog(r['payload'])
        for method in ['A_template','C_bounded_selection']:
            assert r[method]['text']==render(r[method]['fact_ids'],facts)
        r['assistant_review']=j
        allowed=not r['B_original_prose']['issues'] and j['semantically_faithful']
        r['reviewed_prose_delivery_allowed']=allowed
        r['reviewed_prose_text']=r['B_original_prose']['raw_text'] if allowed else fallback(r['payload'])
    write_json(a.output/'comparison_records_reviewed.json',records)
    for group in dict.fromkeys(r['evaluation_set'] for r in records):
        part=[r for r in records if r['evaluation_set']==group]
        rows.append({'evaluation_set':group,'n':len(part),
            'prose_automatic_accept':sum(not r['B_original_prose']['issues'] for r in part),
            'prose_assistant_delivery_allowed':sum(r['reviewed_prose_delivery_allowed'] for r in part),
            'prose_final_fallback':sum(not r['reviewed_prose_delivery_allowed'] for r in part),
            'bounded_valid_selection':sum(not r['C_bounded_selection']['issues'] for r in part),
            'valid_templates':len(part)})
    pd.DataFrame(rows).to_csv(a.evidence/'review_summary.csv',index=False)
    excerpts=[]
    for index in [8,9,12,19]:
        r=records[index];assert r['payload']['audience']=='user'
        assert not {'sample_id','truth','restorations','age_perturbed','sex_perturbed'}&set(r['payload'])
        excerpts.append({'title':f'User example {len(excerpts)+1}',
            'note':'Automatic issues: '+(', '.join(r['B_original_prose']['issues']) or 'none')+'. Assistant delivery: '+('allowed' if r['reviewed_prose_delivery_allowed'] else 'fallback required')+'. Independent human review pending. User-view excerpt; no input profile or auditor context.',
            'prose':r['B_original_prose']['raw_text'],'delivered':r['reviewed_prose_text'],
            'bounded':r['C_bounded_selection']['text']})
    write_json(a.evidence/'user_excerpts.json',excerpts)
    write_json(a.evidence/'provenance.json',dict(provenance,assistant_review='completed; separate from independent human review',
        local_review_sha256=hashlib.sha256(reviewfile.read_bytes()).hexdigest()))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
