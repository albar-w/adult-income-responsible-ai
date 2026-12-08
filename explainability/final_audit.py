"""Verify two fresh binary-age runs and compare against frozen historical evidence."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from .analysis import tree_shap
from .cli import write_json

ROOT = Path('results/team_c54a412')
EVIDENCE = Path('docs/explainability/evidence/team_c54a412')


def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def tree_fingerprint(model):
    # sklearn's structured node dtype includes padding bytes. Hash named fields,
    # not uninitialized padding, while retaining every fitted semantic value.
    state=model.tree_.__getstate__()
    nodes=state['nodes']
    semantic=dict(state,nodes={n:np.ascontiguousarray(nodes[n]) for n in nodes.dtype.names})
    attrs={k:v for k,v in model.__dict__.items() if k != 'tree_'}
    return joblib.hash((attrs,semantic))


def main():
    repeat = Path('results/team_c54a412_repeat/inputs')
    checks = []
    old_new = []
    for name in ['baseline', *[f'private_epsilon_{e}' for e in [1,2,3,5]]]:
        a = joblib.load(ROOT/'inputs'/f'{name}.joblib')
        b = joblib.load(repeat/f'{name}.joblib')
        x = a.get('noisy', a['original'])
        xb = b.get('noisy', b['original'])
        pd.testing.assert_frame_equal(x,xb)
        pd.testing.assert_series_equal(a['labels'],b['labels'])
        pa,pb = a['view'].predict(x),b['view'].predict(xb)
        pd.testing.assert_frame_equal(pa,pb,check_exact=True)
        fingerprint=tree_fingerprint(a['view'].model)
        assert fingerprint == tree_fingerprint(b['view'].model)
        assert joblib.hash(a['view'].preprocess) == joblib.hash(b['view'].preprocess)
        ids=x.index[:32]
        ref,_,group=tree_shap(a['view'],x.loc[ids])
        refb,_,groupb=tree_shap(b['view'],xb.loc[ids])
        assert ref == refb
        pd.testing.assert_frame_equal(group,groupb,check_exact=True)
        np.testing.assert_allclose(ref+group.sum(axis=1),pa.loc[ids,'p_positive'],atol=1e-6)
        checks.append({'model':name,'fitted_fingerprint':fingerprint,'preprocessor_fingerprint':joblib.hash(a['view'].preprocess),'repeat_fit_identical':True,'raw_serialization_hash_identical':joblib.hash(a['view'].model)==joblib.hash(b['view'].model),
            'prediction_sha256':digest(pa.prediction.eq('>50K').to_numpy()),
            'p_positive_sha256':digest(pa.p_positive),'repeat_SHAP_32_rows_identical':True,
            'SHAP_additivity_max_abs_error':float(np.max(np.abs(ref+group.sum(axis=1)-pa.loc[ids,'p_positive'])))})
        historical=Path('results/team_57c0b28/inputs')/f'{name}.joblib'
        if historical.exists():
            old=joblib.load(historical)
            po=old['view'].predict(old.get('noisy',old['original']))
            assert po.index.equals(pa.index)
            old_new.append({'model':name,'n_test':len(x),'changed_labels':int(pa.prediction.ne(po.prediction).sum()),
                            'changed_positive_probabilities':int((abs(pa.p_positive-po.p_positive)>1e-12).sum())})
    a=joblib.load(ROOT/'inputs/baseline_runtime.joblib');b=joblib.load(repeat/'baseline_runtime.joblib')
    pd.testing.assert_frame_equal(a['fairness_results'],b['fairness_results'],check_exact=True)
    pd.testing.assert_frame_equal(a['test_summary'],b['test_summary'],check_exact=True)
    np.testing.assert_array_equal(a['fair_test_binary'],b['fair_test_binary'])
    np.testing.assert_array_equal(a['fair_model'].weights_,b['fair_model'].weights_)
    np.testing.assert_array_equal(a['fair_model']._pmf_predict(a['X_test']),b['fair_model']._pmf_predict(b['X_test']))
    fair_hashes=[tree_fingerprint(p) for p in a['fair_model'].predictors_]
    assert fair_hashes==[tree_fingerprint(p) for p in b['fair_model'].predictors_]
    historical_table=Path('docs/explainability/evidence/team_57c0b28/five_condition_metrics.csv')
    if historical_table.exists():
        old=pd.read_csv(historical_table)
        new=pd.read_csv(EVIDENCE/'five_condition_metrics.csv')
        old.merge(new,on=['epsilon_total','condition'],suffixes=('_old','_new')).to_csv(EVIDENCE/'old_new_metrics.csv',index=False)
    if len(old_new)==5:
        pd.DataFrame(old_new).to_csv(EVIDENCE/'old_new_prediction_changes.csv',index=False)
    old_casefile=Path('results/walkthrough_57c0b28/restoration_casebook.json')
    new_casefile=Path('results/walkthrough_c54a412/restoration_casebook.json')
    if old_casefile.exists() and new_casefile.exists():
        old_cases=json.loads(old_casefile.read_text());new_cases=json.loads(new_casefile.read_text())
        rows=[]
        for c in new_cases:
            o=next((x for x in old_cases if x['purpose']==c['purpose']),None)
            rows.append({'purpose':c['purpose'],'same_selected_source_row':o is not None and o['sample_id']==c['sample_id'],
                         'new_positive_probability':next(x['p_positive'] for x in c['conditions'] if x['condition']=='noisy'),
                         'old_positive_probability':next(x['p_positive'] for x in o['conditions'] if x['condition']=='noisy') if o else None})
        pd.DataFrame(rows).to_csv(EVIDENCE/'old_new_case_selection.csv',index=False)
    source_commit=json.loads((ROOT/'inputs/alignment.json').read_text())['team_commit']
    manifest={'source_commit':source_commit,
        'python':sys.version,'platform':platform.platform(),
        'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        'two_fresh_training_runs':True,'models':checks,'Q3_repeat_validation_test_weights_oracles_and_mixture_probabilities_identical':True,
        'Q3_oracle_hashes':fair_hashes,'Q3_weights':a['fair_model'].weights_.tolist(),
        'selected_fairness_bound':a['best_bound'],'Q1_best_params':a['best_params'],
        'source_notebooks_unchanged':all(Path(n).read_bytes()==subprocess.check_output(['git','show',f'{source_commit}:{n}']) for n in ['ProjectNotebook.ipynb','Question04_Privacy.ipynb','Question05_PrivacyFairness.ipynb','Question08_Free_Exploration.ipynb']),
        'execution_scope':'all Q4 cells; every Q1/Q3 code cell including EDA and exploratory 33 before final median; Q2 hardware sustainability not executed; only grid workers capped at two',
        'tree_hash_policy':'all named node fields and fitted attributes; excludes uninitialized structured dtype padding bytes',
        'limitations':'exact same-stack repeatability; no claim of cross-platform or LLM bitwise reproducibility'}
    assert manifest['source_notebooks_unchanged']
    write_json(EVIDENCE/'final_reproduction.json',manifest)
    print('Two fresh fits, five tree pipelines, Q3 mixture and SHAP repeats verified')


if __name__=='__main__':main()
