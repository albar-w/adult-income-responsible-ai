"""Verify two fresh binary-age Q1/Q4 runs without historical dependencies."""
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
    a=joblib.load(ROOT/'inputs/baseline_runtime.joblib');b=joblib.load(repeat/'baseline_runtime.joblib')
    pd.testing.assert_frame_equal(a['fairness_results'],b['fairness_results'],check_exact=True)
    pd.testing.assert_frame_equal(a['test_summary'],b['test_summary'],check_exact=True)
    np.testing.assert_array_equal(a['fair_test_binary'],b['fair_test_binary'])
    np.testing.assert_array_equal(a['fair_model'].weights_,b['fair_model'].weights_)
    np.testing.assert_array_equal(a['fair_model']._pmf_predict(a['X_test']),b['fair_model']._pmf_predict(b['X_test']))
    fair_hashes=[tree_fingerprint(p) for p in a['fair_model'].predictors_]
    assert fair_hashes==[tree_fingerprint(p) for p in b['fair_model'].predictors_]
    source_commit=json.loads((ROOT/'inputs/alignment.json').read_text())['team_commit']
    alignment=json.loads((ROOT/'inputs/alignment.json').read_text())
    sources={'ProjectNotebook.ipynb':'baseline_notebook_sha256','Question04_Privacy.ipynb':'privacy_notebook_sha256'}
    git_available=subprocess.run(['git','rev-parse','--is-inside-work-tree'],capture_output=True).returncode==0
    unchanged=all(hashlib.sha256(Path(n).read_bytes()).hexdigest()==alignment[key] for n,key in sources.items())
    if git_available:
        unchanged=unchanged and all(Path(n).read_bytes()==subprocess.check_output(['git','show',f'{source_commit}:{n}']) for n in sources)
    manifest={'source_commit':source_commit,
        'python':sys.version,'platform':platform.platform(),
        'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        'two_fresh_training_runs':True,'models':checks,'Q3_repeat_validation_test_weights_oracles_and_mixture_probabilities_identical':True,
        'Q3_oracle_hashes':fair_hashes,'Q3_weights':a['fair_model'].weights_.tolist(),
        'selected_fairness_bound':a['best_bound'],'Q1_best_params':a['best_params'],
        'source_notebooks_unchanged':unchanged,
        'source_verification':'git blobs plus recorded hashes' if git_available else 'recorded source hashes; no git object verification',
        'execution_scope':'all Q4 cells; every Q1/Q3 code cell including EDA and exploratory 33 before final median; Q2 hardware sustainability not executed; only grid workers capped at two',
        'tree_hash_policy':'all named node fields and fitted attributes; excludes uninitialized structured dtype padding bytes',
        'limitations':'exact same-stack repeatability; no claim of cross-platform or LLM bitwise reproducibility'}
    assert manifest['source_notebooks_unchanged']
    write_json(EVIDENCE/'final_reproduction.json',manifest)
    print('Two fresh fits, five tree pipelines, Q3 mixture and SHAP repeats verified')


if __name__=='__main__':main()
