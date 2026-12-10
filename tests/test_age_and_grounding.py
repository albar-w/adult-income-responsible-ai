import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from explainability.grounded_language import fact_catalog, validate_selection, template_explanation, select_and_render


def payload(audience='auditor'):
    return {'audience':audience,'positive_class':'>50K','prediction':'<=50K','confidence':'0.880000',
        'p_positive':'0.120000','reference_probability':'0.240000',
        'contributions':[{'feature':'marital-status','contribution':'0.150000','direction':'raises'},
                         {'feature':'occupation','contribution':'-0.070000','direction':'lowers'}],
        'restorations':{'both':{'prediction':'>50K','p_positive':'0.650000','confidence':'0.650000'}}}










def test_catalog_binds_feature_sign_target_and_restoration():
    facts = fact_catalog(payload())
    assert '-0.070000 toward P(>50K)' in facts['feature_1']
    assert 'lowers that model probability' in facts['feature_1']
    assert 'P(>50K)=0.650000' in facts['restore_both']
    assert 'prediction >50K with confidence 0.650000' in facts['restore_both']
    assert not validate_selection(['prediction','positive_probability','feature_1'],facts)
    assert validate_selection(['prediction','feature_1','restore_both'],facts)
    assert validate_selection(['prediction','positive_probability','invented'],facts)


def test_invalid_contribution_or_probability_is_not_verbalized():
    p = payload();p['contributions'][0]['direction']='lowers'
    with pytest.raises(ValueError):fact_catalog(p)
    p = payload();p['restorations']['both']['confidence']='1.2'
    with pytest.raises(ValueError):fact_catalog(p)


def test_user_catalog_excludes_auditor_restorations_and_sensitive_features():
    p = payload('user')
    assert not any(k.startswith('restore_') for k in fact_catalog(p))
    p['contributions'][0]['feature']='age_band'
    with pytest.raises(ValueError):fact_catalog(p)
    p['contributions']=[]
    assert 'No feature attributions' in template_explanation(p)['text']


def test_local_selection_is_labeled_as_selection_and_rejects_invalid_ids():
    class Client:
        model='fixture';max_tokens=1800
        def request(self,*args):
            return {'choices':[{'message':{'content':json.dumps({'prediction_fact':'prediction',
                'probability_fact':'positive_probability','feature_facts':['feature_1'],'restoration_fact':'both_fake'})}}]}
    bad = select_and_render(payload(),Client())
    assert bad['source']=='deterministic_fallback' and bad['issues']
    assert 'both_fake' in bad['raw_selection']
    class Valid(Client):
        def request(self,*args):
            return {'choices':[{'message':{'content':json.dumps({'prediction_fact':'prediction',
                'probability_fact':'positive_probability','feature_facts':['feature_1'],'restoration_fact':'restore_both'})}}]}
    good = select_and_render(payload(),Valid())
    assert good['source']=='local_llm_fact_selection' and good['rendering']=='deterministic_verified_facts'
    assert '0.650000' in good['text']


def test_real_illustration_outcomes_match_their_labels():
    path=Path('results/walkthrough_c54a412/restoration_casebook.json')
    if not path.exists():pytest.skip('Generate local walkthrough diagnostics to replay real examples')
    cases=json.loads(path.read_text())
    for c in cases:
        rows={r['condition']:r for r in c['conditions']};a,b=rows['noisy'],rows['both']
        if c['purpose']=='corrected_error':assert a['error'] and b['corrected']
        if c['purpose']=='introduced_error':assert not a['error'] and b['error']
        if c['purpose']=='no_effect_on_error':assert b['delta_p_positive']==0
        if c['purpose']=='reduced_wrong_confidence_same_prediction':assert b['error'] and a['prediction']==b['prediction'] and b['confidence']<a['confidence']
        if c['purpose']=='increased_wrong_confidence':assert b['error'] and b['confidence']>a['confidence']
