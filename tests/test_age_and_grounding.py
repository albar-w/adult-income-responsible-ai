import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from explainability.age_experiment import age_boundaries, encode_age, paired_bootstrap, privacy_probabilities
from explainability.grounded_language import fact_catalog, validate_selection, template_explanation, select_and_render


def payload(audience='auditor'):
    return {'audience':audience,'positive_class':'>50K','prediction':'<=50K','confidence':'0.880000',
        'p_positive':'0.120000','reference_probability':'0.240000',
        'contributions':[{'feature':'marital-status','contribution':'0.150000','direction':'raises'},
                         {'feature':'occupation','contribution':'-0.070000','direction':'lowers'}],
        'restorations':{'both':{'prediction':'>50K','p_positive':'0.650000','confidence':'0.650000'}}}


def test_binary_age_cut_uses_training_labels_and_boundary_policy():
    ages = pd.Series([20,21,22,23,40,41,42,43])
    labels = pd.Series(['low']*4+['high']*4)
    edges,right = age_boundaries(ages,labels,'C_tree_binary')
    assert edges == [-np.inf,31.5,np.inf] and right
    f = pd.DataFrame({'age':[31,32]})
    assert encode_age(f,edges,right).age.tolist() == ['g0','g1']
    fixed,right = age_boundaries(ages,labels,'D_fixed_binary35')
    assert encode_age(pd.DataFrame({'age':[34,35]}),fixed,right).age.tolist() == ['g0','g1']


def test_fixed_age_boundaries_do_not_depend_on_labels():
    a = age_boundaries([1,2],['a','b'],'B_fixed_multiband')
    b = age_boundaries([80,90],['b','a'],'B_fixed_multiband')
    assert a == b and a[0][1:-1] == [25,30,35,40,50,60,70]


def test_paired_bootstrap_respects_identical_predictions():
    y = np.array(['>50K','<=50K']*10)
    result = paired_bootstrap(y,{'A_tree_multiband':y,'C_tree_binary':y},repeats=20)
    assert (result.delta_ci_low == 0).all() and (result.delta_ci_high == 0).all()


def test_response_domain_probability_not_privacy_level():
    table = privacy_probabilities()
    k4 = table[(table.joint_categories==4)&(table.epsilon_pair==3)].iloc[0]
    k16 = table[(table.joint_categories==16)&(table.epsilon_pair==3)].iloc[0]
    assert k4.true_pair_probability > k16.true_pair_probability
    for row in [k4,k16]:
        assert np.isclose(row.true_pair_probability/row.each_alternative_probability,np.exp(3))
        assert np.isclose(row.true_pair_probability+(row.joint_categories-1)*row.each_alternative_probability,1)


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
    path=Path('results/walkthrough_57c0b28/restoration_casebook.json')
    if not path.exists():pytest.skip('Generate local walkthrough diagnostics to replay real examples')
    cases=json.loads(path.read_text())
    for c in cases:
        rows={r['condition']:r for r in c['conditions']};a,b=rows['noisy'],rows['both']
        if c['purpose']=='corrected_error':assert a['error'] and b['corrected']
        if c['purpose']=='introduced_error':assert not a['error'] and b['error']
        if c['purpose']=='no_effect_on_error':assert b['delta_p_positive']==0
        if c['purpose']=='reduced_wrong_confidence_same_prediction':assert b['error'] and a['prediction']==b['prediction'] and b['confidence']<a['confidence']
        if c['purpose']=='increased_wrong_confidence':assert b['error'] and b['confidence']>a['confidence']
