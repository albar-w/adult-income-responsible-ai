"""Adapter contracts and no-LLM evidence preparation, independent of private caches."""
import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from explainability.analysis import ModelView, interventions, tree_shap
from explainability.team_inputs import feature_mapping, require_runtime
from explainability import language_comparison


@pytest.mark.parametrize('categories',[2,8])
def test_age_width_and_transformer_names_are_fitted_not_assumed(categories):
    frame=pd.DataFrame({'shared_age':[f'g{i}' for i in range(categories)]*4,
        'sex':['Female','Male']*(categories*2),'other':np.arange(categories*4)})
    pre=ColumnTransformer([('renamed_categories',OneHotEncoder(sparse_output=False),['shared_age','sex'])],remainder='passthrough',verbose_feature_names_out=False)
    z=pre.fit_transform(frame)
    model=DecisionTreeClassifier(random_state=42).fit(z,['low','high']*(categories*2))
    view=ModelView(model,pre,'high',feature_mapping(pre))
    reference,encoded,grouped=tree_shap(view,frame)
    assert encoded.shape[1]==categories+3
    assert set(grouped)==set(frame)
    np.testing.assert_allclose(reference+grouped.sum(axis=1),view.predict(frame).p_positive,atol=1e-6)
    noisy=frame.copy();noisy['shared_age']=noisy.shared_age.shift(1,fill_value='g0')
    table=interventions(view,noisy,frame,pd.Series(['low','high']*(categories*2)),('shared_age','sex'))
    assert len(table)==4*len(frame)


def test_renamed_runtime_objects_need_explicit_adapter():
    with pytest.raises(ValueError,match='Update team_inputs.py'):
        require_runtime({'new_model':object()},['final_model','encoder'],'Baseline')


def test_unsupported_model_family_fails_before_shap():
    with pytest.raises(TypeError,match='supports sklearn probability trees only'):
        tree_shap(ModelView(object()),pd.DataFrame({'x':[1]}))


def test_prepare_all_cases_never_contacts_an_llm(tmp_path,monkeypatch):
    payload={'audience':'user','positive_class':'>50K','prediction':'>50K','confidence':'0.600000',
        'p_positive':'0.600000','reference_probability':'0.240000','contributions':[]}
    case={'payload':payload,'evaluation_set':'fixed12_development'}
    monkeypatch.setattr(language_comparison,'prepare_cases',lambda root:[case]*18)
    monkeypatch.setattr(language_comparison,'reserved_cases',lambda root,cases:[dict(case,evaluation_set='reserved4_after_schema_freeze')]*4)
    monkeypatch.setattr(language_comparison.LocalClient,'models',lambda self:pytest.fail('prepare-only contacted LM Studio'))
    monkeypatch.setattr(sys,'argv',['language_comparison','--prepare-only','--add-reserved-four','--output',str(tmp_path/'local'),'--evidence',str(tmp_path/'aggregate')])
    language_comparison.main()
    cases=json.loads((tmp_path/'local/cases.json').read_text())
    assert len(cases)==22 and not any('B_original_prose' in c for c in cases)


def test_live_generation_rejects_missing_model_before_payload_requests(tmp_path,monkeypatch):
    monkeypatch.setattr(language_comparison.LocalClient,'models',lambda self:['different-model'])
    monkeypatch.setattr(sys,'argv',['language_comparison','--output',str(tmp_path/'local'),'--evidence',str(tmp_path/'aggregate')])
    with pytest.raises(ValueError,match='No generations were requested'):
        language_comparison.main()
