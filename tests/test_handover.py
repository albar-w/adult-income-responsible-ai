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
