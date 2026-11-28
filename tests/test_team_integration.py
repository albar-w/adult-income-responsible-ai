from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from explainability.analysis import ModelView, interventions, compare_baseline, tree_shap
from explainability.language import payload_for, validate
from explainability.team_inputs import feature_mapping


def small_comparison():
    original = pd.DataFrame({"age": [0, 1, 0, 1], "sex": [0, 0, 1, 1], "other": [2]*4}, index=[7, 3, 19, 11])
    y = pd.Series(["negative", "positive", "negative", "positive"], index=original.index)
    model = DecisionTreeClassifier(random_state=42).fit(original, y)
    view = ModelView(model, positive_label="positive")
    noisy = original.assign(age=1-original.age)
    table = interventions(view, noisy, original, y)
    return view, original, y, table


def test_baseline_comparison_counts_and_true_class_probabilities():
    view, original, y, table = small_comparison()
    joined, summary, effects = compare_baseline(view, original, y, table, positive_label="positive")
    noisy = summary.query("cohort == 'all_test' and condition == 'noisy'").iloc[0]
    restored = summary.query("cohort == 'all_test' and condition == 'both'").iloc[0]
    assert noisy.shared_baseline_private_errors == 0
    assert noisy.introduced_private_pipeline_errors == 4
    assert restored.corrected_from_noisy == 4 and restored.persisting_noisy_errors == 0
    assert noisy.mean_p_true == 0 and restored.mean_p_true == 1
    assert noisy.noise_increases_wrong_probability == 4
    np.testing.assert_array_equal(effects.delta_p_wrong_noise_vs_restored, [1]*4)
    assert joined.baseline_error.sum() == 0


def test_baseline_shared_errors_and_order_validation():
    view, original, y, table = small_comparison()
    _, summary, _ = compare_baseline(view, original.assign(age=1-original.age), y, table, positive_label="positive")
    assert summary.iloc[0].shared_baseline_private_errors == 4
    for x, labels in [(original.iloc[::-1], y), (original, y.iloc[::-1]), (original, y.replace('positive', 'negative'))]:
        with pytest.raises(ValueError): compare_baseline(view, x, labels, table, positive_label="positive")


def test_sparse_fitted_feature_mapping_without_name_parsing():
    frame = pd.DataFrame({"a_b": ["c", "d", "c", "d"], "age_band": ["x_y", "z", "z", "x_y"], "number": [1, 2, 3, 4]})
    pre = ColumnTransformer([("categorical", OneHotEncoder(), ["a_b", "age_band"])], remainder="passthrough")
    z = pre.fit_transform(frame)
    mapping = feature_mapping(pre)
    assert mapping['categorical__a_b_c'] == 'a_b'
    assert mapping['categorical__age_band_x_y'] == 'age_band'
    assert mapping['remainder__number'] == 'number'
    model = DecisionTreeClassifier(random_state=42).fit(z, [0, 1, 0, 1])
    view = ModelView(model, pre, 1, mapping)
    reference, _, grouped = tree_shap(view, frame)
    np.testing.assert_allclose(reference+grouped.sum(axis=1), view.predict(frame).p_positive)


def test_general_payload_and_baseline_without_fictitious_restorations():
    view, original, y, table = small_comparison()
    reference, _, grouped = tree_shap(view, original)
    p = payload_for(7, table, grouped, reference, "synthetic baseline", positive_class="approved",
                    attribution_method="supplied feature attribution", model_role="baseline", include_restorations=False)
    assert p['positive_class'] == 'approved' and p['model_role'] == 'baseline'
    assert p['attribution_method'] == 'supplied feature attribution'
    assert 'restorations' not in p


def test_private_age_band_and_alias_redaction():
    view, original, y, table = small_comparison()
    reference, _, grouped = tree_shap(view, original)
    grouped = grouped.rename(columns={'age': 'age_band', 'other': 'custom_sensitive'})
    p = payload_for(7, table, grouped, reference, "synthetic", 'user', ['custom_sensitive', 'sex'])
    assert {f['feature'] for f in p['contributions']} == set()
    assert not {'truth', 'sample_id', 'restorations', 'error_type'} & set(p)


def test_provenance_numbers_do_not_authorize_fabricated_statistics():
    p = {'confidence':'0.900000','audience':'auditor','contributions':[], 'sample_id':'12345','provenance':'epsilon 3'}
    assert 'unsupported numerical token' in validate('Confidence 0.900000. The probability was 12345.',p)


@pytest.mark.parametrize('text', [
    'Confidence 0.900000. Negative contributions were found for education.',
    'Confidence 0.900000. No fixed-model restorations were applied.',
    'Confidence 0.900000. Restorations on prediction were performed.',
    'Confidence 0.900000. The model was tested with perturbations to sex.',
    'Confidence 0.900000. The model output was restored.',
    'Confidence 0.900000. Education lowered the probability by -0.100000.',
])
def test_real_generation_failure_regressions(text):
    payload = {'confidence':'0.900000','audience':'auditor','contributions':[
        {'feature':'education','contribution':'0.100000','direction':'raises'}],
        'restorations':{'age':{'p_positive':'0.900000'}}}
    assert validate(text,payload)


def test_attributions_target_positive_not_negative_predicted_class():
    p = {'prediction':'<=50K','positive_class':'>50K','confidence':'0.900000',
         'audience':'auditor','contributions':[]}
    assert validate('Confidence 0.900000. Contributions lowered the probability of the predicted class.',p)


def test_real_executed_team_alignment_and_prediction_interfaces():
    folder = Path('results/team_57c0b28/inputs')
    if not (folder/'baseline.joblib').exists():
        pytest.skip('Execute python -m explainability.team_inputs to enable the real-team replay test')
    baseline = joblib.load(folder/'baseline.joblib')
    assert len(baseline['labels']) == 6513
    for epsilon in [1, 2, 3, 5]:
        bundle = joblib.load(folder/f'private_epsilon_{epsilon}.joblib')
        pd.testing.assert_series_equal(bundle['labels'], baseline['labels'])
        assert bundle['noisy'].index.equals(baseline['original'].index)
        assert bundle['metadata']['epsilon_total'] == epsilon
        assert bundle['metadata']['rng_draw_order'] == [3, 1, 2, 5]
        fingerprints = joblib.hash((bundle['view'].model,bundle['view'].preprocess))
        table = interventions(bundle['view'],bundle['noisy'],bundle['original'],bundle['labels'],('age_band','sex'))
        assert fingerprints == joblib.hash((bundle['view'].model,bundle['view'].preprocess))
        assert len(table) == 6513*4
