import json
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from explainability.analysis import (ModelView, check_alignment, interventions,
                                     select_errors, aggregate, case_ids, tree_shap)
from explainability.development import randomized_response
from explainability.language import LocalClient, explain, payload_for, validate


@pytest.fixture
def fixture():
    original = pd.DataFrame({"age": [0, 1, 0, 1], "sex": [0, 0, 1, 1],
                             "other": [2, 2, 2, 2]}, index=[11, 22, 33, 44])
    labels = pd.Series(["low", "high", "low", "high"], index=original.index)
    tree = DecisionTreeClassifier(random_state=42).fit(original, labels)
    noisy = original.copy()
    noisy["age"] = 1 - noisy.age
    return ModelView(tree, positive_label="high"), noisy, original, labels


@pytest.mark.parametrize("kind", ["reorder", "duplicate", "label_reorder", "non_sensitive", "missing_id", "missing_label"])
def test_alignment_rejects(fixture, kind):
    _, noisy, original, labels = fixture
    if kind == "reorder": original = original.iloc[::-1]
    if kind == "duplicate": noisy.index = [11, 11, 33, 44]
    if kind == "label_reorder": labels = labels.iloc[::-1]
    if kind == "non_sensitive": original.loc[11, "other"] = 99
    if kind == "missing_id": noisy.index = [11, 22, None, 44]
    if kind == "missing_label": labels.loc[11] = None
    with pytest.raises(ValueError): check_alignment(noisy, original, labels)


def test_restoration_fixed_model_and_inputs(fixture):
    view, noisy, original, labels = fixture
    before = noisy.copy(deep=True)
    tree_before = view.model.tree_.threshold.copy()
    # Fail if any intervention attempts training.
    view.model.fit = lambda *a, **k: pytest.fail("interventions must not fit")
    table = interventions(view, noisy, original, labels)
    assert table[table.condition == "noisy"].error.all()
    assert table[table.condition == "age"].corrected.all()
    assert table[table.condition == "both"].corrected.all()
    assert not table[table.condition == "sex"].corrected.any()
    pd.testing.assert_frame_equal(noisy, before)
    np.testing.assert_array_equal(view.model.tree_.threshold, tree_before)


def test_class_order_and_filter(fixture):
    view, noisy, original, labels = fixture
    # Alphabetical classes are ['high','low']; positive column is ZERO.
    assert list(view.model.classes_) == ["high", "low"]
    pred = view.predict(noisy)
    np.testing.assert_array_equal(pred.p_positive, [1, 0, 1, 0])
    table = interventions(view, noisy, original, labels)
    assert len(select_errors(table, 1)) == 4
    assert sorted(select_errors(table).error_type.unique()) == ["FN", "FP"]
    assert case_ids(table, per_type=1) == [11, 22]
    with pytest.raises(ValueError): select_errors(table, .4)


def test_probability_rejects_bad_output(fixture):
    view, noisy, _, _ = fixture
    view.model.predict_proba = lambda x: np.full((len(x), 2), np.nan)
    with pytest.raises(ValueError): view.predict(noisy)


def test_unknown_positive_and_truth(fixture):
    view, noisy, original, labels = fixture
    view.positive_label = "absent"
    with pytest.raises(ValueError): view.predict(noisy)
    view.positive_label = "high"
    with pytest.raises(ValueError): interventions(view, noisy, original, labels.replace("high", "invalid"))


def test_threshold_boundary_and_correct_exclusion(fixture):
    view, noisy, original, labels = fixture
    table = interventions(view, noisy, original, labels)
    base = table.condition == "noisy"
    table.loc[base, "confidence"] = [.90, .8999, .95, 1]
    table.loc[base & (table.sample_id == 44), "error"] = False
    assert select_errors(table, .9).sample_id.tolist() == [11, 33]


def test_no_errors_and_empty_case_policy(fixture):
    view, _, original, labels = fixture
    table = interventions(view, original, original, labels)
    summary = aggregate(table)
    assert (summary.n_high_confidence_errors == 0).all()
    assert summary.correction_rate.isna().all()
    assert case_ids(table) == []


def test_shap_additivity_and_class_order(fixture):
    view, noisy, _, _ = fixture
    expected, encoded, grouped = tree_shap(view, noisy)
    np.testing.assert_allclose(expected + grouped.sum(axis=1), view.predict(noisy).p_positive)
    np.testing.assert_allclose(encoded.sum(axis=1), grouped.sum(axis=1))


def test_encoded_categories_group_back_to_inputs():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    frame = pd.DataFrame({"sex": ["Female", "Male", "Female", "Male"], "age": [0, 0, 1, 1]}, index=[4, 9, 12, 40])
    pre = ColumnTransformer([("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["sex"])],
                            remainder="passthrough", verbose_feature_names_out=False)
    z = pre.fit_transform(frame)
    model = DecisionTreeClassifier(random_state=42).fit(z, [1, 0, 1, 0])
    view = ModelView(model, pre, 1, {"sex_Female": "sex", "sex_Male": "sex", "age": "age"})
    expected, encoded, grouped = tree_shap(view, frame)
    np.testing.assert_allclose(grouped.sex, encoded.sex_Female + encoded.sex_Male)
    np.testing.assert_allclose(expected + grouped.sum(axis=1), view.predict(frame).p_positive)


def test_payload_redaction_and_fallback(fixture):
    view, noisy, original, labels = fixture
    table = interventions(view, noisy, original, labels)
    expected, _, grouped = tree_shap(view, noisy)
    auditor = payload_for(11, table, grouped, expected, "synthetic", "auditor")
    user = payload_for(11, table, grouped, expected, "synthetic", "user")
    assert "restorations" in auditor
    for key in ["restorations", "truth", "sample_id", "age_perturbed", "error_type"]:
        assert key not in user
    assert not {"age", "sex"} & {f["feature"] for f in user["contributions"]}
    result = explain(auditor)
    assert result["source"] == "deterministic_fallback"
    assert auditor["confidence"] in result["text"]


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://example.com/v1",
                                  "http://127.0.0.1@example.com/v1", "http://localhost/v1?key=secret"])
def test_remote_endpoints_blocked(url):
    with pytest.raises(ValueError): LocalClient(url)


def test_llm_validation_and_failures():
    payload = {"confidence": "0.950000", "audience": "auditor", "contributions": [
        {"feature": "education", "direction": "raises", "contribution": "0.100000"}]}
    assert validate("Confidence 0.950000. Education causes income 12345.", payload)
    assert validate("Confidence 0.950000. education lowers probability.", payload)
    assert validate("Confidence 0.950000. education is associated with higher probability.", payload) == []
    payload["restorations"] = {"age": {}}
    assert validate("Confidence 0.950000. Perturbing sex lowered probability.", payload)
    assert validate("Confidence 0.950000. Restorations of all features were performed.", payload)


def test_rr_determinism_domain_and_untouched_features():
    frame = pd.DataFrame({"age": [0, 1] * 50, "sex": ["Male", "Female"] * 50, "other": range(100)})
    a = randomized_response(frame, 1, 42)
    pd.testing.assert_frame_equal(a, randomized_response(frame, 1, 42))
    pd.testing.assert_series_equal(a.other, frame.other)
    assert a.age.isin([0, 1]).all() and a.sex.isin(["Female", "Male"]).all()
    assert (a.age != frame.age).any()
    with pytest.raises(ValueError): randomized_response(frame, -1)


def test_llm_failure_and_acceptance(fixture):
    view, noisy, original, labels = fixture
    table = interventions(view, noisy, original, labels)
    expected, _, grouped = tree_shap(view, noisy)
    p = payload_for(11, table, grouped, expected, "synthetic")
    class Failing:
        def generate(self, payload): raise TimeoutError()
    assert explain(p, Failing())["source"] == "deterministic_fallback"
    class Good:
        def generate(self, payload): return "The confidence is " + payload["confidence"] + ".", "test"
    assert explain(p, Good())["source"] == "local_llm"
    class Bad:
        def generate(self, payload): return "The cause is definitely age at 12345.", "test"
    assert explain(p, Bad())["source"] == "deterministic_fallback"
