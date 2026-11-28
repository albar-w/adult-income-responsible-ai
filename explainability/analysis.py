"""Auditor-only analysis. Nothing in this module fits or refits a model."""
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ModelView:
    """Raw model-input frames go through the SAME fitted preprocessor for every call.

    feature_groups maps each transformed name to its original input column.
    A Pipeline may instead be supplied as model with preprocess=None, for prediction;
    TreeSHAP requires the explicit final tree and fitted preprocessor.
    """
    model: Any
    preprocess: Any = None
    positive_label: Any = ">50K"
    feature_groups: dict = None

    def transform(self, frame):
        return frame if self.preprocess is None else self.preprocess.transform(frame)

    def predict(self, frame):
        z = self.transform(frame)
        classes = np.asarray(self.model.classes_)
        if classes.ndim != 1 or len(classes) != 2:
            raise ValueError("A binary classifier with classes_ is required")
        positions = np.flatnonzero(classes == self.positive_label)
        if len(positions) != 1:
            raise ValueError("positive_label is absent from classes_")
        proba = np.asarray(self.model.predict_proba(z), dtype=float)
        if (proba.shape != (len(frame), 2) or not np.isfinite(proba).all()
                or (proba < 0).any() or (proba > 1).any()
                or not np.allclose(proba.sum(axis=1), 1)):
            raise ValueError("Invalid class probabilities")
        pred = np.asarray(self.model.predict(z))
        if pred.shape != (len(frame),) or not np.isin(pred, classes).all():
            raise ValueError("Invalid predictions")
        # Confidence belongs to the actual predicted class, including tie policies.
        pred_column = np.array([np.flatnonzero(classes == v)[0] for v in pred])
        return pd.DataFrame({"prediction": pred,
                             "p_positive": proba[:, positions[0]],
                             "confidence": proba[np.arange(len(frame)), pred_column]},
                            index=frame.index)


def check_alignment(noisy, original, labels, sensitive=("age", "sex")):
    if len(sensitive) != 2 or len(set(sensitive)) != 2:
        raise ValueError("Specify exactly two distinct sensitive columns: Age and Sex")
    if any(c not in noisy or c not in original for c in sensitive):
        raise ValueError("Sensitive columns are absent from the input schema")
    if not isinstance(labels, pd.Series):
        raise ValueError("labels must be a Series indexed by stable sample IDs")
    for obj in (noisy, original, labels):
        if not obj.index.is_unique or obj.index.hasnans:
            raise ValueError("Sample IDs must be unique and nonmissing")
    if not noisy.index.equals(original.index) or not noisy.index.equals(labels.index):
        raise ValueError("Exact ordered sample-ID alignment is required; join explicitly first")
    if not noisy.columns.equals(original.columns):
        raise ValueError("Original and noisy frames must have the same ordered columns")
    if labels.isna().any() or noisy[list(sensitive)].isna().any().any() or original[list(sensitive)].isna().any().any():
        raise ValueError("Missing labels or sensitive values")
    other = [c for c in noisy if c not in sensitive]
    if not noisy[other].equals(original[other]):
        raise ValueError("Non-sensitive features differ between original and noisy samples")


def interventions(view, noisy, original, labels, sensitive=("age", "sex")):
    """Four controlled input restorations; no training and no other features changed."""
    check_alignment(noisy, original, labels, sensitive)
    if not np.isin(labels, view.model.classes_).all():
        raise ValueError("Ground-truth labels do not match classifier classes")
    result = []
    baseline = view.predict(noisy)
    for name, cols in [("noisy", ()), ("age", sensitive[:1]),
                       ("sex", sensitive[1:]), ("both", sensitive)]:
        frame = noisy.copy()
        for c in cols:
            frame[c] = original[c]
        pred = view.predict(frame)
        pred["sample_id"] = noisy.index
        pred["condition"] = name
        pred["truth"] = labels
        pred["error"] = pred.prediction != labels
        pred["delta_p_positive"] = pred.p_positive - baseline.p_positive
        pred["delta_confidence"] = pred.confidence - baseline.confidence
        pred["flip"] = pred.prediction != baseline.prediction
        pred["corrected"] = (baseline.prediction != labels) & ~pred.error
        pred["age_perturbed"] = noisy[sensitive[0]] != original[sensitive[0]]
        pred["sex_perturbed"] = noisy[sensitive[1]] != original[sensitive[1]]
        pred["error_type"] = np.where(baseline.prediction == labels, "correct",
                                      np.where(baseline.prediction == view.positive_label, "FP", "FN"))
        result.append(pred.reset_index(drop=True))
    return pd.concat(result, ignore_index=True)


def select_errors(table, threshold=0.90):
    if not 0.5 <= threshold <= 1:
        raise ValueError("Confidence threshold must lie in [0.5, 1]")
    base = table[table.condition == "noisy"]
    return base.loc[base.error & (base.confidence >= threshold)].copy()


def aggregate(table, thresholds=(0.8, 0.9, 0.95, 0.99)):
    base = table[table.condition == "noisy"]
    rows = []
    for threshold in thresholds:
        selected = select_errors(table, threshold)
        for condition in ("noisy", "age", "sex", "both"):
            part = table[(table.condition == condition) & table.sample_id.isin(selected.sample_id)]
            rows.append({"threshold": threshold, "condition": condition,
                         "n_test": len(base), "n_errors": int(base.error.sum()),
                         "n_high_confidence_errors": len(selected),
                         "fraction_test": len(selected) / len(base) if len(base) else 0,
                         "fraction_errors": len(selected) / base.error.sum() if base.error.sum() else 0,
                         "false_positives": int((selected.error_type == "FP").sum()),
                         "false_negatives": int((selected.error_type == "FN").sum()),
                         "age_perturbed": int(selected.age_perturbed.sum()),
                         "sex_perturbed": int(selected.sex_perturbed.sum()),
                         "flips": int(part.flip.sum()), "corrected": int(part.corrected.sum()),
                         "correction_rate": float(part.corrected.mean()) if len(part) else None,
                         "mean_p_positive": float(part.p_positive.mean()) if len(part) else None,
                         "mean_confidence": float(part.confidence.mean()) if len(part) else None,
                         "mean_absolute_delta_p_positive": float(part.delta_p_positive.abs().mean()) if len(part) else None,
                         "mean_delta_p_positive": float(part.delta_p_positive.mean()) if len(part) else None,
                         "mean_delta_confidence": float(part.delta_confidence.mean()) if len(part) else None})
    return pd.DataFrame(rows)


def case_ids(table, threshold=0.9, per_type=3):
    """Highest confidence within FP/FN, then string sample ID; fixed before results."""
    errors = select_errors(table, threshold).assign(
        stable_key=lambda d: d.sample_id.astype(str))
    return errors.sort_values(["confidence", "stable_key"], ascending=[False, True]).groupby(
        "error_type", sort=True).head(per_type).sample_id.tolist()


def tree_shap(view, frame):
    """TreeSHAP for sklearn trees; fail explicitly for an unsupported architecture.

    Tree-path-dependent reference uses fitted leaf counts, not a test background.
    sklearn decision-tree raw outputs are class probabilities. Verify this identity
    rather than assuming every tree library uses the same scale.
    """
    import shap
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    if not isinstance(view.model, (DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier)):
        raise TypeError("TreeSHAP adapter supports sklearn probability trees only; adapt explicitly for another model")
    z = view.transform(frame)
    if hasattr(z, "toarray"):
        z = z.toarray()
    if hasattr(z, "columns"):
        names = list(z.columns)
    elif view.preprocess is not None:
        names = list(view.preprocess.get_feature_names_out())
    else:
        names = list(frame.columns)
    pos = list(view.model.classes_).index(view.positive_label)
    explainer = shap.TreeExplainer(view.model, feature_perturbation="tree_path_dependent", model_output="raw")
    raw = explainer.shap_values(z)
    values = raw[pos] if isinstance(raw, list) else np.asarray(raw)[:, :, pos]
    expected = float(np.asarray(explainer.expected_value)[pos])
    if not np.allclose(expected + values.sum(axis=1), view.predict(frame).p_positive, atol=1e-6):
        raise ValueError("SHAP additivity failed in positive-class probability space")
    values = pd.DataFrame(values, index=frame.index, columns=names)
    mapping = view.feature_groups or {name: name for name in names}
    if set(names) != set(mapping) or not set(mapping.values()).issubset(frame.columns):
        raise ValueError("Provide a complete transformed-feature to input-column mapping")
    grouped = values.T.groupby(pd.Index([mapping[n] for n in names]), sort=False).sum().T
    return expected, values, grouped
