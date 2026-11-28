"""TEMPORARY development fixture, not Jaycie's Exercise 4 implementation."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from .analysis import ModelView

COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
           "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
           "hours-per-week", "native-country", "income"]


def randomized_response(frame, epsilon, seed=42):
    """Independent binary RR per attribute; total epsilon split equally.

    Retain probability logistic(epsilon/2); otherwise flip. Composition bounds
    release of the two bits by epsilon for this mechanism. Other Adult columns,
    labels, learned model, and auditor artifacts are NOT protected by this claim.
    """
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    noisy = frame.copy()
    rng = np.random.default_rng(seed)
    keep = 1 / (1 + np.exp(-epsilon / 2))
    for col, domain in [("age", [0, 1]), ("sex", ["Female", "Male"])]:
        if not frame[col].isin(domain).all():
            raise ValueError(f"{col} must be binary in {domain}")
        flip = rng.random(len(frame)) >= keep
        noisy.loc[flip, col] = frame.loc[flip, col].map(dict(zip(domain, domain[::-1])))
    return noisy


def development_bundle(data, epsilon, seed=42):
    adult = pd.read_csv(data, names=COLUMNS, skipinitialspace=True).replace("?", "Unknown")
    original = adult.drop(columns=["income", "fnlwgt", "education"])
    # Predeclared threshold; differs from Albar's eight learned age groups.
    original["age"] = (original.age >= 35).astype(int)
    labels = adult.income
    trainval, test = train_test_split(original.index, test_size=.2, random_state=seed, stratify=labels)
    train, validation = train_test_split(trainval, test_size=.2, random_state=seed, stratify=labels.loc[trainval])
    noisy = randomized_response(original, epsilon, seed)
    categorical = list(original.select_dtypes(exclude="number").columns)
    numeric = [c for c in original if c not in categorical]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
                             ("num", "passthrough", numeric)], verbose_feature_names_out=False)
    z = pre.fit_transform(noisy.loc[train])
    tree = DecisionTreeClassifier(max_depth=7, min_samples_leaf=20, criterion="entropy", random_state=seed).fit(z, labels.loc[train])
    names = list(pre.get_feature_names_out())
    groups = []
    for c, categories in zip(categorical, pre.named_transformers_["cat"].categories_):
        groups.extend([c] * len(categories))
    groups.extend(numeric)
    return {"view": ModelView(tree, pre, ">50K", dict(zip(names, groups))),
            "noisy": noisy.loc[test], "original": original.loc[test], "labels": labels.loc[test],
            "metadata": {"provenance": "DEVELOPMENT ONLY: Adult data + temporary RR/tree; not the team private classifier",
                         "epsilon_total": epsilon, "epsilon_per_attribute": epsilon / 2,
                         "mechanism": "independent binary randomized response",
                         "seed": seed, "age_definition": "age >= 35 (predeclared development choice)",
                         "split_sizes": [len(train), len(validation), len(test)],
                         "split_policy": "stratified 64/16/20 seed 42; tree fitted on training only",
                         "model": tree.get_params(), "sample_id": "zero-based adult.data row number"}}
