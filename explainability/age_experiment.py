"""Isolated, validation-only Age comparison. Never modifies official classifiers."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from fairlearn.metrics import demographic_parity_difference

COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
           "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]
CONFIGS = {"A_tree_multiband": "Albar-style train-learned bands", "B_fixed_multiband": "Jaycie fixed bands",
           "C_tree_binary": "Training-only depth-one split", "D_fixed_binary35": "Predeclared age <35 / >=35"}


def age_boundaries(age, labels, configuration):
    """Only training ages/labels are accepted; open outer bounds avoid test extrema."""
    if configuration in ("A_tree_multiband", "C_tree_binary"):
        learner = DecisionTreeClassifier(max_depth=3 if configuration.startswith("A") else 1,
            criterion="entropy", min_samples_leaf=.05, random_state=42)
        learner.fit(np.asarray(age).reshape(-1, 1), labels)
        cuts = sorted(learner.tree_.threshold[learner.tree_.feature >= 0].tolist())
    elif configuration == "B_fixed_multiband":
        cuts = [25, 30, 35, 40, 50, 60, 70]
    elif configuration == "D_fixed_binary35":
        cuts = [35]
    else:
        raise ValueError("Unknown Age configuration")
    # Tree comparisons are <=threshold; fixed bins are left inclusive.
    return [-np.inf, *cuts, np.inf], configuration.startswith(("A", "C"))


def encode_age(frame, edges, right):
    result = frame.copy()
    result["age"] = pd.cut(result.age, edges, labels=[f"g{i}" for i in range(len(edges)-1)], right=right).astype(str)
    if result.age.isna().any():
        raise ValueError("Age fell outside the declared domain")
    return result


def fixed_tree(train, labels, validation):
    categorical = list(train.select_dtypes(exclude="number").columns)
    encoder = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), categorical)], remainder="passthrough")
    z = encoder.fit_transform(train)
    model = DecisionTreeClassifier(criterion="entropy", max_depth=None, min_samples_leaf=20,
                                    min_samples_split=2, random_state=42).fit(z, labels)
    pred = model.predict(encoder.transform(validation))
    p = model.predict_proba(encoder.transform(validation))[:, list(model.classes_).index(">50K")]
    return pred, p


def support_table(frame, split, configuration):
    categories = sorted(frame.age.unique())
    index = pd.MultiIndex.from_product([categories, ["Female", "Male"]], names=["age_group", "sex"])
    counts = frame.groupby(["age", "sex"]).size().reindex(index, fill_value=0)
    return counts.rename("n").reset_index().assign(split=split, configuration=configuration)


def paired_bootstrap(labels, predictions, repeats=1000, seed=20261128):
    """Paired validation bootstrap conditional on fitted models; no tuning or refit."""
    y = np.asarray(labels) == ">50K"
    pred = {k: np.asarray(v) == ">50K" for k, v in predictions.items()}
    rng = np.random.default_rng(seed)
    values = {k: [] for k in pred}
    for _ in range(repeats):
        ix = rng.integers(0, len(y), len(y))
        truth = y[ix]
        for k, p in pred.items():
            p = p[ix]; tp = (p & truth).sum(); fp = (p & ~truth).sum(); fn = (~p & truth).sum()
            values[k].append([(p == truth).mean(), 2*tp/(2*tp+fp+fn)])
    reference = np.asarray(values["A_tree_multiband"])
    rows = []
    for k in pred:
        v = np.asarray(values[k]); delta = v-reference
        for j, metric in enumerate(["accuracy", "positive_f1"]):
            lo, hi = np.quantile(delta[:, j], [.025, .975])
            rows.append({"configuration": k, "metric": metric, "reference": "A_tree_multiband",
                         "delta_ci_low": lo, "delta_ci_high": hi, "bootstrap_repeats": repeats,
                         "seed": seed, "interpretation": "paired validation resampling; conditional on trained models; exploratory"})
    return pd.DataFrame(rows)


def privacy_probabilities():
    rows = []
    for age_categories in [8, 2]:
        k = age_categories*2
        for eps in [1, 2, 3, 5]:
            p = np.exp(eps)/(np.exp(eps)+k-1); q = 1/(np.exp(eps)+k-1)
            rows.append({"age_categories": age_categories, "joint_categories": k, "epsilon_pair": eps,
                "true_pair_probability": p, "each_alternative_probability": q,
                "age_unchanged_probability": p+q, "sex_unchanged_probability": p+(age_categories-1)*q,
                "inversion_denominator_p_minus_q": p-q,
                "formal_guarantee": "same epsilon-LDP for this chosen joint domain; not stronger because k is smaller"})
    return pd.DataFrame(rows)


def run(data, output, local, repeats=1000, source_commit=None):
    output.mkdir(parents=True, exist_ok=True); local.mkdir(parents=True, exist_ok=True)
    adult = pd.read_csv(data, names=COLUMNS, skipinitialspace=True).replace("?", "Unknown")
    X = adult.drop(columns=["income", "fnlwgt", "education"]); y = adult.income
    trainval, test = train_test_split(X.index, test_size=.2, random_state=42, stratify=y)
    train, val = train_test_split(trainval, test_size=.2, random_state=42, stratify=y.loc[trainval])
    # test IDs are saved locally for verification only. No test inputs/predictions
    # are evaluated, and no winner is selected against test labels/features.
    np.savez(local/"split_ids.npz", train=np.asarray(train), validation=np.asarray(val), test=np.asarray(test))
    common_age = pd.cut(X.loc[val, "age"], [-np.inf, 25, 30, 35, 40, 50, 60, 70, np.inf], right=False).astype(str)
    common = pd.DataFrame({"age": common_age, "sex": X.loc[val, "sex"]})
    rows, groups, definitions, predictions = [], [], {}, {}
    for name in CONFIGS:
        edges, right = age_boundaries(X.loc[train, "age"], y.loc[train], name)
        a, b = encode_age(X.loc[train], edges, right), encode_age(X.loc[val], edges, right)
        prediction, probability = fixed_tree(a, y.loc[train], b)
        predictions[name] = prediction
        pd.DataFrame({"sample_id": val, "truth": y.loc[val], "prediction": prediction,
                      "p_positive": probability}).to_csv(local/f"{name}_validation.csv", index=False)
        precision, recall, f1, _ = precision_recall_fscore_support(y.loc[val], prediction, labels=[">50K"], zero_division=0)
        support = pd.concat([support_table(a, "train", name), support_table(b, "validation", name)])
        groups.append(support)
        native = pd.DataFrame({"age": b.age, "sex": b.sex})
        binary = (prediction == ">50K").astype(int)
        rows.append({"configuration": name, "description": CONFIGS[name], "age_categories": len(edges)-1,
            "inner_boundaries": json.dumps(edges[1:-1]), "right_inclusive": right,
            "n_train": len(train), "n_validation": len(val), "accuracy": accuracy_score(y.loc[val], prediction),
            "positive_precision": precision[0], "positive_recall": recall[0], "positive_f1": f1[0],
            "roc_auc": roc_auc_score(y.loc[val] == ">50K", probability),
            "min_native_age_validation_n": int(b.age.value_counts().min()),
            "min_native_intersection_validation_n": int(support.query("split=='validation'").n.min()),
            "common_audit_age_dpd": demographic_parity_difference(y.loc[val], binary, sensitive_features=common.age),
            "common_audit_intersection_dpd": demographic_parity_difference(y.loc[val], binary, sensitive_features=common),
            "native_age_dpd_NOT_CROSS_COMPARABLE": demographic_parity_difference(y.loc[val], binary, sensitive_features=native.age),
            "native_intersection_dpd_NOT_CROSS_COMPARABLE": demographic_parity_difference(y.loc[val], binary, sensitive_features=native)})
        definitions[name] = {"edges": ["-inf", *edges[1:-1], "inf"], "right_inclusive": right,
                             "fitted_on": "training only" if name.startswith(("A", "C")) else "predeclared",
                             "feature_encoding": "one-hot age categories for every configuration"}
    table = pd.DataFrame(rows); table.to_csv(output/"validation_metrics.csv", index=False)
    pd.concat(groups).to_csv(output/"native_group_support.csv", index=False)
    common.groupby(["age", "sex"]).size().rename("n").to_csv(output/"common_audit_group_support.csv")
    paired_bootstrap(y.loc[val], predictions, repeats).to_csv(output/"paired_bootstrap_vs_A.csv", index=False)
    privacy_probabilities().to_csv(output/"privacy_domain_probabilities.csv", index=False)
    metadata = {"source_commit": source_commit or subprocess.check_output(["git", "rev-parse", "origin/main"], text=True).strip(),
        "implementation_base": "87dffe6", "dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "split_seed": 42, "model_seed": 42, "definitions": definitions,
        "primary_hyperparameters": {"criterion": "entropy", "max_depth": None, "min_samples_leaf": 20, "min_samples_split": 2},
        "selection": "no per-representation tuning; validation comparison only; no team winner chosen",
        "predefined_binary_justification": "35 is a predeclared round-number split separating younger adults; not a universal/professor-approved rule; not selected from validation results",
        "A_difference_from_original": "same train-learned inner cuts; infinite outer bounds replace validation/test-dependent min/max; fitted only on64% train, no supervised pre-CV transformation",
        "common_audit": "Jaycie's fixed eight TRUE age bands x Sex, identical validation individuals for all models",
        "test_limit": "official test results already observed by team; this exploration does not use test metrics or optimize on test data"}
    (output/"provenance.json").write_text(json.dumps(metadata, indent=2)+"\n")
    make_figure(table, output)
    write_team_summary(table, output)
    print(table[["configuration", "inner_boundaries", "accuracy", "positive_precision", "positive_recall", "positive_f1", "roc_auc"]].to_string(index=False))


def write_team_summary(table, output):
    names = dict(zip(CONFIGS, ["A learned 8 bands", "B fixed 8 bands", "C learned binary", "D fixed binary35"]))
    lines = ["# Age representation comparison — validation only", "", "Exploratory results; no official model or team method has been changed.", "",
        "All four use the same 20,838 training / 5,210 validation rows, cleanup, one-hot encoding and fixed entropy tree (depth unrestricted, leaf minimum20, seed42). No per-option tuning or test-set selection.", "",
        "Albar: training-fitted entropy depth3 age tree, min leaf5%; cuts20.5,23.5,26.5,28.5,30.5,35.5,61.5; original outer edges use min/max across splits. Our controlled A uses infinite outer edges to avoid that test influence.",
        "Jaycie: predefined left-inclusive edges25,30,35,40,50,60,70, with infinite outer bounds. The notebook gives no rationale for choosing these specific cutoffs.", "",
        "| Option | Categories | Inner cuts | Accuracy | Precision >50K | Recall >50K | F1 >50K | ROC-AUC | Min native Age×Sex n |", "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in table.iterrows():
        lines.append(f"| {names[r.configuration]} | {r.age_categories} | {r.inner_boundaries} | {r.accuracy:.4f} | {r.positive_precision:.4f} | {r.positive_recall:.4f} | {r.positive_f1:.4f} | {r.roc_auc:.4f} | {r.min_native_intersection_validation_n} |")
    a = table.iloc[0]
    lines += ["", "## Empirical interpretation", ""]
    for i in [2, 3]:
        r = table.iloc[i]
        lines.append(f"Compared with A, {names[r.configuration]} changes accuracy by {100*(r.accuracy-a.accuracy):+.2f} percentage points and F1 by {100*(r.positive_f1-a.positive_f1):+.2f} points.")
    lines.append("In this controlled setup, neither binary option shows severe performance degradation: accuracy is similar and positive-class F1 is slightly higher. This does not establish equivalence or guarantee the same result after privacy/fairness mitigation.")
    uncertainty = pd.read_csv(output/"paired_bootstrap_vs_A.csv")
    for name in ["C_tree_binary", "D_fixed_binary35"]:
        for _, r in uncertainty[uncertainty.configuration == name].iterrows():
            lines.append(f"{names[name]} minus A, {r.metric}: paired 95% bootstrap interval [{100*r.delta_ci_low:+.2f}, {100*r.delta_ci_high:+.2f}] percentage points.")
    lines += ["Paired validation-bootstrap intervals are in paired_bootstrap_vs_A.csv. They condition on these fitted models, do not include training-set variability, and are exploratory. Do not generalize a small difference into a universal performance claim.", "",
        "## Conditional recommendations — team/professor decision remains open", "",
        "The PDF says 'binarize Age' without defining it. Distinguish a two-category Age variable from multiple categories subsequently encoded as one-hot binary columns; the professor has not confirmed which interpretation is intended.",
        "If two Age categories are required: compare C's supervised, training-only split with D's simple predeclared35 rule. C can adapt to the training cohort but must be saved and fitted inside folds if used in CV; D is easier to explain/reproduce but is not universally meaningful. Agree one rule before adopting it.",
        "If multi-band one-hot is accepted: B is simple and already used in Q4; A is adaptive but has fold-fitting/provenance requirements. Use the same definition in all classifiers/protected-group evaluations, not a performance-only automatic winner.",
        "A and B preserve more age detail but create16 Age×Sex groups, including smaller support. Binary options have4 joint groups and are simpler but lose within-bin detail. Native-group fairness scores change meaning with the grouping; compare the common true audit grouping separately.",
        "At fixed epsilon, a4-category rather than16-category randomized-response domain changes true-pair retention and count-estimation conditioning, not the formal epsilon-LDP level. That alone does not guarantee better prediction utility.", "",
        "Albar/Jaycie/Umer need a shared edge list, boundary inclusivity, labels, fixed split IDs and metadata for the noise mechanism. A change requires refitting classifiers, regenerating privatized responses, updating fairness groups, repeating affected sustainability measurements, and rerunning6/7. Umer's Q5 is not reimplemented here.", "",
        "## WhatsApp draft", ""]
    c, d = table.iloc[2], table.iloc[3]
    lines.append(f"Quick validation-only Age check: same rows/tree/settings, no tuning or test selection. Learned8 bands: acc {a.accuracy:.4f}, F1 {a.positive_f1:.4f}; fixed8: {table.iloc[1].accuracy:.4f}/{table.iloc[1].positive_f1:.4f}; learned binary (cut {c.inner_boundaries}): {c.accuracy:.4f}/{c.positive_f1:.4f}; binary35: {d.accuracy:.4f}/{d.positive_f1:.4f}. These results test the 'binary is horrible' concern for this fixed setup, not every model. We still need the professor's interpretation and one agreed definition for Q1/3/4/5. No official model changed. I saved support counts, paired uncertainty and privacy-domain probabilities too.")
    (output/"TEAM_AGE_SUMMARY.md").write_text("\n".join(lines)+"\n")


def make_figure(table, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(4)
    ax.bar(x-.16, table.accuracy, .32, label="Validation accuracy")
    ax.bar(x+.16, table.positive_f1, .32, label="Validation positive F1")
    ax.set_xticks(x, ["A learned8", "B fixed8", "C learned2", "D fixed2 /35"])
    ax.set_ylim(0, 1); ax.legend(); ax.set_ylabel("Score")
    ax.set_title("Exploratory Age comparison: same fixed classifier, no test evaluation")
    fig.tight_layout(); fig.savefig(output/"age_validation_comparison.png", dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("adult.data"))
    parser.add_argument("--output", type=Path, default=Path("docs/explainability/evidence/age_57c0b28"))
    parser.add_argument("--local", type=Path, default=Path("results/age_57c0b28"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--source-commit", help="Declared source commit for a source-only export without git")
    a = parser.parse_args(); run(a.data, a.output, a.local, a.bootstrap, a.source_commit)


if __name__ == "__main__":
    main()
