"""Run Exercises 6/7 on the actual executed team notebook objects."""
import argparse
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .analysis import compare_baseline, tree_shap, case_ids
from .cli import run, write_json
from .language import payload_for


def baseline_cases(bundle):
    pred = bundle["view"].predict(bundle["original"])
    pred["sample_id"] = pred.index
    pred["condition"] = "noisy"  # common prediction-table schema; no privacy claim
    pred["truth"] = bundle["labels"]
    pred["error"] = pred.prediction != pred.truth
    pred["error_type"] = np.where(~pred.error, "correct", np.where(pred.prediction == ">50K", "FP", "FN"))
    pred["age_perturbed"], pred["sex_perturbed"] = False, False
    ids = case_ids(pred, per_type=1)
    reference, _, grouped = tree_shap(bundle["view"], bundle["original"].loc[ids])
    return [payload_for(i, pred, grouped, reference, bundle["metadata"]["provenance"],
                        sensitive_columns=bundle["metadata"].get("sensitive_columns", ["age_bin", "sex"]), model_role="baseline",
                        include_restorations=False) for i in ids]


def run_team(inputs, output, evidence):
    output.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    baseline = joblib.load(inputs / "baseline.joblib")
    summaries, comparisons, invariants, metrics = [], [], [], []
    private_paths = sorted(inputs.glob("private_epsilon_*.joblib"), key=lambda p: float(p.stem.split('_')[-1]))
    if not private_paths:
        raise ValueError("No real private bundles found; execute the teammate notebook first")
    epsilons = []
    for bundle_path in private_paths:
        bundle = joblib.load(bundle_path)
        epsilon = bundle["metadata"]["epsilon_total"]
        epsilons.append(epsilon)
        view = bundle["view"]
        frozen = joblib.hash((view.model, view.preprocess))
        folder = output / f"epsilon_{epsilon}"
        summary = run(bundle, folder, (.8, .9, .95, .99))
        summary["epsilon_total"] = epsilon
        summaries.append(summary)
        table = pd.read_csv(folder / "auditor_interventions.csv")
        joined, comparison, effect = compare_baseline(baseline["view"], baseline["original"], baseline["labels"], table)
        joined.to_csv(folder / "auditor_baseline_comparison.csv", index=False)
        effect.to_csv(folder / "auditor_noise_effect.csv")
        comparison["epsilon_total"] = epsilon
        comparison.to_csv(folder / "baseline_comparison_summary.csv", index=False)
        comparisons.append(comparison)
        for condition, label in [("baseline", "A_baseline_original"), ("noisy", "B_private_noisy"),
                                  ("age", "C_private_restore_age"), ("sex", "D_private_restore_sex"),
                                  ("both", "E_private_restore_both")]:
            part = joined[joined.condition == ("noisy" if condition == "baseline" else condition)]
            prediction = part.baseline_prediction if condition == "baseline" else part.prediction
            confidence = part.baseline_confidence if condition == "baseline" else part.confidence
            p_true = part.baseline_p_true if condition == "baseline" else part.p_true
            metrics.append({"epsilon_total": epsilon, "condition": label, "n_test": len(part),
                "errors": int((prediction != part.truth).sum()),
                "accuracy": accuracy_score(part.truth, prediction),
                "positive_f1": f1_score(part.truth, prediction, pos_label=">50K"),
                "high_confidence_errors_ge_0_9": int(((prediction != part.truth) & (confidence >= .9)).sum()),
                "mean_probability_true_class": float(p_true.mean())})
        if joblib.hash((view.model, view.preprocess)) != frozen:
            raise AssertionError("The fitted model/preprocessor changed during analysis")
        invariants.append({"epsilon": epsilon, "fitted_model_and_preprocessor_unchanged": True,
                           "fitted_object_fingerprint": frozen})
        for name in ["summary.csv", "stratified_summary.csv", "shap_importance.csv", "shap_intervention_relationship.json"]:
            shutil.copyfile(folder / name, evidence / f"epsilon_{epsilon}_{name}")
    full = pd.concat(summaries, ignore_index=True)
    comparison = pd.concat(comparisons, ignore_index=True)
    full.to_csv(output / "comparison.csv", index=False)
    full.to_csv(evidence / "private_thresholds_and_restorations.csv", index=False)
    comparison.to_csv(evidence / "baseline_private_comparison.csv", index=False)
    pd.DataFrame(metrics).to_csv(evidence / "five_condition_metrics.csv", index=False)
    write_json(evidence / "fixed_model_checks.json", invariants)
    for name in ["alignment.json", "privacy_test_summary.csv", "privacy_count_results.csv", "privacy_true_counts.csv",
                 "privacy_reported_counts.csv", "privacy_estimated_counts.csv", "baseline_fairness_test_summary.csv", "baseline_fairness_validation.csv"]:
        shutil.copyfile(inputs / name, evidence / name)
    write_json(evidence / "private_model_provenance.json", [joblib.load(p)["metadata"] for p in private_paths])
    # Natural-language evaluation: six preselected primary private cases, two
    # nonzero-effect cases (largest absolute both-restoration delta per FP/FN),
    # two baseline cases, and user versions of the two effect cases. No case IDs
    # or individual evidence are copied to the tracked aggregate directory.
    primary_epsilon = 3 if 3 in epsilons else epsilons[0]
    bundle = next(joblib.load(p) for p in private_paths if joblib.load(p)["metadata"]["epsilon_total"] == primary_epsilon)
    folder = output / f"epsilon_{primary_epsilon}"
    existing = json.loads((folder / "auditor_explanations.json").read_text())
    cases = [{"payload": dict(x["payload"], model_role="private"), "selection": "primary_top3_per_FP_FN"} for x in existing]
    table = pd.read_csv(folder / "auditor_interventions.csv")
    selected = table[(table.condition == "both") & table.error_type.ne("correct") & (table.delta_p_positive.abs() > 1e-12)].copy()
    selected["magnitude"] = selected.delta_p_positive.abs()
    selected["stable_key"] = selected.sample_id.astype(str)
    ids = selected.sort_values(["magnitude", "stable_key"], ascending=[False, True]).groupby("error_type").head(1).sample_id.tolist()
    reference, _, grouped = tree_shap(bundle["view"], bundle["noisy"].loc[ids])
    for audience in ["auditor", "user"]:
        for i in ids:
            p = payload_for(i, table, grouped, reference, bundle["metadata"]["provenance"], audience,
                            bundle["metadata"].get("sensitive_columns", ["age_band", "sex"]), model_role="private")
            cases.append({"payload": p, "selection": "largest_absolute_both_effect_per_FP_FN"})
    cases.extend({"payload": p, "selection": "baseline_top1_per_FP_FN"} for p in baseline_cases(baseline))
    write_json(output / "language_cases.json", cases)
    write_json(output / "run_checks.json", {"invariants": invariants,
        "n_language_cases": len(cases), "real_team_only": True, "development_module_used": False})
    make_comparison_figure(full, comparison, evidence, baseline["metadata"]["team_commit"][:7])
    for name in ["sensitivity.png", "shap_importance.png"]:
        shutil.copyfile(folder / name, evidence / f"epsilon_{primary_epsilon}_{name}")
    print(full.query("threshold == .9").to_string(index=False))
    print(comparison.query("cohort == 'private_error_confidence_ge_0.9' and condition == 'both'").to_string(index=False))


def make_comparison_figure(summary, comparison, output, source_commit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    noisy = summary[(summary.threshold == .9) & (summary.condition == "noisy")]
    axes[0].bar(noisy.epsilon_total, noisy.false_negatives, label="FN")
    axes[0].bar(noisy.epsilon_total, noisy.false_positives, bottom=noisy.false_negatives, label="FP")
    axes[0].set_ylabel(f"High-confidence errors (>=0.90), n_test={int(noisy.n_test.iloc[0])}")
    axes[0].legend()
    for name in ["age", "sex", "both"]:
        part = summary[(summary.threshold == .9) & (summary.condition == name)]
        axes[1].plot(part.epsilon_total, part.correction_rate*100, marker="o", label=name)
    axes[1].set_ylabel("Corrected / private high-confidence errors (%)")
    axes[1].legend()
    part = comparison[(comparison.cohort == "private_error_confidence_ge_0.9") & (comparison.condition == "noisy")]
    axes[2].bar(part.epsilon_total, part.shared_baseline_private_errors, label="Shared with Q1")
    axes[2].bar(part.epsilon_total, part.introduced_private_pipeline_errors, bottom=part.shared_baseline_private_errors, label="Q1 correct")
    axes[2].set_ylabel("Private high-confidence errors (count)")
    axes[2].legend()
    for ax in axes:
        ax.set_xticks(sorted(summary.epsilon_total.unique())); ax.set_xlabel("Joint-pair epsilon")
    fig.suptitle(f"Team {source_commit}: current versioned Age representations", fontsize=11)
    fig.tight_layout(); fig.savefig(output / "epsilon_baseline_comparison.png", dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("results/team_57c0b28/inputs"))
    parser.add_argument("--output", type=Path, default=Path("results/team_57c0b28/analysis"))
    parser.add_argument("--evidence", type=Path, default=Path("docs/explainability/evidence/team_57c0b28"))
    args = parser.parse_args()
    run_team(args.inputs, args.output, args.evidence)


if __name__ == "__main__":
    main()
