"""python -m explainability.cli --help"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import interventions, aggregate, case_ids, select_errors, tree_shap
from .language import LocalClient, explain, payload_for


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")


def run(bundle, out, thresholds, client=None, audience="auditor", language_mode="prose"):
    out.mkdir(parents=True, exist_ok=True)
    view, noisy, original, labels = [bundle[k] for k in ("view", "noisy", "original", "labels")]
    metadata = bundle["metadata"]
    table = interventions(view, noisy, original, labels,
                          sensitive=tuple(metadata.get("sensitive_columns", ["age", "sex"])))
    table.to_csv(out / "auditor_interventions.csv", index=False)
    probabilities = table.pivot(index="sample_id", columns="condition", values="p_positive")
    probabilities["both_minus_age_delta"] = probabilities.both - probabilities.age
    probabilities["both_minus_sex_delta"] = probabilities.both - probabilities.sex
    probabilities["interaction_delta"] = probabilities.both - probabilities.age - probabilities.sex + probabilities.noisy
    probabilities.to_csv(out / "auditor_restoration_comparison.csv")
    summary = aggregate(table, thresholds)
    summary.to_csv(out / "summary.csv", index=False)
    selected = select_errors(table, .9)
    probabilities.loc[selected.sample_id].describe().to_csv(out / "restoration_comparison_summary.csv")
    ids = case_ids(table)
    write_json(out / "metadata.json", metadata)
    write_json(out / "case_selection.json", {"policy": "top 3 confidence per FP/FN, ties by string sample ID",
                                             "threshold": .9, "ids": ids})
    explanations = []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    summary.drop_duplicates("threshold").plot(x="threshold", y="n_high_confidence_errors", marker="o", ax=axes[0], legend=False)
    axes[0].set_ylabel("High-confidence errors (count)")
    summary[summary.threshold == .9].plot.bar(x="condition", y="correction_rate", ax=axes[1], legend=False, rot=0)
    axes[1].set_ylabel("Correction fraction")
    axes[1].set_title("Errors with confidence >= 0.90", fontsize=10)
    axes[1].set_ylim(0, 1)
    for bar in axes[1].patches:
        height = bar.get_height()
        if np.isfinite(height):
            axes[1].annotate(f"{height:.1%}", (bar.get_x() + bar.get_width()/2, height),
                             xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    fig.suptitle(metadata["provenance"], fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sensitivity.png", dpi=160)
    plt.close(fig)
    if len(selected):
        expected, encoded, grouped = tree_shap(view, noisy.loc[selected.sample_id])
        encoded.to_csv(out / "auditor_shap_encoded.csv")
        grouped.to_csv(out / "auditor_shap_grouped.csv")
        importance = grouped.abs().mean().sort_values(ascending=False)
        importance.rename("mean_absolute_shap_probability").to_csv(out / "shap_importance.csv")
        fig, ax = plt.subplots(figsize=(8, 5))
        importance.head(12).sort_values().plot.barh(ax=ax)
        ax.set_xlabel("Mean |grouped SHAP| in positive-class probability units")
        ax.set_title("High-confidence errors only; not global feature importance", fontsize=10)
        fig.suptitle(metadata["provenance"], fontsize=7)
        fig.tight_layout(); fig.savefig(out / "shap_importance.png", dpi=160); plt.close(fig)
        relations = []
        for condition, feature in [("age", metadata.get("sensitive_columns", ["age", "sex"])[0]),
                                   ("sex", metadata.get("sensitive_columns", ["age", "sex"])[1])]:
            part = table[(table.condition == condition) & table.sample_id.isin(selected.sample_id)].set_index("sample_id")
            if feature not in grouped:
                continue
            part["shap"] = grouped[feature].reindex(part.index)
            corr = part[["shap", "delta_p_positive"]].corr().iloc[0, 1]
            relations.append({"condition": condition, "n": len(part),
                              "pearson_shap_vs_restoration_delta": float(corr) if np.isfinite(corr) else None,
                              "note": "Association only; SHAP reference differs from restoration baseline"})
        write_json(out / "shap_intervention_relationship.json", relations)
        # Aggregate every selected error, including unperturbed strata and FP/FN.
        strata = table[table.sample_id.isin(selected.sample_id)].groupby(
            ["condition", "error_type", "age_perturbed", "sex_perturbed"], observed=True).agg(
                n=("sample_id", "size"), corrected=("corrected", "sum"),
                mean_delta_p=("delta_p_positive", "mean"), mean_delta_confidence=("delta_confidence", "mean"))
        strata["correction_rate"] = strata.corrected / strata.n
        strata.to_csv(out / "stratified_summary.csv")
        for sample in ids:
            payload = payload_for(sample, table, grouped, expected, metadata["provenance"], audience,
                                  metadata.get("sensitive_columns", ["age", "sex"]),
                                  positive_class=metadata.get("positive_class_description", str(view.positive_label)),
                                  model_role=metadata.get("model_role", "private"))
            if language_mode == 'bounded':
                from .grounded_language import select_and_render, template_explanation
                explanation = select_and_render(payload,client) if client else template_explanation(payload)
            else:
                explanation = explain(payload, client)
            explanations.append({"payload": payload, "explanation": explanation})
        if ids:
            fig, ax = plt.subplots(figsize=(8, 5))
            values = grouped.loc[ids[0]].sort_values(key=abs).tail(10)
            values.plot.barh(ax=ax, color=["#d35d60" if v > 0 else "#447bb5" for v in values])
            ax.set_xlabel("Contribution to P(>50K); negative lowers, positive raises")
            ax.set_title(f"Auditor case {ids[0]}; reference P(>50K)={expected:.3f}")
            fig.suptitle(metadata["provenance"], fontsize=7)
            fig.tight_layout(); fig.savefig(out / "local_case.png", dpi=160); plt.close(fig)
    write_json(out / f"{audience}_explanations.json", explanations)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Exercises 6/7. All result directories contain auditor data; do not publish them wholesale.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo-data", type=Path, help="Adult data: use an explicitly temporary RR/tree model")
    source.add_argument("--bundle", type=Path, help="Trusted local joblib bundle; pickle can execute code. Never load an untrusted file.")
    parser.add_argument("--output", type=Path, default=Path("results/explainability"))
    parser.add_argument("--epsilons", type=float, nargs="+", default=[.5, 1, 2, 4])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[.8, .9, .95, .99])
    parser.add_argument("--llm", action="store_true")
    parser.add_argument('--llm-mode',choices=['prose','bounded'],default='bounded',help='Default: bounded LLM fact selection with deterministic wording; prose reproduces the original interface')
    parser.add_argument("--endpoint", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--model")
    parser.add_argument("--audience", choices=["auditor", "user"], default="auditor")
    args = parser.parse_args()
    client = LocalClient(args.endpoint, args.model) if args.llm else None
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    if args.demo_data:
        from .development import development_bundle
        for epsilon in args.epsilons:
            bundle = development_bundle(args.demo_data, epsilon)
            bundle["metadata"]["dataset_sha256"] = hashlib.sha256(args.demo_data.read_bytes()).hexdigest()
            summary = run(bundle, args.output / f"epsilon_{epsilon:g}", args.thresholds, client, args.audience,args.llm_mode)
            summary["epsilon_total"] = epsilon
            summaries.append(summary)
    else:
        import joblib
        bundle = joblib.load(args.bundle)
        if "provenance" not in bundle["metadata"]:
            raise ValueError("Bundle metadata must state provenance")
        summaries.append(run(bundle, args.output, args.thresholds, client, args.audience,args.llm_mode))
    pd.concat(summaries).to_csv(args.output / "comparison.csv", index=False)
    print(pd.concat(summaries).query("threshold == 0.9").to_string(index=False))


if __name__ == "__main__":
    main()
