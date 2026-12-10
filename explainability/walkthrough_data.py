"""Read saved real-team results; add diagnostics/case plots without retraining."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.calibration import calibration_curve

from .analysis import tree_shap, select_errors
from .cli import write_json


def restoration_examples(table):
    base = table[table.condition == "noisy"].set_index("sample_id")
    both = table[table.condition == "both"].set_index("sample_id").copy()
    truth_positive = base.truth == ">50K"
    p_true_noisy = np.where(truth_positive, base.p_positive, 1-base.p_positive)
    p_true_both = np.where(truth_positive, both.p_positive, 1-both.p_positive)
    # Positive means the restoration increases wrong-class probability.
    both["restoration_delta_p_wrong"] = p_true_noisy-p_true_both
    both["magnitude"] = both.delta_p_positive.abs()
    both["stable_key"] = both.index.astype(str)
    masks = {
        "corrected_error": both.corrected,
        "introduced_error": both.error & both.error_type.eq("correct"),
        "reduced_wrong_confidence_same_prediction": both.error & both.error_type.ne("correct") & ~both.flip & (both.restoration_delta_p_wrong < -1e-12),
        "increased_wrong_confidence": both.error & both.error_type.ne("correct") & ~both.flip & (both.restoration_delta_p_wrong > 1e-12),
        "no_effect_on_error": both.error & (both.magnitude <= 1e-12)}
    selected = []
    for name, mask in masks.items():
        subset = both[mask].sort_values(["magnitude", "stable_key"], ascending=[False, True])
        if len(subset):
            selected.append({"purpose": name, "sample_id": subset.index[0],
                "selection_rule": "largest absolute both-restoration probability delta within stated outcome; ties string ID; illustrative only"})
    hc = select_errors(table).assign(stable_key=lambda d: d.sample_id.astype(str))
    for kind in ["FP", "FN"]:
        part = hc[hc.error_type == kind].sort_values(["confidence", "stable_key"], ascending=[False, True])
        if len(part):
            selected.append({"purpose": f"high_confidence_{kind}", "sample_id": part.iloc[0].sample_id,
                "selection_rule": "highest confidence within FP/FN, ties string ID; aggregate findings separate"})
    return selected


def run(root, local, evidence, sample_size=256):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    local.mkdir(parents=True, exist_ok=True); evidence.mkdir(parents=True, exist_ok=True)
    metrics, global_rows, calibration, confusion = [], [], [], []
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, epsilon in zip(axes.ravel(), [1, 2, 3, 5]):
        bundle = joblib.load(root/"inputs"/f"private_epsilon_{epsilon}.joblib")
        table = pd.read_csv(root/"analysis"/f"epsilon_{epsilon}"/"auditor_interventions.csv")
        base = table[table.condition == "noisy"]
        y = base.truth == ">50K"; pred = base.prediction == ">50K"
        precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary")
        metrics.append({"epsilon": epsilon, "n_test": len(base), "accuracy": float((~base.error).mean()),
            "precision": precision, "recall": recall, "positive_f1": f1,
            "roc_auc": roc_auc_score(y, base.p_positive), "brier_score": brier_score_loss(y, base.p_positive)})
        cm = confusion_matrix(y, pred, labels=[False, True])
        confusion.append({"epsilon": epsilon, "TN": int(cm[0,0]), "FP": int(cm[0,1]), "FN": int(cm[1,0]), "TP": int(cm[1,1])})
        for error, label in [(False, "Correct"), (True, "Incorrect")]:
            ax.hist(base.loc[base.error == error, "confidence"], bins=np.linspace(.5,1,16),
                    alpha=.5, density=True, label=f"{label} (n={(base.error == error).sum()})")
        ax.set_title(f"epsilon {epsilon}"); ax.set_xlabel("Predicted-class confidence"); ax.set_ylabel("Within-group density"); ax.legend(fontsize=8)
        observed, predicted = calibration_curve(y, base.p_positive, n_bins=8, strategy="uniform")
        calibration.extend({"epsilon":epsilon, "mean_predicted_positive_probability": p, "observed_positive_fraction": o}
                           for p,o in zip(predicted,observed))
        ids = np.random.default_rng(20261128).choice(bundle["noisy"].index, size=min(sample_size,len(base)), replace=False)
        reference, _, grouped = tree_shap(bundle["view"],bundle["noisy"].loc[ids])
        global_rows.extend({"epsilon":epsilon,"feature":c,"mean_absolute_shap":float(grouped[c].abs().mean()),"n_sample":len(ids)} for c in grouped)
    figure.suptitle("Real-team frozen models: confidence is not calibrated correctness")
    figure.tight_layout(); figure.savefig(evidence/"confidence_distributions.png",dpi=150); plt.close(figure)
    pd.DataFrame(metrics).to_csv(evidence/"private_diagnostics.csv",index=False)
    pd.DataFrame(confusion).to_csv(evidence/"confusion_counts.csv",index=False)
    pd.DataFrame(global_rows).to_csv(evidence/"sample_global_shap.csv",index=False)
    pd.DataFrame(calibration).to_csv(evidence/"reliability_bins.csv",index=False)
    fig, ax = plt.subplots(figsize=(7,5))
    for epsilon in [1,2,3,5]:
        part = pd.DataFrame(calibration).query('epsilon == @epsilon')
        ax.plot(part.mean_predicted_positive_probability,part.observed_positive_fraction,marker='o',label=f'epsilon {epsilon}')
    ax.plot([0,1],[0,1],'k--',label='Perfect calibration'); ax.legend();ax.set_xlabel('Mean P(>50K) in bin');ax.set_ylabel('Observed >50K fraction')
    ax.set_title('Test diagnostic only; no calibration model fitted')
    fig.tight_layout();fig.savefig(evidence/'reliability_diagnostic.png',dpi=150);plt.close(fig)
    global_table = pd.DataFrame(global_rows)
    fig,ax = plt.subplots(figsize=(8,5))
    global_table.query('epsilon==3').set_index('feature').mean_absolute_shap.sort_values().plot.barh(ax=ax)
    ax.set_xlabel('Mean |grouped SHAP|, probability units');ax.set_title(f'epsilon3: fixed random sample of {sample_size} test rows, seed20261128')
    fig.tight_layout();fig.savefig(evidence/'sample_global_shap_epsilon3.png',dpi=150);plt.close(fig)
    bundle = joblib.load(root/'inputs/private_epsilon_3.joblib')
    table = pd.read_csv(root/'analysis/epsilon_3/auditor_interventions.csv')
    examples = restoration_examples(table)
    ids = list(dict.fromkeys(e['sample_id'] for e in examples))
    reference,_,grouped = tree_shap(bundle['view'],bundle['noisy'].loc[ids])
    casebook = []
    for example in examples:
        sample = example['sample_id']
        records = table[table.sample_id == sample].to_dict(orient='records')
        sensitive = bundle['metadata']['sensitive_columns']
        casebook.append({**example,'conditions':records,
            'sensitive_original':bundle['original'].loc[sample,sensitive].to_dict(),
            'sensitive_noisy':bundle['noisy'].loc[sample,sensitive].to_dict(),
            'reference_probability':reference,'grouped_shap':grouped.loc[sample].to_dict()})
        exp = shap.Explanation(values=grouped.loc[sample].to_numpy(),base_values=reference,feature_names=list(grouped.columns))
        shap.plots.waterfall(exp,max_display=10,show=False)
        plt.gcf().set_size_inches(10,6)
        plt.title(example['purpose']+'; P(>50K), grouped encoded-space contributions')
        plt.tight_layout();plt.savefig(local/(example['purpose']+'_waterfall.png'),dpi=150);plt.close()
    write_json(local/'restoration_casebook.json',casebook)
    write_json(evidence/'diagnostic_provenance.json',{'source_commit':bundle['metadata']['team_commit'],
        'fitted_models_reused':True,'training_performed':False,'global_shap_sample_seed':20261128,
        'global_shap_sample_n_per_epsilon':sample_size,'interpretation':'approximate test-sample importance, not whole-population importance; separate from HC-error-only summaries',
        'local_examples':'effect-selected illustrations plus deterministic HC_FP/FN; all auditor records local-only'})
    print(pd.DataFrame(metrics).to_string(index=False));print('Saved',len(casebook),'local case illustrations')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--team-root',type=Path,default=Path('results/team_c54a412'))
    p.add_argument('--local',type=Path,default=Path('results/walkthrough_c54a412'))
    p.add_argument('--evidence',type=Path,default=Path('docs/explainability/evidence/walkthrough_c54a412'))
    a=p.parse_args();run(a.team_root,a.local,a.evidence)


if __name__=='__main__':main()
