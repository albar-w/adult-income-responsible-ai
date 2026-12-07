"""Read-only execution of original notebook cells; original file stays unchanged.

Run from repository root: python -m explainability.reproduce
Limits GridSearchCV parallel workers to two; parameter grid and folds unchanged.
"""
import json
from pathlib import Path
import warnings


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    notebook = json.loads(Path("ProjectNotebook.ipynb").read_text())
    namespace = {}
    output = Path("results/reproduction")
    output.mkdir(parents=True, exist_ok=True)
    if any('X_train["age"].median()' in ''.join(c['source']) for c in notebook['cells']):
        from .team_inputs import execute_baseline
        result=execute_baseline(output)
        for name in ['test_summary','fairness_results']:
            result[name].to_csv(output/f'{name}.csv')
        (output/'parameters.json').write_text(json.dumps({'best_params':result['best_params'],
            'selected_bound':result['best_bound'],'age_threshold':result['threshold'],
            'note':'Final binary-Age Q1/Q3, clean kernel; Q2 hardware measurement excluded; grid workers two'},indent=2)+'\n')
        print(result['test_summary'].to_string())
        return
    # Ignore display-only EDA and plots. Execute every modelling cell unchanged,
    # except resource-limited parallelism. Bare expressions are not displayed.
    for i in [0, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36, 39, 40, 41, 42, 43, 44]:
        print(f"Executing original cell {i}", flush=True)
        source = "".join(notebook["cells"][i]["source"]).replace("n_jobs=-1", "n_jobs=2")
        exec(compile(source, f"ProjectNotebook.ipynb:cell{i}", "exec"), namespace)
        plt.close("all")
    for name in ["test_summary", "fairness_results", "cv_results", "split_summary"]:
        namespace[name].to_csv(output / f"{name}.csv")
    (output / "parameters.json").write_text(json.dumps({
        "best_params": namespace["best_params"], "best_cv_f1": namespace["grid_search"].best_score_,
        "selected_bound": namespace["best_bound"], "n_jobs": 2,
        "age_thresholds": namespace["thresholds"],
        "note": "Original code; display-only cells omitted; grid workers capped at 2"}, indent=2))
    print(namespace["test_summary"].to_string())


if __name__ == "__main__":
    main()
