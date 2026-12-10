"""Extract real fitted objects from executed, disposable team notebook copies.

Instrumentation only snapshots runtime objects; it does not change training,
random draws, grid parameters, preprocessing or original notebook files.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from .analysis import ModelView, check_alignment


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature_mapping(encoder):
    """Use fitted transformer output slices, never split encoded column names."""
    names = list(encoder.get_feature_names_out())
    mapping = {}
    for name, transform, columns in encoder.transformers_:
        if isinstance(transform, str) and transform == "drop":
            continue
        columns = [encoder.feature_names_in_[c] if isinstance(c, (int, np.integer)) else c for c in columns]
        output_names = names[encoder.output_indices_[name]]
        if isinstance(transform, OneHotEncoder):
            if transform.drop is not None or transform.min_frequency is not None or transform.max_categories is not None:
                raise ValueError("This team adapter expects the notebooks' ungrouped, non-dropping OHE")
            groups = [c for c, values in zip(columns, transform.categories_) for _ in values]
        else:
            # Fitted passthrough may be a FunctionTransformer in newer sklearn.
            if len(output_names) != len(columns):
                raise ValueError("Adapt the mapping for this new feature transformer")
            groups = columns
        if len(groups) != len(output_names):
            raise ValueError("Transformed feature mapping size mismatch")
        mapping.update(zip(output_names, groups))
    if len(mapping) != len(names):
        raise ValueError("Transformed names must be unique and completely mapped")
    return mapping


def require_runtime(namespace, names, role):
    """Fail at the adapter boundary when upstream objects have been renamed."""
    missing = sorted(set(names)-set(namespace))
    if missing:
        raise ValueError(f'{role} extraction contract changed; missing runtime objects: {", ".join(missing)}. Update team_inputs.py with the teammate, verify the fitted pipeline and source commit, and use a new result directory. Do not substitute a development model.')


def execute_privacy(output):
    """Execute every original cell in an isolated kernel, exporting all four fits."""
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    source = Path("Question04_Privacy.ipynb")
    before = sha256(source)
    notebook = nbformat.read(source, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    init = nbformat.v4.new_code_cell("_captured_models = {}\n_captured_searches = {}\n_captured_features = {}")
    notebook.cells.insert(0, init)
    capture_hooks = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        if "private_model.fit(X.loc[fit_rows], fit_labels)" in cell.source:
            capture_hooks += 1
            cell.source += "\n_captured_models[epsilon] = private_model\n_captured_searches[epsilon] = private_search\n_captured_features[epsilon] = X.copy()\n"
        if "reports_by_epsilon[budget]" in cell.source and "search.fit" in cell.source:
            capture_hooks += 1
            tree = ast.parse(cell.source)
            loop = next(node for node in tree.body if isinstance(node, ast.For))
            loop.body.extend(ast.parse("_captured_models[budget] = model\n_captured_searches[budget] = search\n_captured_features[budget] = features.copy()").body)
            cell.source = ast.unparse(ast.fix_missing_locations(tree))
    if not capture_hooks:
        raise ValueError('No known Q4 fit-capture hook found. The upstream notebook interface changed; update execute_privacy in team_inputs.py with Jaycie before extracting models.')
    export_path = (output / "privacy_runtime.joblib").resolve()
    notebook.cells.append(nbformat.v4.new_code_cell(
        "import joblib\njoblib.dump({k: globals()[k] for k in ["
        "'adult','clean_features','clean_model','clean_search','X_train','X_val','X_test',"
        "'y_train','y_val','y_test','test_predictions','test_summary','true_counts',"
        "'reported_counts','estimated_counts','count_results','pairs','true_codes',"
        "'reported_pairs','reports_by_epsilon','age_edges','age_bands','p','q',"
        "'_captured_models','_captured_searches','_captured_features']}, " + repr(str(export_path)) + ")"))
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    client = NotebookClient(notebook, km=manager, timeout=600,
                            resources={"metadata": {"path": str(Path.cwd())}})
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.write(notebook, output / "Question04_Privacy.executed.ipynb")
    if sha256(source) != before:
        raise AssertionError("Original privacy notebook changed")
    return joblib.load(export_path)


def execute_baseline_legacy(output):
    """All baseline/fairness modelling cells, identical to first reproduction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import warnings
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    original = Path("ProjectNotebook.ipynb")
    before = sha256(original)
    notebook = json.loads(original.read_text())
    namespace = {}
    for i in [0, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36, 39, 40, 41, 42, 43, 44]:
        if i >= len(notebook['cells']):
            raise ValueError('Baseline cell layout changed; update execute_baseline in team_inputs.py with Albar before extraction')
        print(f"Baseline original modelling cell {i}", flush=True)
        code = "".join(notebook["cells"][i]["source"]).replace("n_jobs=-1", "n_jobs=2")
        exec(compile(code, f"ProjectNotebook.ipynb:cell{i}", "exec"), namespace)
        plt.close("all")
    require_runtime(namespace,['add_age_bin','adult','final_model','encoder','y_test','X_train','X_val','X_test',
        'fair_model','fair_test_binary','test_summary','fairness_results','best_params','best_bound','bins','grid_search','age_tree'],'Baseline')
    raw_test = namespace["add_age_bin"](namespace["adult"].drop(columns="income").loc[namespace["y_test"].index])
    # No notebook-defined functions serialized: only fitted objects and data.
    result = {k: namespace[k] for k in ["final_model", "encoder", "y_test", "X_train", "X_val", "X_test",
              "fair_model", "fair_test_binary", "test_summary", "fairness_results", "best_params", "best_bound", "bins"]}
    result["raw_test"] = raw_test
    result["best_cv_f1"] = namespace["grid_search"].best_score_
    result["age_tree"] = namespace["age_tree"]
    joblib.dump(result, output / "baseline_runtime.joblib")
    if sha256(original) != before:
        raise AssertionError("Original baseline notebook changed")
    return result


def execute_baseline(output):
    """Fresh kernel: every Q1/Q3 code cell, including EDA and both Age trials.

    Q2 power measurements require the owner's hardware and are outside Q6/Q7.
    Only GridSearchCV worker count changes; no model/search/RNG changes.
    """
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    source = Path("ProjectNotebook.ipynb")
    if 'X_train["age"].median()' not in source.read_text().replace('\\"', '"'):
        return execute_baseline_legacy(output)
    before = sha256(source)
    book = nbformat.read(source, as_version=4)
    stop = next(i for i,c in enumerate(book.cells) if c.cell_type == 'code' and 'from codecarbon import' in c.source)
    book.cells = book.cells[:stop]
    for cell in book.cells:
        if cell.cell_type == 'code':
            cell.outputs, cell.execution_count = [], None
            cell.source = cell.source.replace('n_jobs=-1', 'n_jobs=2')
    export = (output/'baseline_runtime.joblib').resolve()
    book.cells.append(nbformat.v4.new_code_cell("""import joblib
raw_test = adult.drop(columns='income').loc[y_test.index].copy()
raw_test['age_bin'] = pd.cut(raw_test.pop('age'), bins)
joblib.dump({k:globals()[k] for k in ['final_model','encoder','y_train','y_val','y_test',
'X_train','X_val','X_test','fair_model','fair_test_binary','test_summary','fairness_results',
'best_params','best_bound','bins','threshold','raw_test','baseline_test_pred']}, """+repr(str(export))+')'))
    manager = KernelManager(kernel_name='python3')
    manager.kernel_spec.argv = [sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    try:
        NotebookClient(book,km=manager,timeout=1200,resources={'metadata':{'path':str(Path.cwd())}}).execute()
    finally:
        if manager.has_kernel: manager.shutdown_kernel(now=True)
    nbformat.write(book, output/'ProjectNotebook.Q1_Q3.executed.ipynb')
    assert sha256(source) == before
    return joblib.load(export)


def build_bundles(privacy, baseline, output, source_commit=None):
    """Prove identity/order using source IDs, labels, source features and bins."""
    source_hash = sha256("adult.data")
    ids = privacy["y_test"].index
    source = pd.read_csv("adult.data", names=["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
        "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"], skipinitialspace=True).replace("?", "Unknown")
    for split in ["train", "val", "test"]:
        if not privacy[f"X_{split}"].index.equals(baseline[f"X_{split}"].index):
            raise ValueError(f"The notebooks' {split} row IDs differ")
    pd.testing.assert_series_equal(privacy["y_test"], baseline["y_test"])
    pd.testing.assert_series_equal(privacy["y_test"], source.loc[ids, "income"])
    clean = privacy["clean_features"].loc[ids]
    expected = source.drop(columns=["fnlwgt", "education", "age", "income"]).loc[ids]
    pd.testing.assert_frame_equal(clean.drop(columns="age_band"), expected)
    reconstructed = pd.cut(source.loc[ids, "age"], bins=privacy["age_edges"], labels=privacy["age_bands"], right=len(privacy["age_bands"]) == 2)
    np.testing.assert_array_equal(clean.age_band.astype(str), reconstructed.astype(str))
    baseline_input = baseline["raw_test"]
    pd.testing.assert_frame_equal(baseline_input.drop(columns="age_bin"), expected)
    np.testing.assert_array_equal(baseline_input.age_bin,
        pd.cut(source.loc[ids, "age"], bins=baseline["bins"], include_lowest=True))
    if len(privacy['age_bands']) == 2:
        if privacy['age_edges'] != [-np.inf,37,np.inf] or baseline['bins'] != [-np.inf,37,np.inf]:
            raise ValueError('Final Age contract is <=37/>37')
        median = float(source.loc[privacy['X_train'].index,'age'].median())
        assert median == 37 and baseline['threshold'] == median
        np.testing.assert_array_equal(clean.age_band.eq('>37'), baseline_input.age_bin.map(lambda x:x.left == 37).astype(bool))
        for split in ['train','val','test']:
            pd.testing.assert_series_equal(privacy[f'y_{split}'],baseline[f'y_{split}'])
        splits = [set(privacy[f'X_{s}'].index) for s in ['train','val','test']]
        assert not (splits[0]&splits[1] or splits[0]&splits[2] or splits[1]&splits[2])
        assert set.union(*splits) == set(source.index)
    commit = source_commit or "origin/main"
    if subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], capture_output=True).returncode == 0:
        commit = subprocess.check_output(["git", "rev-parse", commit], text=True).strip()
    git_available = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], capture_output=True).returncode == 0
    if git_available:
        for name in ["ProjectNotebook.ipynb", "Question04_Privacy.ipynb"]:
            remote_blob = subprocess.check_output(["git", "show", f"{commit}:{name}"])
            if hashlib.sha256(remote_blob).hexdigest() != sha256(name):
                raise ValueError("Local notebook does not match the recorded source commit; synchronize or record a new source ref")
    common = {"team_commit": commit, "dataset_sha256": source_hash,
        "privacy_notebook_sha256": sha256("Question04_Privacy.ipynb"),
        "baseline_notebook_sha256": sha256("ProjectNotebook.ipynb"),
        "status": "final binary Age <=37/>37" if len(privacy["age_bands"]) == 2 else "historical provisional multi-band Age",
        "source_verification": "git blobs plus notebook hashes" if git_available else "declared source commit; notebook hashes recorded; no git object verification",
        "sample_id": "zero-based source adult.data row index",
        "split_seed": 42, "split_sizes": [len(privacy[f"X_{s}"]) for s in ["train", "val", "test"]],
        "ordered_split_sha256": {s: hashlib.sha256(np.asarray(privacy[f"X_{s}"].index,dtype="<i8").tobytes()).hexdigest() for s in ["train","val","test"]},
        "test_id_order_sha256": hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()}
    if set(privacy["_captured_models"]) != set(privacy["reports_by_epsilon"]):
        raise ValueError("Some privatized configurations lack a captured fitted model; inspect notebook extraction hooks")
    joint_categories = len(privacy["pairs"])
    for epsilon, pipeline in sorted(privacy["_captured_models"].items()):
        pre, model = pipeline.named_steps["encode"], pipeline.named_steps["tree"]
        noisy = privacy["_captured_features"][epsilon].loc[ids]
        check_alignment(noisy, clean, privacy["y_test"], ("age_band", "sex"))
        view = ModelView(model, pre, ">50K", feature_mapping(pre))
        np.testing.assert_array_equal(view.predict(noisy).prediction, pipeline.predict(noisy))
        reports = privacy["reports_by_epsilon"][epsilon].iloc[ids]
        np.testing.assert_array_equal(noisy[["age_band", "sex"]].astype(str), reports.astype(str))
        metadata = dict(common, provenance=f"Team {commit[:7]} / epsilon {epsilon}; {len(privacy['age_bands'])} Age categories", model_role="private",
            sensitive_columns=["age_band", "sex"], epsilon_total=epsilon,
            mechanism=f"{joint_categories}-category joint-pair generalized randomized response; one epsilon for pair",
            joint_categories=joint_categories,
            p=float(np.exp(epsilon)/(np.exp(epsilon)+joint_categories-1)), q=float(1/(np.exp(epsilon)+joint_categories-1)),
            rng_seed=42, rng_draw_order=list(privacy["reports_by_epsilon"]),
            age_definition={"edges": ["-inf" if x == -np.inf else "inf" if x == np.inf else x for x in privacy["age_edges"]], "right": len(privacy["age_bands"]) == 2, "bands": privacy["age_bands"]},
            search_best_params=privacy["_captured_searches"][epsilon].best_params_,
            search_cv_f1=float(privacy["_captured_searches"][epsilon].best_score_), model_params=model.get_params())
        joblib.dump({"view": view, "noisy": noisy, "original": clean, "labels": privacy["y_test"], "metadata": metadata},
                    output / f"private_epsilon_{epsilon}.joblib")
    pre = baseline["encoder"]
    baseline_bundle = {"view": ModelView(baseline["final_model"], pre, ">50K", feature_mapping(pre)),
        "original": baseline_input, "labels": baseline["y_test"],
        "metadata": dict(common, provenance=f"Team {commit[:7]} / Q1 final baseline", model_role="baseline",
                         sensitive_columns=["age_bin", "sex"], best_params=baseline["best_params"])}
    np.testing.assert_array_equal(baseline_bundle["view"].predict(baseline_input).prediction,
                                  baseline["final_model"].predict(baseline["X_test"]))
    joblib.dump(baseline_bundle, output / "baseline.joblib")
    (output / "alignment.json").write_text(json.dumps(dict(common, verified={
        "train_val_test_order": True, "source_labels": True, "n_test_ids": len(ids),
        "unchanged_non_sensitive_source_features": True, "both_age_encodings_from_source": True,
        "all_private_reports_by_source_id": True, "pipeline_adapter_predictions": True}), indent=2)+"\n")
    for key in ["test_summary", "count_results", "true_counts", "reported_counts", "estimated_counts"]:
        privacy[key].to_csv(output / f"privacy_{key}.csv")
    baseline["test_summary"].to_csv(output / "baseline_fairness_test_summary.csv")
    baseline["fairness_results"].to_csv(output / "baseline_fairness_validation.csv")
    print("All original/private/baseline splits, source rows and adapter predictions verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/team_c54a412/inputs"))
    parser.add_argument("--reuse-executed", action="store_true", help="Rebuild adapters from trusted local runtime snapshots")
    parser.add_argument("--source-commit", help="Source tree ref; required for a source-only export without git")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {name: sha256(name) for name in ["adult.data", "ProjectNotebook.ipynb", "Question04_Privacy.ipynb"]}
    manifest_path = args.output / "execution_manifest.json"
    if args.reuse_executed:
        if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Missing or stale execution manifest; execute notebooks again before reusing fitted snapshots")
        privacy = joblib.load(args.output / "privacy_runtime.joblib")
        baseline = joblib.load(args.output / "baseline_runtime.joblib")
    else:
        privacy = execute_privacy(args.output)
        print("Privacy notebook complete; reproducing official baseline/fairness", flush=True)
        baseline = execute_baseline(args.output)
        manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    build_bundles(privacy, baseline, args.output, args.source_commit)


if __name__ == "__main__":
    main()
