# Adult Income Classification and Responsible AI

This project studies an end-to-end machine-learning pipeline using the UCI Adult dataset. The objective is to predict whether a person earns more than `$50K` per year and evaluate responsible-AI considerations, particularly model fairness.

## Q6/Q7

Open [the final Q6/Q7 notebook](Question06_07_Explainability.ipynb). Its default frozen-evidence mode displays the final results from public evidence without a dataset, fitted snapshots, private records or an LLM server. Install the recorded environment and use its Python kernel:

```sh
python -m pip install -r requirements-explainability.lock.txt
python -m explainability.final_walkthroughs --execute
```

See [execution and reproduction instructions](explainability/README.md) for Jupyter use, optional fitted-object analysis and upstream rebuilding. Frozen replay presents saved results; it is not end-to-end computational reproduction.

Q1/Q4 source edition `c54a412` is byte-identical to inspected main `c75989c`. Age is **≤37/>37**, using Q1's training median. Q5/Q8 do not feed Q6/Q7. At epsilon 3, 909 test errors include 115 high-confidence errors; restoring both sensitive inputs fixes none of those 115. Q7 prose has 9/22 automatic passes, 7/22 retained after coding-assistant factuality review and 15 labeled fallbacks. Separately, bounded fact selection passes 22/22 with deterministic wording. Independent human review remains pending.

## Current Project Scope

The baseline `ProjectNotebook.ipynb` implements:

- Exploratory data analysis and visualizations
- Missing and unknown-value handling
- Removal of redundant features
- Stratified train, validation, and test splitting
- Training-median binary Age representation
- One-hot encoding of categorical features
- Decision-tree classification
- Hyperparameter tuning with five-fold stratified cross-validation
- Evaluation using accuracy, F1-score, classification reports, and confusion matrices
- Fairness measurement for age and sex
- Demographic-parity mitigation with Fairlearn
- Comparison of the baseline and fairness-aware classifiers

`Question04_Privacy.ipynb` implements privacy. The `explainability/` modules and integrated Q6/Q7 notebook implement versioned analysis and local language interfaces.
The final Age threshold is 37. Q5/Q8 binary-age updates are present on main through 7de15c4.

The sustainability analysis is at the end of the main notebook. Questions 4, 5, and 8 have separate notebooks.

## Dataset

The project uses the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult).

Download `adult.data` from:

<https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data>

Place it in the repository root:

```text
adult-income-responsible-ai/
├── ProjectNotebook.ipynb
├── adult.data
├── README.md
├── requirements.txt
└── .gitignore
```

The dataset files are excluded from Git and must be downloaded separately.

## Methodology

The target variable is `income`, with the positive class defined as `>50K`.

The data is divided into:

- 64% training data
- 16% validation data
- 20% test data

The training-set median age, 37, defines exactly two groups: age ≤37 and age >37. Categorical variables are then one-hot encoded. The supervised threshold trial is exploratory and overwritten before fitting.

The classifier’s parameters are selected using five-fold stratified cross-validation, optimized for the positive-class F1-score. The validation set is used for fairness-model selection, while the test set is reserved for final evaluation.

Fairness is measured using demographic parity difference for:

- Age groups
- Sex
- Intersectional age-and-sex groups

Fairness mitigation is performed using Fairlearn’s `ExponentiatedGradient` algorithm with a demographic-parity constraint.

## Installation

Python 3.10 or later is recommended.

Create and activate a virtual environment from Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Notebook

Ensure that `adult.data` is in the repository root, then start Jupyter:

```bash
jupyter notebook ProjectNotebook.ipynb
```

To run all cells, first install the extra dependencies in the Question 2 section below. Then run the notebook from top to bottom.

### Question 2 — Sustainability

Run the earlier cells to prepare the tuned baseline and its dataset splits. The sustainability cells use CodeCarbon to average 100 fits and 100 prediction passes, then compute SCI per fit and per 1,000 predictions.

On Linux, set up and launch from the repository root:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-sustainability.txt
npm install --prefix .venv/impact-framework --cache .venv/npm-cache @grnsft/if
.venv/bin/jupyter notebook ProjectNotebook.ipynb
```

If the environment is already set up, run only the last command. In VS Code, select `.venv/bin/python` as the notebook kernel. A global Impact Framework installation on PATH also works.

The Impact Framework simulation writes its manifests to `sustainability-results/`. Check the grid and hardware assumptions in the notebook before taking measurements for the report.

## Dependencies

The main dependencies are:

- NumPy
- pandas
- Matplotlib
- seaborn
- scikit-learn
- Fairlearn
- Jupyter

## Project Status

Q1/Q3 classification and fairness, Q2 sustainability, Q4 privacy, Q5 private+fair, Q6/Q7 explainability and language, and Q8 exploration implementations are present. Q1/Q3/Q4 share the final binary Age contract. The published Q6/Q7 evidence records two earlier same-stack training runs; the integrated notebook supports fresh-kernel frozen replay and optional analysis of existing fitted objects.

Q3 saved fairness output differs from repeated local fits; Q3 does not supply the Q6/Q7 trees. Independent human language review remains pending. Q5/Q8 correctness is outside this contribution's validation. The required short group report must include the Q6/Q7 methods, results and limitations.
