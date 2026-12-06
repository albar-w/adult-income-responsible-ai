# Adult Income Classification and Responsible AI

This project studies an end-to-end machine-learning pipeline using the UCI Adult dataset. The objective is to predict whether a person earns more than `$50K` per year and evaluate responsible-AI considerations, particularly model fairness.

## Read the Q6/Q7 results online

For installation, independent reproduction and rerunning after team changes, start
with the [Q6/Q7 team handover](docs/explainability/TEAM_HANDOVER.md).

These separate executed review editions include saved tables, plots and limited
explanation excerpts. They can be read on GitHub without installing dependencies,
retraining models or starting LM Studio:

1. [Project, privacy and Age comparison](notebooks/review/01_Project_and_Age_executed.ipynb)
2. [Exercise 6 results and seven SHAP illustrations](notebooks/review/02_Exercise6_Results_executed.ipynb)
3. [Exercise 7 actual Gemma answers and validation examples](notebooks/review/03_Exercise7_Language_executed.ipynb)

The evidence is pinned to upstream `57c0b28`. Review copies retain aggregate
outputs and explicitly limited excerpts; complete source-row records, sensitive
input values, raw LLM logs and fitted models remain local. Redaction is not
anonymization or a formal privacy guarantee. [Disclosure and regeneration policy](notebooks/review/README.md).

For reproduction, use the **output-free** notebooks in [notebooks/](notebooks/)
and the [VS Code review guide](docs/explainability/REVIEW_GUIDE.md).

## Current Project Scope

The baseline `ProjectNotebook.ipynb` implements:

- Exploratory data analysis and visualizations
- Missing and unknown-value handling
- Removal of redundant features
- Stratified train, validation, and test splitting
- Training-only age binning
- One-hot encoding of categorical features
- Decision-tree classification
- Hyperparameter tuning with five-fold stratified cross-validation
- Evaluation using accuracy, F1-score, classification reports, and confusion matrices
- Fairness measurement for age and sex
- Demographic-parity mitigation with Fairlearn
- Comparison of the baseline and fairness-aware classifiers

`Question04_Privacy.ipynb` implements privacy. The `explainability/` module and
walkthroughs implement versioned Q6/Q7 analysis and local language interfaces.
Sustainability, private+fair integration and final shared-Age decisions remain pending.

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

A decision tree learns the age-bin boundaries using only the training set. Categorical variables are then one-hot encoded.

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

This repository is a work in progress.

Implemented (current results remain subject to final team review):

- Classification pipeline
- Cross-validation and parameter tuning
- Baseline fairness assessment
- Fairness-aware classifier
- Local differential privacy and private classifier (Q4)
- Explainability and natural-language interface (Q6/Q7), with online review copies

Not yet completed:

- Sustainability analysis
- Private and fair classifier
- Final shared Age definition and any resulting coordinated refits
- Exact resolution of the stored-versus-reproduced Q3 fairness discrepancy
- Independent human review of Q7 and final submission coordination
- Free exploration

- Sustainability experiment in the main notebook

Not yet completed:

- Explainability analysis
- Natural-language explanation interface
