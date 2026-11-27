# Adult Income Classification and Responsible AI

This project studies an end-to-end machine-learning pipeline using the UCI Adult dataset. The objective is to predict whether a person earns more than `$50K` per year and evaluate responsible-AI considerations, particularly model fairness.

## Current Project Scope

The notebook currently implements:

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

The sustainability, privacy, privacy-and-fairness, explainability, and LLM-interface sections of the assignment have not yet been implemented.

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

Run the notebook cells from top to bottom.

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

Completed:

- Classification pipeline
- Cross-validation and parameter tuning
- Baseline fairness assessment
- Fairness-aware classifier

Not yet completed:

- Sustainability analysis
- Local differential privacy
- Private classifier
- Private and fair classifier
- Explainability analysis
- Natural-language explanation interface
- Free exploration