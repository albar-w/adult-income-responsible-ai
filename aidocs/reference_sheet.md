# UCI Adult Dataset — Reference Sheet

## Overview
- **Source file:** `adult.data` (not tracked in Git; load with `skipinitialspace=True`)
- **Shape:** `32,561` rows × `15` columns (`14` features + `1` target)
- **Task:** Binary classification — predict `income` (`<=50K` vs. `>50K`)
- **Target balance:**
  - `<=50K`: `24,720` (`75.92%`)
  - `>50K`: `7,841` (`24.08%`)
- **Missing values:** `0` pandas `NaN`s; missing entries are encoded as `"?"` strings in raw CSV (mapped to `"Unknown"` in project notebooks)

---

## Schema & Numeric Summary

### Numeric Columns (`int64`)

| Column | Min | 25% | Median (50%) | Mean | 75% | Max | Std | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `age` | 17 | 28 | 37 | 38.58 | 48 | 90 | 13.64 | Sensitive attribute; discretized into 8 bins in notebooks |
| `fnlwgt` | 12,285 | 117,827 | 178,356 | 189,778.37 | 237,051 | 1,484,705 | 105,549.98 | Census sampling weight; dropped in preprocessing |
| `education-num` | 1 | 9 | 10 | 10.08 | 12 | 16 | 2.57 | Ordinal encoding of `education` |
| `capital-gain` | 0 | 0 | 0 | 1,077.65 | 0 | 99,999 | 7,385.29 | Zero-inflated (>75% are 0); top-coded at `99,999` |
| `capital-loss` | 0 | 0 | 0 | 87.30 | 0 | 4,356 | 402.96 | Zero-inflated (>75% are 0) |
| `hours-per-week` | 1 | 40 | 40 | 40.44 | 45 | 99 | 12.35 | Centered at 40; capped at `99` |

### Categorical & Target Columns (`str`)

| Column | Role | Notes |
| :--- | :--- | :--- |
| `workclass` | Feature | Employment sector; contains `"?"` |
| `education` | Feature | Text level (e.g., `Bachelors`, `HS-grad`, `11th`); redundant with `education-num`, dropped in preprocessing |
| `marital-status` | Feature | Civil status (e.g., `Never-married`, `Married-civ-spouse`, `Divorced`) |
| `occupation` | Feature | Job category (e.g., `Adm-clerical`, `Exec-managerial`, `Handlers-cleaners`, `Prof-specialty`); contains `"?"` |
| `relationship` | Feature | Household role (e.g., `Husband`, `Wife`, `Not-in-family`); strong proxy for `sex` |
| `race` | Feature | Racial category (e.g., `White`, `Black`) |
| `sex` | Sensitive feature | Binary: `Female` (`10,771`, `33.08%`), `Male` (`21,790`, `66.92%`) |
| `native-country` | Feature | Country of origin (e.g., `United-States`); contains `"?"` |
| `income` | Target | `<=50K` (`0`) or `>50K` (`1`) |

---

## Sensitive Group Cross-Tabulation (`Age × Sex`, Full Dataset)

Using the fixed `age_band` definition from `Question04_Privacy.ipynb`:

| Age Band | Female | Male | Total | Share of Dataset |
| :--- | ---: | ---: | ---: | ---: |
| `<25` | 2,508 | 3,062 | 5,570 | 17.11% |
| `25–29` | 1,478 | 2,663 | 4,141 | 12.72% |
| `30–34` | 1,322 | 3,016 | 4,338 | 13.32% |
| `35–39` | 1,254 | 3,021 | 4,275 | 13.13% |
| `40–49` | 2,161 | 5,014 | 7,175 | 22.04% |
| `50–59` | 1,227 | 3,191 | 4,418 | 13.57% |
| `60–69` | 612 | 1,403 | 2,015 | 6.19% |
| `70+` | 209 | 420 | 629 | 1.93% |
| **Total** | **10,771** | **21,790** | **32,561** | **100.00%** |

---

## Project Preprocessing & Split Conventions

- **Dropped columns:** `fnlwgt` (sampling weight, not a personal attribute), `education` (redundant with `education-num`)
- **Missing handling:** `"?"` replaced with `"Unknown"`
- **Stratified split (`random_state=42`, stratified on `income`):**
  - `Train`: `20,838` rows (`64.00%`, `>50K` rate `0.240810` — `5,018` positive / `15,820` negative)
  - `Validation`: `5,210` rows (`16.00%`, `>50K` rate `0.240883` — `1,255` positive / `3,955` negative)
  - `Test`: `6,513` rows (`20.00%`, `>50K` rate `0.240749` — `1,568` positive / `4,945` negative)
- **Age discretizations used in repo:**
  - `ProjectNotebook.ipynb` (`age_bin`): 8 tree-learned bins on `X_train` (`thresholds = [20.5, 23.5, 26.5, 28.5, 30.5, 35.5, 61.5]`)
  - `Question04_Privacy.ipynb` (`age_band`): 8 fixed bands (`<25`, `25–29`, `30–34`, `35–39`, `40–49`, `50–59`, `60–69`, `70+`)

---

## Key Dataset Quirks for Responsible AI
- **Class imbalance:** `75.92%` `<=50K` vs. `24.08%` `>50K` (accuracy alone is misleading; use positive-class F1).
- **Gender skew:** Dataset is `66.92%` `Male` and `33.08%` `Female`.
- **Proxy attributes:** `relationship` (`Husband`/`Wife`) and `marital-status` strongly encode `sex` even if `sex` is removed or perturbed.
- **Zero-inflation & top-coding:** `capital-gain` and `capital-loss` are `0` for >75% of rows; `capital-gain` caps at `99,999`, `hours-per-week` at `99`, `age` at `90`.
- **Non-random missingness:** `"?"` occurs in `workclass`, `occupation`, and `native-country`, not uniformly across subgroups.
