I'd build one dedicated notebook called `Question08_Free_Exploration.ipynb`.

I suggest making it a fairly comprehensive investigation rather than a short notebook with a handful of charts. We can run all the worthwhile standard experiments, inspect the results, and then decide which findings deserve space in the final report.

I'd include **six main investigations**, plus some supporting analyses. I'd exclude the sustainability comparison for now because Question 2 already covers it, and I wouldn't repeat the general fairness trade-off analysis from Question 3.

# **1. Notebook overview**

## **Question 08: Free Exploration**

UCI Adult Dataset · Responsible AI investigation

1. **Setup and dataset validation**

   Load the dataset, verify preprocessing and reproduce the project split.
2. **Proxy attribute reconstruction**

   Investigate whether Sex and Age can be inferred from other features.
3. **Missing data and representation bias**

   Investigate whether missing information is associated with particular groups.
4. **Fairness beyond Age and Sex**

   Evaluate the classifiers across Race and Native Country.
5. **Sampling weights and population representation**

   Compare ordinary statistics with statistics weighted by `fnlwgt`.
6. **Data quality and dataset artifacts**

   Investigate duplicates, top-coding, unusual values and redundant features.
7. **Privacy and re-identification risk**

   Investigate how identifiable individuals are using combinations of other attributes.
8. **Overall findings**

   Summarize the most interesting discoveries and their implications.

Let's go through exactly what each section should contain.

# **2. Section 00: Setup and dataset validation**

The first section establishes a consistent foundation for all experiments.

### **2.1 Load the dataset**

Use the original `adult.data` file and the same column names and preprocessing conventions as your group's other notebooks.

```
columns = [    "age", "workclass", "fnlwgt", "education",    "education-num", "marital-status", "occupation",    "relationship", "race", "sex", "capital-gain",    "capital-loss", "hours-per-week", "native-country",    "income"]df = pd.read_csv(    "adult.data",    names=columns,    skipinitialspace=True)
```

Create a copy of the raw data before preprocessing so that you can investigate the original missing values.

```
df_raw = df.copy()df = df.replace("?", "Unknown")df["income_binary"] = (    df["income"] == ">50K").astype(int)
```

### **2.2 Create the fixed age groups**

Use exactly the same age bands as your group's privacy notebook.

```
age_bins = [0, 24, 29, 34, 39, 49, 59, 69, 100]age_labels = [    "<25", "25-29", "30-34", "35-39",    "40-49", "50-59", "60-69", "70+"]df["age_band"] = pd.cut(    df["age"],    bins=age_bins,    labels=age_labels)
```

### **2.3 Validate the dataset**

Check:

- Number of rows and columns.
- Number of missing values.
- Income distribution.
- Sex distribution.
- Race distribution.
- Age-band distribution.
- Number of unique values per categorical column.

Make sure you reproduce the expected 32,561 rows and the previously documented class distribution.

### **2.4 Reproduce the project split**

Use the exact split indices from the group's main classification notebook if possible.

This matters because some of our later experiments involve training classifiers and comparing their performance.

We should not accidentally create different train/test populations and then compare results as though they came from the same experiment.

**Important distinction:** Descriptive analysis can use the entire dataset. Experiments involving predictive models should use training data for fitting and held-out test data for evaluation.

# **3. Section 01: Proxy attribute reconstruction**

Must include

**Research question:** Can we predict sensitive attributes such as Sex and Age without having access to those attributes?

This will have two experiments.

### **3.1 Experiment A: Predict Sex using other attributes**

Train three models with increasingly informative inputs.

| Model   | Input features                                      |
| ------- | --------------------------------------------------- |
| Model 1 | `relationship`                                      |
| Model 2 | `relationship`, `marital-status`                    |
| Model 3 | All other available features except `sex` and `age` |

For Model 3, I'd also exclude `income` initially. This avoids using the prediction target as additional information in the reconstruction experiment.

For each model:

1. One-hot encode categorical columns.
2. Train a Logistic Regression classifier.
3. Evaluate on the test set.
4. Compare predicted Sex with actual Sex.

Report:

- Accuracy
- Balanced accuracy
- Precision and recall
- F1-score
- Confusion matrix

Balanced accuracy is particularly important because your dataset contains substantially more men than women.

### **3.2 Experiment B: Predict Age groups**

Repeat the same idea, but predict `age_band` instead.

For example:

| Model   | Input features                      |
| ------- | ----------------------------------- |
| Model 1 | `marital-status`                    |
| Model 2 | `marital-status`, `relationship`    |
| Model 3 | All features except `age` and `sex` |

This time, use a multiclass classifier.

Report:

- Accuracy
- Balanced accuracy
- Macro F1-score
- Confusion matrix

Macro F1 is useful because it gives each age group equal importance when calculating the average, rather than allowing large age groups to dominate.

### **3.3 Additional analysis: Which attributes reveal Sex?**

Calculate cross-tabulations:

```
pd.crosstab(df["relationship"], df["sex"])pd.crosstab(df["marital-status"], df["sex"])
```

You can also visualize these relationships using normalized heatmaps.

This helps explain *why* the classifier can reconstruct Sex.

### **Expected output**

- Table comparing the three reconstruction models.
- Confusion matrices.
- Two heatmaps showing the association between Sex and the proxy attributes.

### **What you want to discover**

Does removing Age and Sex from a dataset actually prevent someone from learning information about those attributes?

This is your first major privacy-related investigation.

# **4. Section 02: Missing data and representation bias**

Must include

**Research question:** Are missing values distributed evenly across the population, or are certain groups more likely to have incomplete information?

### **4.1 Investigate missing values**

Start by examining the three affected columns:

- `workclass`
- `occupation`
- `native-country`

Calculate:

- Total missing entries.
- Missing percentage per column.
- Number of rows with at least one missing attribute.
- Number of rows with multiple missing attributes.

Use `df_raw` here because it retains the original `"?"` values.

### **4.2 Investigate missingness patterns**

Check whether missing values occur together.

For example:

- How many people have both unknown workclass and occupation?
- How many have unknown occupation but known workclass?
- How many have all three attributes unknown?

Create a table of missing-value combinations.

This might reveal that missing information in occupation and workclass is related rather than independent.

### **4.3 Compare missingness across demographic groups**

Calculate missing-value percentages across:

- Sex
- Race
- Age bands
- Income

For example:

| Group    | Unknown occupation (%) |
| -------- | ---------------------- |
| Female   | ?                      |
| Male     | ?                      |
| White    | ?                      |
| Black    | ?                      |
| Under 25 | ?                      |
| 25–29    | ?                      |

Use heatmaps to visualize the results.

I'd also calculate the proportion of individuals earning above $50K among people with known versus unknown occupation.

### **4.4 Experiment: Does removing missing records change model performance?**

This is an especially useful addition.

Train two otherwise identical classifiers:

**Classifier A:**

- Keep all records.
- Represent missing values as `"Unknown"`.

**Classifier B:**

- Remove records with missing values.
- Train using the remaining records.

Compare:

- Number of training records.
- Accuracy.
- F1-score.
- Demographic parity difference for Sex.
- Demographic parity difference for Age.

There is one important implementation detail: evaluate both classifiers on the same complete-case test population when comparing them. This avoids confusing changes in evaluation population with changes in model performance.

### **Expected output**

- Missingness summary table.
- Missingness by demographic group heatmap.
- Missing-value co-occurrence table.
- Comparison of the two classifiers.

### **What you want to discover**

Does treating missing information as just another category hide important patterns in the data?

And does removing incomplete records change who is represented in the model?

# **5. Section 03: Fairness beyond Age and Sex**

Must include

**Research question:** Is the classifier fair across Race and Native Country, even though the group's fairness mitigation only considers Age and Sex?

This is an audit of the models your teammates have already developed.

### **5.1 Investigate actual income differences**

First, examine the actual distribution of income across racial groups.

Calculate:

\\[ \text{High-income rate} = \frac{\text{Number earning >50K}}{\text{Total people in group}} \\]

For example:

```
race_income = (    df.groupby("race")["income_binary"]      .mean() * 100)print(race_income)
```

Create a similar analysis for native country.

For native country, I'd initially show the most common countries individually and also compare:

- United States
- Other countries combined

The combined category is useful for an initial overview, but it groups very different populations together, so don't interpret it as a meaningful single demographic group.

### **5.2 Evaluate the existing classifiers**

Obtain predictions from your teammates for:

1. Original classifier.
2. Fair classifier.
3. Private classifier.
4. Private + fair classifier.

Evaluate each classifier using actual Race values.

Calculate two fairness metrics:

**Demographic parity difference**

Difference between the highest and lowest positive prediction rates across groups:

\\[ DPD = \max_g P(\hat Y=1|g) -\min_g P(\hat Y=1|g) \\]

A value closer to zero means more similar positive prediction rates.

**Equalized odds difference**

Compare the false positive rates and true positive rates across groups.

In simple terms, you want to know whether the model makes similar mistakes for different racial groups.

You can use the `fairlearn` library to calculate these metrics.

### **5.3 Investigate intersectional groups**

Now go one step further.

Instead of looking at Race independently, investigate combinations:

- Race × Sex
- Race × Age
- Race × Sex × Age

For example, compare the model's positive prediction rate for:

- White men aged 30–39.
- White women aged 30–39.
- Black men aged 30–39.
- Black women aged 30–39.

This can reveal differences hidden by looking at each attribute separately.

Be careful with small groups. Always display group sizes, and avoid drawing strong conclusions from groups with very few observations.

### **Expected output**

- Actual income rates by race.
- Predicted positive rates by race.
- Fairness metric comparison across all four classifiers.
- Intersectional group analysis.

### **What you want to discover**

Does mitigating discrimination based on Age and Sex automatically make the classifier fair across Race?

This is a very good question to raise in a responsible AI project.

# **6. Section 04: Sampling weights and population representation**

Worth including

**Research question:** Does the demographic distribution of our dataset accurately reflect the population it represents?

This section investigates `fnlwgt`, which your group removed during preprocessing.

We aren't suggesting you put it back into the ML model. We're investigating its statistical purpose.

### **6.1 Compare weighted and unweighted distributions**

Calculate the ordinary percentage of each racial group:

\\[ P(g) = \frac{\text{Number of records in group }g}{N} \\]

Then calculate the weighted percentage:

\\[ P_w(g) = \frac{\sum\_{i \in g} fnlwgt_i} {\sum\_{i=1}^{N} fnlwgt_i} \\]

Do this for:

- Sex
- Race
- Age bands
- Income

For example, your results might look like this:

| Group  | Unweighted % | Weighted % |
| ------ | ------------ | ---------- |
| Male   | ?            | ?          |
| Female | ?            | ?          |
| White  | ?            | ?          |
| Black  | ?            | ?          |
| >50K   | ?            | ?          |

The point is to see whether accounting for sampling weights changes the distribution.

### **6.2 Compare income rates using weights**

This is arguably more interesting than demographic proportions.

For example, calculate the percentage earning above $50K among men and women using both methods.

Unweighted:

\\[ P(>50K|g) = \frac{\text{High-income records in group}} {\text{Records in group}} \\]

Weighted:

\\[ P_w(>50K|g) = \frac{\sum\_{i \in g, Y_i=1} fnlwgt_i} {\sum\_{i \in g} fnlwgt_i} \\]

Compare the two results.

Do the observed gender income differences change when accounting for sampling weights?

### **6.3 Optional: Weighted fairness evaluation**

If time permits, evaluate the original classifier's demographic parity using both ordinary and weighted positive prediction rates.

This helps answer whether the apparent fairness of a classifier changes depending on how the population is represented.

You can calculate weighted group selection rates using simple Pandas operations.

I wouldn't make weighted fairness metrics the main objective, though. The original survey design and weight interpretation matter when making population-level claims.

### **Expected output**

- Weighted versus unweighted demographic distributions.
- Weighted versus unweighted income rates.
- Optional comparison of weighted and unweighted fairness measurements.

### **What you want to discover**

Can we reach different conclusions about income inequality and fairness depending on whether we treat every dataset row equally?

# **7. Section 05: Data quality and dataset artifacts**

Must include

**Research question:** Are there unusual properties in the dataset that could affect model training, evaluation or interpretation?

This section contains four experiments.

### **5.1 Duplicate records**

Check how many records are duplicated.

Perform two checks:

**Check A: Exact duplicates**

All 15 columns must match.

```
df.duplicated().sum()
```

**Check B: Duplicates excluding&#x20;**`fnlwgt`

All other columns match, but the sampling weight may differ.

```
df.drop(columns=["fnlwgt"]).duplicated().sum()
```

Then investigate whether duplicates are distributed across training and testing sets.

For this, use the actual split indices from the project notebook.

If identical records appear in both sets, investigate whether the test results might be overly optimistic.

Don't automatically assume they represent the same individual.

### **5.2 Investigate top-coded values**

Your dataset has three particularly interesting maximum values:

| Feature          | Maximum | Concern                      |
| ---------------- | ------- | ---------------------------- |
| `capital-gain`   | 99,999  | Top-coded                    |
| `hours-per-week` | 99      | Unusually high working hours |
| `age`            | 90      | Upper age cap                |

For each feature:

1. Count how many records have the maximum value.
2. Calculate what percentage of the dataset they represent.
3. Examine their income distribution.
4. Examine their distribution across Sex and Race.

For example:

```
top_gain = df[df["capital-gain"] == 99999]print(len(top_gain))print(top_gain["income"].value_counts(normalize=True))print(top_gain["sex"].value_counts(normalize=True))
```

An interesting question is whether individuals with the maximum capital gains are disproportionately classified as high-income.

### **5.3 Check redundant education columns**

Your dataset contains both `education` and `education-num`.

Check whether each text category maps to exactly one numerical value.

```
df.groupby("education")["education-num"].nunique()
```

Also check the reverse mapping.

If the relationship is one-to-one, these columns carry essentially the same information.

Your group already drops `education` during preprocessing, but this experiment provides a reason for that decision.

### **5.4 Investigate dependence on capital gains**

This is particularly worth doing because `capital-gain` and `capital-loss` have extremely zero-inflated distributions.

Train three versions of the original classifier:

| Model   | Features                                 |
| ------- | ---------------------------------------- |
| Model A | All original features                    |
| Model B | Remove `capital-gain`                    |
| Model C | Remove `capital-gain` and `capital-loss` |

Keep the training/test split and model configuration identical.

Compare:

- Accuracy
- F1
- Precision
- Recall
- Feature importance

Also calculate how the baseline model performs specifically on people with zero capital gains versus people with nonzero capital gains.

This could reveal how much the model relies on these financial indicators.

### **Expected output**

- Duplicate-record summary.
- Top-coded values summary.
- Education-column mapping check.
- Three-model performance comparison.
- Feature importance visualization.

### **What you want to discover**

Is the model learning general socioeconomic relationships, or is it relying disproportionately on a few unusual features?

# **8. Section 06: Privacy and re-identification risk**

Must include

**Research question:** Even after removing sensitive attributes, how easily can individuals be distinguished using their remaining characteristics?

This is your k-anonymity experiment.

### **6.1 Define quasi-identifiers**

Select the following features:

```
qids = [    "race",    "native-country",    "marital-status",    "occupation",    "education-num",    "hours-per-week"]
```

These are attributes that might not identify someone independently, but could become identifying when combined.

Notice that Age and Sex are excluded because your group's privacy experiment specifically protects those attributes.

### **6.2 Calculate how many people share each combination**

Imagine we have these records:

| Race  | Country  | Marital status | Occupation |
| ----- | -------- | -------------- | ---------- |
| White | US       | Married        | Sales      |
| White | US       | Married        | Sales      |
| Black | US       | Never-married  | Sales      |
| Asian | Cambodia | Widowed        | Farming    |

The first two people share the same combination.

The other two have unique combinations.

Your objective is to calculate the size of every such group.

In Python:

```
group_sizes = (    df.groupby(qids, dropna=False)      .size())
```

Each group size tells you how many people share that combination.

### **6.3 Calculate uniqueness**

Calculate:

- Number of unique combinations.
- Number of individuals belonging to groups of size 1.
- Percentage of individuals belonging to groups of size 1.
- Percentage belonging to groups smaller than 5.
- Percentage belonging to groups of size 5 or greater.

An important distinction: calculate the percentage of *individuals* in small groups, not merely the percentage of groups that are small.

### **6.4 Experiment with removing attributes**

Now repeat the analysis with different combinations of quasi-identifiers.

| Experiment | Attributes                                    |
| ---------- | --------------------------------------------- |
| A          | All six attributes                            |
| B          | Remove `native-country`                       |
| C          | Remove `occupation`                           |
| D          | Remove both `native-country` and `occupation` |
| E          | Bin `hours-per-week` into broader categories  |

For example, instead of exact working hours, use:

- 1–20
- 21–35
- 36–40
- 41–50
- 51+

This reduces the amount of detail available to distinguish individuals.

Compare how the number of unique records changes.

### **6.5 Connect it to your group's privacy experiment**

Your group perturbs Age and Sex using local differential privacy.

You can explain how the remaining attributes might still make records distinctive.

One important detail: this k-anonymity analysis is a separate investigation of the quasi-identifiers. It does not itself measure the privacy guarantee of your LDP mechanism.

### **Expected output**

- Equivalence-group size distribution.
- Percentage of unique individuals.
- Comparison of different quasi-identifier combinations.
- Comparison before and after binning working hours.

### **What you want to discover**

Does protecting two sensitive columns actually make the entire dataset anonymous?

# **9. Section 07: Summary and conclusions**

The final section should collect the most interesting findings from all six investigations.

I would create a summary table:

| Investigation        | Main finding     | RDS implication           |
| -------------------- | ---------------- | ------------------------- |
| Proxy reconstruction | To be determined | Privacy                   |
| Missing data         | To be determined | Representation bias       |
| Race fairness        | To be determined | Fairness                  |
| Sampling weights     | To be determined | Population representation |
| Data artifacts       | To be determined | Data reliability          |
| Re-identification    | To be determined | Privacy                   |

For each investigation, write a short paragraph containing:

1. What you investigated.
2. What you found.
3. Why the finding matters.
4. Whether it raises any concerns about the original ML pipeline.

Don't force a negative conclusion. If an experiment reveals that something is not particularly problematic, that's also a valid finding.

# **10. Technical conventions for the notebook**

There are a few things I'd establish before implementation so that your results remain consistent and defensible.

### **A. Reuse your group's existing models**

For experiments involving the original, fair, private and private + fair classifiers, obtain the trained models or their predictions from your teammates.

Don't independently recreate their models with potentially different parameters.

Ideally, obtain:

- Original test predictions and probabilities.
- Fair classifier test predictions.
- Private classifier test predictions.
- Private + fair classifier test predictions.
- Actual Age, Sex and Race values for the test records.

For privacy and fairness experiments, use actual sensitive values when evaluating fairness, as required by the assignment.

### **B. Use appropriate evaluation metrics**

Here is what I'd use:

| Experiment         | Metrics                                   |
| ------------------ | ----------------------------------------- |
| Sex reconstruction | Accuracy, balanced accuracy, F1           |
| Age reconstruction | Accuracy, balanced accuracy, macro F1     |
| Missingness        | Percentages, group differences            |
| Race fairness      | Demographic parity, equalized odds        |
| Sampling weights   | Weighted and unweighted proportions       |
| Data artifacts     | Counts, percentages, F1 comparisons       |
| Re-identification  | Unique records %, groups smaller than 5 % |

### **C. Don't overcomplicate statistical testing**

For some investigations, you can optionally use:

- Chi-square test: To check whether two categorical variables are associated.
- Cramér's V: To measure the strength of association between categorical variables.
- Confidence intervals: To show uncertainty around group rates.

I would include these where they add value, particularly for missingness and proxy attributes.

You don't need a statistical significance test for every chart.

### **D. Make the notebook reproducible**

Use:

- `random_state=42` wherever randomness is involved.
- The same train/test indices as the main project.
- Scikit-learn Pipelines for encoding and classification.
- Consistent age bands.
- Consistent feature definitions.

Also, don't fit preprocessing transformations using the test data.

# **11. Final notebook structure**

Here is the complete proposed table of contents.

**Question08_Free_Exploration.ipynb**

Proposed structure

#### **00**

**Setup and Dataset Validation**

Load data, preprocess, verify distributions, reproduce splits

#### **01**

**Proxy Attribute Reconstruction**

Predict Sex and Age using other attributes

#### **02**

**Missing Data and Representation Bias**

Missingness patterns, demographic differences, model comparison

#### **03**

**Fairness Beyond Age and Sex**

Race and Native Country fairness audits, intersectional analysis

#### **04**

**Sampling Weights and Population Representation**

Weighted vs. unweighted population statistics

#### **05**

**Data Quality and Dataset Artifacts**

Duplicates, top-coding, redundancy, capital-gain dependence

#### **06**

**Privacy and Re-identification Risk**

Quasi-identifiers, k-anonymity, uniqueness

#### **07**

**Summary and Conclusions**

Findings, responsible AI implications, limitations

## **12. What I suggest we do next**

I'd implement this notebook incrementally rather than trying to write everything at once.

My suggested order:

1. Sections 00 and 01 first. These establish the dataset and give you your first interesting ML experiment.
2. Sections 02 and 03 next. These are probably the most important responsible-AI investigations.
3. Sections 04 and 05. These investigate the underlying dataset and its statistical properties.
4. Section 06 last. This is a separate privacy investigation that may require some experimentation with feature combinations.

**One thing I would not do yet:** Write the final report or decide which findings are important. Let's see the actual results first.

My expectation is that some experiments will produce very interesting findings, while others might turn out to be fairly ordinary. That's exactly why I'd rather implement a reasonably broad investigation first and select the strongest results afterwards.

We can start with Sections 00 and 01, build them properly, and then continue through the notebook.