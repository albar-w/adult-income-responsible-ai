# Age audit at source `57c0b28`

The original PDF says “binarize Age” without a definition. A two-category Age
variable and multi-category Age followed by one-hot binary columns are distinct
representations. Albar proposed the latter interpretation; the professor has not
confirmed it. This audit does **not** declare the current approach a confirmed
assignment violation. A consistent representation is still needed across models.

| Component | Actual code reference | What it does |
|---|---|---|
| Albar age learner | `ProjectNotebook.ipynb`, code cell26, JSON lines1235–1250 | Entropy tree, depth3, leaf minimum5%, seed42, fitted on `X_train[['age']]` and `y_train`; cuts20.5/23.5/26.5/28.5/30.5/35.5/61.5 |
| Outer bounds | Same cell, lines1248–1250 | Uses min/max of training, validation **and test** Age, yielding17/90 here; a limited distribution leak |
| Application | Cell26, `add_age_bin` | `pd.cut(..., include_lowest=True)` with default right-inclusive intervals; drops raw Age |
| Protected groups | Cell27, `sensitive_attributes`, lines1326–1335 | String version of true `age_bin` and true Sex, copied before encoding |
| Feature encoding | Cell28, lines1361–1369 | Training-fitted OHE of categorical columns, unknowns ignored; numeric passthrough; Age is a model feature |
| Fairness | Cells39–44; test metric lines5101–5120 | Demographic-parity differences for Age, Sex and intersections; ExponentiatedGradient uses the sensitive-group frame |
| Jaycie bands | `Question04_Privacy.ipynb`, code cell4, lines221–226 | Fixed edges−inf/25/30/35/40/50/60/70/inf; `right=False`; labels<25,25–29,...,70+; eight categories |
| Boundary rationale | Same cell / surrounding Markdown | Not stated; do not invent a demographic justification |
| Joint privacy domain | Cell7, line426 | Cartesian product of Age bands and Female/Male;16 joint categories |
| Response channel | Cells8–9, function starts line543 | True pair probability exp(epsilon)/(exp(epsilon)+15), each alternative1/(exp(epsilon)+15); total epsilon for the pair |
| Private feature schema | Cell10 | Replaces Age-band/Sex with reported pair and drops raw years; other features/labels unchanged |
| CV / final fit | Cells21–27, `make_tree_search` at line1568 | OHE inside pipeline/CV; entropy tree; final train+validation refit; epsilon 3 plus models1/2/5 |

Cell numbers above are zero-based notebook cell indices, including Markdown cells.
JSON line references refer to the unchanged source tree, not an executed copy.

Albar's **inner** cuts use training labels only; test labels do not set them.
However, fitting the supervised transformer before the CV folds means each
fold's validation labels already influenced the feature construction. A future
CV must fit that transformer within each fold. Jaycie's fixed bins and in-CV
encoder avoid that specific supervised preprocessing leak.

The isolated comparison does not rewrite those methods. It reuses A's training
learner but replaces outer bounds with infinities; then it fits one fixed
classifier on the training split and scores validation only. This has no inner
CV, so no fold-local preprocessing leak. C learns one cut at28.5 from the same
training rows (integer ages≤28 versus≥29). D predeclares<35 versus≥35 as a simple
round-number option, not a universal criterion. No validation-driven threshold
search or test evaluation occurs.

Native protected-group fairness ranges differ in meaning with the partition.
The controlled comparison therefore also uses **one common true audit partition**:
Jaycie's fixed eight bands × Sex on the same validation people (minimum cell42).
It does not treat smaller native binary-group disparity as an equivalent fairness
improvement. Model feature encoding and audit-group definition are separate choices.

For joint randomized response, binary Age gives 4 categories rather than 16.
At epsilon 3, true-pair retention is 0.870049 rather than 0.572473; the count-inversion
denominator p−q is 0.826731 rather than 0.543972. Both mechanisms retain the same
stated epsilon-LDP likelihood-ratio bound on their chosen domain. Count variance
also depends on group proportions and population size; prediction utility depends
on the fitted model. A smaller domain does not automatically strengthen formal
epsilon privacy or guarantee higher classifier utility. No new Q4 methodology is
adopted here; the actual count-estimation results remain versioned separately.
