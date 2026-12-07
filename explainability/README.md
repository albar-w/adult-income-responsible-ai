# Exercises 6 and 7 with final binary Age

The current edition uses upstream `c54a412` and the final **≤37 / >37** Age variable. Jaycie’s Q4 update is merged in main. All three contribution notebooks were updated; earlier eight-band evidence is retained separately.

Start with [the presentation guide](../docs/explainability/PRESENTATION_GUIDE.md), [final integration audit](../docs/explainability/FINAL_INTEGRATION_AUDIT.md), or these executed reader copies:

1. [Project and final Age](../notebooks/review/01_Project_and_Age_executed.ipynb)
2. [Exercise 6 results](../notebooks/review/02_Exercise6_Results_executed.ipynb)
3. [Exercise 7 language](../notebooks/review/03_Exercise7_Language_executed.ipynb)

The canonical notebooks one directory above are output-free. They read committed aggregate evidence and limited reviewed excerpts, so clean-kernel reader execution needs neither training caches nor a running LLM. They do not themselves train the upstream classifiers. [Historical notebooks](../notebooks/history/57c0b28/) and evidence remain frozen and explicitly separate.

## Reproduction order

Run from the repository root using Python 3.12 and `requirements-explainability.lock.txt`. Place the original `adult.data` in the root. The verified Python patch version for this edition is 3.12.16; the package manifest is in `evidence/team_c54a412/final_reproduction.json`. No dependency versions or algorithms were changed for this integration.

```sh
python -m pip install -r requirements-explainability.lock.txt
python -m pip check
python -m explainability.team_inputs --source-commit c54a412
python -m explainability.team_experiments
python -m explainability.walkthrough_data
python -m explainability.final_walkthroughs --project-figures --execute
python -m pytest -q
```

Defaults now target the new `team_c54a412` directories. Choose fresh paths for another scientific edition. `team_inputs --reuse-executed` is inference/cache replay only and checks source/data manifests; it is not retraining. Trust only your own local joblib files. Full source notebooks, fitted objects, true/noisy sensitive values, ordered row IDs and auditor records remain local under ignored `results/`. Q1/Q3 execute all code before Q2’s hardware measurements in a clean kernel; Q4 executes every code cell. Only Q1 grid worker count changes to two. Source notebooks remain byte-identical to main.

For an independent repeated fit and analysis:

```sh
python -m explainability.team_inputs --source-commit c54a412 --output results/team_c54a412_repeat/inputs
python -m explainability.team_experiments --inputs results/team_c54a412_repeat/inputs --output results/team_c54a412_repeat/analysis --evidence results/team_c54a412_repeat/evidence
python -m explainability.final_audit
```

`final_audit` additionally compares against trusted historical caches under `results/team_57c0b28/inputs`; these are intentionally not in Git. Its committed aggregate comparison is readable without those caches. On a new clone, regenerate historical caches in a separate checkout at `75ec8f7` against source `57c0b28`, or use the committed historical aggregate tables. The current three reader notebooks need none of those caches.

## Updated local language generation

Start the existing LM Studio loopback server and load the installed Gemma model:

```sh
lms load gemma-4-e2b-it --identifier gemma-4-e2b-it --context-length 4096
lms server start
python -m explainability.final_language --generate --output results/language_c54a412_NEW --evidence results/language_c54a412_NEW/evidence
```

The generator refuses to replace an existing generation file. It reapplies the existing 12+6+4 case policies and original prompts without tuning, comparing templates, free prose, and bounded fact selection. To regenerate this edition’s presentation projections from the existing reviewed records:

```sh
python -m explainability.final_language
python -m explainability.final_walkthroughs --project-figures --execute
```

New generations need new semantic review. `final_language` checks that local review decisions match the exact generated-file checksum before producing reviewed excerpts. It never labels a template or fallback as LLM prose. This edition has 9/22 automatic prose passes, 7/22 deliveries after assistant review, and 22/22 valid bounded selections; independent human review remains pending. Lexical checks and constrained fact selection do not establish complete semantic correctness or formal privacy.

## Scope and limitations

The binary joint domain is four categories; one epsilon covers the pair. RNG seed 42 is consumed in order 3,1,2,5. Q1/Q3/Q4 ordered split IDs, labels, source features, median boundary, reports and adapter predictions are verified. SHAP is tree-path-dependent in probability units; inference restorations hold model and encoder fixed. The original methods and four confidence thresholds are unchanged.

Q1/Q4 reproduce their saved rounded values. Q3’s saved fairness output does not reproduce: this stack selects 0.025 rather than stored 0.05. It does not feed Q6/Q7. Q5 and Q8 still use old age bands and are owner blockers for a whole-project submission. Q5 uses private groups for mitigation and real groups for final evaluation, but its final bound and literal epsilon table still need validation. No teammate notebook was modified to work around these issues.

The [historical workflow](../docs/explainability/HISTORICAL_WORKFLOW_57c0b28.md) describes the old source-qualified experiments. Legacy builders require `--historical` and write to `notebooks/history/57c0b28`; default builder/review commands now build the final edition. Historical experiment modules are retained for use with their original source checkout and explicit versioned paths.
