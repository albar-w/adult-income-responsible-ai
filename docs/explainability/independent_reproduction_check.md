# Independent handover reproduction check

**PASS:** fresh package installation, frozen upstream extraction, Q6/SHAP/restorations,
Age comparison and structured Q7. **BLOCKED by deliberate disclosure policy:** exact
rebuild of historical review notebook 03 and all old language transcripts/annotations.
**PROVISIONAL:** scientific finalization, Age agreement, Q3 resolution, Q5 and human review.

The checkout was cloned directly from GitHub at `d18b703`, with no existing data,
`results/`, model files or transcripts. Only tracked candidate commit `da60a67` was
then fetched from the working repository for testing before publication. No private
artifacts were copied. The final documentation commit adds these records and a
clearer missing-language error; the scientific replay code was `da60a67`.

Python 3.12.14, fresh venv, `pip --no-cache-dir`, and an independent UCI download were
used on the same macOS ARM64 host. This is not a different-machine/cross-platform
portability test. No existing Python site-packages or fitted model caches were used.
The data SHA-256 matches the frozen value. The original upstream source is
`57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b`.

## Commands and actual outcomes

All scientific commands ran from the clean repository root with its new venv active.
The full command list, timings and 24 numeric comparisons are in
[evidence/handover_da60a67/reproduction.json](evidence/handover_da60a67/reproduction.json).
Logs containing paths, full notebook outputs or individual records remain local.

| Command/action | Exit | Outcome |
|---|---:|---|
| `git clone --branch yuki/explainability-llm --single-branch https://github.com/albar-w/adult-income-responsible-ai.git CLEAN_DIRECTORY` | 0 | GitHub source only |
| Initial `python3.12 -m venv .venv` | 127 | Command not on PATH; selected an installed Python 3.12 interpreter, then created a fresh venv successfully |
| `python -m pip install --no-cache-dir -r requirements-explainability.lock.txt` | 0 | Fresh package download/install |
| `python -m pip check` | 0 | No broken requirements; an environment cache-path warning stays local |
| `curl --fail --location --output adult.data https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data` | 0 | New public download; checksum verified |
| `python -m pytest -q` before extraction | 0 | **57 passed, 2 skipped** (explicit private-artifact replay prerequisites) |
| `python -m explainability.team_inputs --source-commit 57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b` | 0 | All original/private/baseline splits, labels and adapter predictions verified |
| `python -m explainability.team_experiments --evidence results/independent_check/aggregate/team` | 0 | All four budgets; Q6 and initial structured Q7 |
| `python -m explainability.walkthrough_data --evidence results/independent_check/aggregate/walkthrough` | 0 | Diagnostics, random-sample SHAP and seven restoration cases/waterfalls |
| `python -m explainability.language_comparison --prepare-only --add-reserved-four --output results/independent_check/language --evidence results/independent_check/aggregate/language` | 0 | **22 validated structured cases**, no LLM request |
| `python -m explainability.age_experiment --source-commit 57c0b28e6a82600b78bc67f40c6718ef6ebbdf0b --output results/independent_check/aggregate/age` | 0 | Four fixed-setting validation experiments, support, bootstrap and RR probabilities |
| `python -m explainability.build_walkthroughs --execute` | 0 | Three full local walkthroughs execute; notebook 03 explicitly reports missing historical language records |
| `python -m pytest -q` after extraction | 0 | **59 passed**, no skips |
| Explicit comparison of 24 generated CSVs against frozen committed evidence | 0 | Same schemas/shapes; all numeric columns equal within absolute **1e-12**, including NaN handling |
| Fresh-client synthetic prose and bounded request smoke test | 0 | Real `local_llm` prose with raw answer present and real `local_llm_fact_selection`; no fallback/automatic issues |
| `python -m explainability.review_notebooks --output results/independent_check/review_attempt` | 1 | Review 01/02 rebuilt; review 03 stops on intentionally missing full historical reviewed transcripts |

Canonical notebook execution reads frozen committed aggregate sections. It alone
would not prove regeneration, so the separate 24-CSV comparison checks newly computed
Q6 metrics/restorations/error overlap/SHAP, Age metrics/bootstrap/support/RR and
walkthrough diagnostics/global SHAP. Both official notebooks, all canonical sources
and all frozen evidence remained unchanged; clean checkout Git status stayed clean.
Q3 again reproduces accuracy `.8057730692461231`, F1 `.5242572395637458` and
intersection DPD `.10941558441558442`; this reproduces our prior local result and
**does not resolve** its difference from Albar's stored output.

## Live Q7 scope and manual prerequisites

The fresh Python client contacted the already-running loopback server at
`http://127.0.0.1:1234/v1`; `/models` served `gemma-4-e2b-it`. A synthetic payload
with no individual record was sent through the original prose function and bounded
selector. Both returned actual model output. Raw responses stay local; this smoke
test is not a new scientific acceptance estimate or human review of real cases.
No previous transcripts were used. Installing/downloading/loading LM Studio and
its exact checkpoint/quantization on another computer remains a manual prerequisite,
not something this test independently established. The handover gives the real-case
commands and requires fresh human semantic review after generation.

## Reproduction limits and targeted fixes

The missing historical language evidence is a real, documented limit. We did not
copy private records into the clean checkout or substitute deterministic text to
make the review builder pass. Published notebooks remain readable without it.
The missing-file error now explains the policy and points to the handover.
Recreating a new review edition requires new local generations/review and explicit
example/path/version updates; exact old full text and historical full human review
cannot be recovered from GitHub alone.

The tested improvements are limited to adapter diagnostics, 22-case no-LLM preparation,
LM Studio model/server preflight, and source-derived language provenance. Six new
checks cover variable OHE Age width, renamed transformer labels, missing runtime
objects, unsupported model types, no-network preparation and missing model preflight.
They do not prove automatic compatibility with changed upstream notebook contracts,
new RR budgets, arbitrary model families or Fairlearn mixtures. See
[TEAM_HANDOVER.md](TEAM_HANDOVER.md) for the explicit update procedure.
