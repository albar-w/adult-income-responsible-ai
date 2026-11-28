# Add Exercises 6/7 private-model explanations and local LLM interface

Audits the actual Q4 private classifiers on 6,513 aligned test individuals using
high-confidence FP/FN analysis, probability-scale grouped TreeSHAP, fixed-model
Age/Sex restoration and ordinary-baseline error overlap. Preserves real local
Gemma free-prose generation alongside explicit fallback and bounded fact selection
with clearly labeled deterministic wording.

Adds three output-free walkthroughs, versioned aggregate evidence, and an isolated
validation-only Age comparison. Evidence is pinned to upstream `57c0b28`. Teammate
notebooks remain unchanged; models, raw payloads and individual audit records stay local.

Validation: 49 tests; all three walkthroughs executed from separate clean kernels
with expected tables/plots, seven local cases and 22 language records verified.
Saved numerical claims, SHAP additivity and four reserved language cases were
rechecked without training, new generations or tuning. Prior source-only reproduction
matches metrics at `1e-12` using the locked environment. Own unpublished commit history
was inspected for credentials, individual artifacts and executed notebooks.

This is a **draft for team review**, with these explicit finalization blockers:

- Professor interpretation of `binarize Age` and agreement on one shared definition.
- Unresolved Q3 reproduction: intersection DPD is `0.109416` locally versus
  `0.093954` stored; specific cause unproven. It does not drive current Q6/Q7 counts.
- Q5 integration pending Umer; not required for the current private-classifier analysis.
- Coordinated upstream refits/private data and renewed Q6/Q7 evaluation if Age changes.
- Independent human scientific/readability review and actual deadline confirmation.

Q7 explicitly asks for a natural-language interface; local LLM use is suggested.
Bounded selection alone is not LLM-authored prose. Both demonstrations are retained;
assistant semantic reviews and structural validation are not independent human review
or guarantees of correctness, calibration, causality or formal privacy.
