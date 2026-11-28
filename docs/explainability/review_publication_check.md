# Executed review publication check

Presentation follow-up to the accepted `ce3c4e8` pre-push review. Frozen scientific
source remains `57c0b28`; the latest remote fetch showed no upstream change and
no visible Q5 implementation. No training, new SHAP estimates, LLM requests or
reserved-case tuning were performed.

| Review edition | Nonempty HTML tables | Embedded PNGs | Additional evidence |
|---|---:|---:|---|
| 01 Project/Age | 8 | 1 | Existing aggregate evidence |
| 02 Exercise 6 | 8 | 12 | Seven limited, labeled case projections |
| 03 Exercise 7 | 2 | 0 | Four actual user-view prose answers; two deterministic fallbacks; two bounded renderings; one exact auditor failure sentence |

All three editions were executed in separate clean project-environment kernels.
All 13 figures were visually inspected. All seven real-case projections preserve
the original reference, selected contributions and total attribution sum to
`1e-12`; hidden details are combined, not re-estimated. All nine displayed
quotations were compared exactly with saved source text or the labeled sentence
excerpt. No full record or private payload is embedded.

PNG metadata, HTML, textual output, notebook/cell metadata, error/stream outputs
and execution information were checked. The known optional progress-widget
warning was replaced by an explicit redaction note; its path-bearing diagnostic
stays in an ignored local build log. Unknown streams fail the build. Source code
and canonical-source hashes identify how the projections were generated.

The full relevant suite passes **53 tests**, including unchanged output-free
canonical guards and four executed-publication checks. Official team notebooks
and all three canonical notebooks remain byte-identical to their accepted versions.
All 132 prior own-history blobs and the new publication files were scanned and
reviewed for credentials, private records, personal paths and restricted binaries.
Two `sample_id` key flags were inspected: both describe the source-ID schema in
provenance metadata and contain no individual IDs. No unresolved safety flag remains.
Existing upstream outputs are unchanged; this check does not claim to sanitize
the team's already-published notebooks.

Publication is **PASS for draft review** under the explicit limited-disclosure
policy. Model outputs and partial attributions may still permit linkage/inference;
this is not anonymization or a formally DP explanation release. Full local audit
records, sensitive-input pairs, raw payloads/API logs, original detailed waterfalls,
fitted models and execution diagnostics stay local. See the
[disclosure and regeneration policy](../../notebooks/review/README.md).

Scientific finalization remains **PROVISIONAL**: professor interpretation of Age,
shared team definition, exact Q3 reproduction, pending Q5, coordinated refits and
renewed Q6/Q7 evaluation if Age changes, independent human Q7 review and deadline
confirmation remain open. Automatic checks, coding-assistant judgments and fallback
delivery are separately reported; none is independent human approval.
