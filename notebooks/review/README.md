# Final executed review notebooks

The three review notebooks use upstream c54a412 with binary Age ≤37/>37 and regenerated Q6/Q7 evidence. Each records the SHA-256 of its output-free canonical source one directory above. Run `python -m explainability.final_walkthroughs --execute` from the repository root to reproduce all three in clean kernels from committed aggregate evidence. Full model reproduction follows explainability/README.md.

Outputs include aggregate tables, figures, seven redacted SHAP illustrations and selected actual new user-view language excerpts. They omit original row IDs, input profiles, sensitive values, full auditor payloads, raw LLM logs and models. Limited excerpts are not anonymization or formal differential privacy. Assistant review is separate from pending independent human review. Historical review copies are preserved under ../history/57c0b28/.
