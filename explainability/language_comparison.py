"""A template / B original prose / C bounded local fact selection comparison.

Preserves all earlier records. Individual payloads and raw text remain local.
The bounded method is explicitly LLM-assisted selection, deterministic wording.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from .analysis import tree_shap
from .cli import write_json
from .grounded_language import FACT_SYSTEM, fact_catalog, template_explanation, select_and_render
from .language import LocalClient, SYSTEM, validate, fallback, payload_for


def prepare_cases(root):
    old = json.loads((root/"analysis/language_cases.json").read_text())
    used = {str(x["payload"]["sample_id"]) for x in old if "sample_id" in x["payload"]}
    table = pd.read_csv(root/"analysis/epsilon_3/auditor_interventions.csv")
    noisy = table[table.condition == "noisy"].copy()
    noisy["stable_key"] = noisy.sample_id.astype(str)
    selected = []
    for lo, hi in [(.5, .8), (.8, .9), (.9, 1.000001)]:
        for kind in ["FP", "FN"]:
            part = noisy[(noisy.error_type == kind) & (noisy.confidence >= lo) & (noisy.confidence < hi)
                         & ~noisy.stable_key.isin(used)].sort_values("stable_key")
            if len(part):
                selected.append((int(part.iloc[0].sample_id), f"unused_{kind}_confidence_{lo:g}_{min(hi,1):g}"))
    bundle = joblib.load(root/"inputs/private_epsilon_3.joblib")
    ids = [s[0] for s in selected]
    reference, _, grouped = tree_shap(bundle["view"], bundle["noisy"].loc[ids])
    extra = []
    for i, (sample, policy) in enumerate(selected):
        audience = "user" if i in [0, 5] else "auditor"
        payload = payload_for(sample, table, grouped, reference, bundle["metadata"]["provenance"],
                              audience, bundle["metadata"]["sensitive_columns"], model_role="private")
        extra.append({"payload": payload, "selection": policy, "evaluation_set": "previously_unused_language_cases",
                      "source_id_local_only": sample})
    return [dict(c, evaluation_set="fixed12_development") for c in old] + extra


def reserved_cases(root, existing):
    """Four new language cases, selected only after the final schema is frozen."""
    known = {str(c.get('source_id_local_only',c['payload'].get('sample_id'))) for c in prepare_cases(root)}
    table = pd.read_csv(root/'analysis/epsilon_3/auditor_interventions.csv')
    noisy = table[table.condition == 'noisy'].assign(stable_key=lambda d:d.sample_id.astype(str))
    choices = []
    for lo,hi in [(.8,.9),(.9,1.000001)]:
        for kind in ['FP','FN']:
            part = noisy[(noisy.error_type==kind)&(noisy.confidence>=lo)&(noisy.confidence<hi)&~noisy.stable_key.isin(known)].sort_values('stable_key')
            if len(part): choices.append(int(part.iloc[0].sample_id))
    bundle = joblib.load(root/'inputs/private_epsilon_3.joblib')
    ref,_,grouped = tree_shap(bundle['view'],bundle['noisy'].loc[choices])
    return [{'payload':payload_for(sample,table,grouped,ref,bundle['metadata']['provenance'],
        'user' if i%2 else 'auditor',bundle['metadata']['sensitive_columns'],model_role='private'),
        'selection':'first_unused_ID_per_FP_FN_in_confidence_[.8,.9),[.9,1]',
        'evaluation_set':'reserved4_after_schema_freeze','source_id_local_only':sample} for i,sample in enumerate(choices)]


def prose(client, payload):
    try:
        text, model = client.generate(payload)
        issues = validate(text, payload)
        return {"source": "local_llm" if not issues else "deterministic_fallback", "raw_text": text,
                "text": text if not issues else fallback(payload), "issues": issues, "model": model,
                "human_review_required": True}
    except Exception as exc:
        return {"source": "deterministic_fallback", "text": fallback(payload), "issues": [type(exc).__name__]}


def compare_case(index, case, endpoint, model):
    client = LocalClient(endpoint, model, timeout=60)
    payload = case["payload"]
    return {"case_index": index, **case,
        "A_template": template_explanation(payload), "B_original_prose": prose(client, payload),
        "C_bounded_selection": select_and_render(payload, client),
        "payload_sha256": hashlib.sha256(json.dumps(payload).encode()).hexdigest()}


def summarize(records):
    rows = []
    for group in dict.fromkeys(r['evaluation_set'] for r in records):
        selected = [r for r in records if r["evaluation_set"] == group]
        for method in ["A_template", "B_original_prose", "C_bounded_selection"]:
            part = [r[method] for r in selected]
            words = [len(r["text"].split()) for r in part]
            rows.append({"evaluation_set": group, "method": method, "n": len(part),
                "accepted_without_fallback": sum(not r["issues"] for r in part),
                "fallbacks": sum(bool(r["issues"]) for r in part),
                "mean_words": sum(words)/len(words) if words else None,
                "semantics": "free-prose lexical checks; manual review needed" if method.startswith("B") else "verified catalog facts; deterministic wording; selection does not establish independent semantic truth"})
    return rows
