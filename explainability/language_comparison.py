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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team-root", type=Path, default=Path("results/team_57c0b28"))
    p.add_argument("--output", type=Path, default=Path("results/language_refinement_57c0b28"))
    p.add_argument("--evidence", type=Path, default=Path("docs/explainability/evidence/language_refinement_57c0b28"))
    p.add_argument("--endpoint", default="http://127.0.0.1:1234/v1")
    p.add_argument("--model", default="gemma-4-e2b-it")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument('--bounded-only-from-records',type=Path,help='Reuse existing A/B requests and regenerate C under the final bounded schema')
    p.add_argument('--add-reserved-four',action='store_true')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True); a.evidence.mkdir(parents=True, exist_ok=True)
    if a.prepare_only and (a.summarize_only or a.bounded_only_from_records):
        p.error('--prepare-only cannot be combined with replay/summarize modes')
    if not a.prepare_only and not a.summarize_only:
        try:
            available = LocalClient(a.endpoint,a.model,timeout=5).models()
        except Exception as exc:
            raise RuntimeError('LM Studio is unavailable. Start its loopback server, load the model and check /v1/models; use --prepare-only for structured evidence without generation.') from exc
        if a.model not in available:
            raise ValueError('Requested model is not served by LM Studio; set --model to an exact ID from /v1/models. No generations were requested.')
    if a.summarize_only:
        records = json.loads((a.output/"comparison_records.json").read_text())
    elif a.bounded_only_from_records:
        records = json.loads(a.bounded_only_from_records.read_text())
        # The first six extension cases were seen in the pilot schema debugging.
        for r in records:
            if r['evaluation_set'] == 'previously_unused_language_cases':
                r['evaluation_set'] = 'extension6_schema_development'
        client = LocalClient(a.endpoint,a.model,timeout=60)
        for r in records:
            r['C_bounded_selection'] = select_and_render(r['payload'],client)
            print(f"Final C case{r['case_index']}: {r['C_bounded_selection']['issues']}",flush=True)
            write_json(a.output/'comparison_records.json',records)
        if a.add_reserved_four:
            fresh = reserved_cases(a.team_root,records)
            for c in fresh:
                records.append(compare_case(len(records),c,a.endpoint,a.model))
                print(f"Reserved case{records[-1]['case_index']}: B={records[-1]['B_original_prose']['issues']} C={records[-1]['C_bounded_selection']['issues']}",flush=True)
                write_json(a.output/'comparison_records.json',records)
    else:
        cases = prepare_cases(a.team_root)
        write_json(a.output/"cases.json", cases)
        if a.prepare_only:
            if a.add_reserved_four:
                cases.extend(reserved_cases(a.team_root,cases))
                write_json(a.output/'cases.json',cases)
            # Validate structured evidence without presenting template text as LLM output.
            for case in cases:fact_catalog(case['payload'])
            print(f"Prepared and validated {len(cases)} structured cases; no LLM generation or human acceptance implied"); return
        records = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(compare_case, i, c, a.endpoint, a.model) for i,c in enumerate(cases)]
            for i, future in enumerate(futures):
                record = future.result(); records.append(record)
                write_json(a.output/"comparison_records.json", records)
                print(f"Case{i}: B issues={record['B_original_prose']['issues']}; C issues={record['C_bounded_selection']['issues']}", flush=True)
    pd.DataFrame(summarize(records)).to_csv(a.evidence/"method_comparison.csv", index=False)
    alignment=a.team_root/'inputs/alignment.json'
    source_commit=json.loads(alignment.read_text())['team_commit'] if alignment.exists() else 'unverified; source alignment unavailable for this summary'
    write_json(a.evidence/"provenance.json", {"source_commit": source_commit, "implementation_base": "87dffe6",
        "model": a.model, "endpoint": "loopback only", "temperature": 0, "max_tokens": 1800,
        "original_prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "bounded_prompt_sha256": hashlib.sha256(FACT_SYSTEM.encode()).hexdigest(),
        "comparison_caveat": "C changes from free prose to bounded fact selection with deterministic rendering; acceptance is not an estimate of improved unrestricted prose ability",
        "unseen_caveat": "Previously unused language cases, deterministic selection, small n; model test set was previously inspected; no independent annotation"})
    (a.evidence/"original_prompt_87dffe6.txt").write_text(SYSTEM)
    (a.evidence/"bounded_selection_prompt.txt").write_text(FACT_SYSTEM)


if __name__ == "__main__":
    main()
