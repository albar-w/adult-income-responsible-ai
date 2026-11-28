"""Optional bounded LLM fact selection, with explicit deterministic rendering.

This is NOT unrestricted LLM-authored prose. The local LLM selects evidence
facts; validated facts are rendered with audited templates. Keep that distinction
in comparisons with the original free-prose interface.
"""
import json
import math

from .language import LocalClient

FACT_SYSTEM = """Select evidence facts for a concise explanation. Return only JSON
with prediction_fact='prediction', probability_fact='positive_probability',
feature_facts (one or two supplied feature IDs) and restoration_fact (one supplied
restoration ID, or 'none'). Prefer the strongest features and, for an auditor,
a restoration that changes the outcome. Do not repeat feature IDs.
The sentences will be rendered deterministically, not paraphrased by you.
Only supplied facts exist. User catalogs contain no auditor-only information.
"""

DISPLAY_NAMES = {"education-num": "education level", "marital-status": "marital status",
    "capital-gain": "capital gain", "capital-loss": "capital loss", "hours-per-week": "weekly work hours",
    "native-country": "country of origin", "workclass": "work category", "age_band": "age group", "age_bin": "age group"}


def fact_catalog(payload):
    if payload['audience'] == 'user' and any(str(f['feature']).lower() in {'age','sex','age_band','age_bin'} for f in payload['contributions']):
        raise ValueError('Direct sensitive-feature attribution in a user payload')
    for name in ["confidence", "p_positive", "reference_probability"]:
        v = float(payload[name])
        if not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError("Invalid probability evidence")
    positive = str(payload["positive_class"])
    facts = {
        "prediction": f"The model predicts {payload['prediction']} with predicted-class confidence {payload['confidence']}.",
        "positive_probability": f"Its probability of {positive} is {payload['p_positive']}."}
    for i, f in enumerate(payload["contributions"]):
        value = float(f["contribution"])
        direction = "raises" if value > 0 else "lowers" if value < 0 else "neutral"
        if not math.isfinite(value) or direction != f["direction"]:
            raise ValueError("Contribution sign/direction mismatch")
        feature = DISPLAY_NAMES.get(f["feature"], f["feature"].replace("_", " "))
        action = f"{direction} that model probability" if direction != "neutral" else "has zero effect in this attribution"
        facts[f"feature_{i}"] = (f"The supplied contribution for {feature} is {f['contribution']} toward P({positive}); "
                                  f"it {action} relative to the attribution reference.")
    if not any(k.startswith('feature_') for k in facts):
        facts['feature_none'] = "No feature attributions are available in this audience's supplied evidence."
    if payload["audience"] == "auditor":
        for name, item in payload.get("restorations", {}).items():
            if name == "noisy":
                continue
            for key in ['p_positive','confidence']:
                if not math.isfinite(float(item[key])) or not 0 <= float(item[key]) <= 1:
                    raise ValueError('Invalid restoration probability')
            columns = "the original age group" if name == "age" else "the original sex value" if name == "sex" else "both original sensitive inputs"
            facts[f"restore_{name}"] = (f"With the same fitted model, restoring {columns} gives P({positive})={item['p_positive']} "
                f"and prediction {item['prediction']} with confidence {item['confidence']}.")
    return facts


def validate_selection(ids, facts):
    errors = []
    if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
        return ["invalid fact list"]
    if not 3 <= len(ids) <= 5 or len(set(ids)) != len(ids):
        errors.append("invalid fact count or duplicate")
    if not {"prediction", "positive_probability"}.issubset(ids):
        errors.append("missing mandatory prediction/probability facts")
    if any(x not in facts for x in ids):
        errors.append("unsupported fact ID")
    features = [x for x in ids if x.startswith("feature_")]
    if not 1 <= len(features) <= 2:
        errors.append("select one or two features")
    if sum(x.startswith("restore_") for x in ids) > 1:
        errors.append("too many restoration facts")
    return errors


def render(ids, facts):
    issues = validate_selection(ids, facts)
    if issues:
        raise ValueError("; ".join(issues))
    return " ".join(facts[i] for i in ids) + " These describe model behavior and do not establish real-world causes."


def template_explanation(payload):
    facts = fact_catalog(payload)
    ids = ["prediction", "positive_probability", *[k for k in facts if k.startswith("feature_")][:2]]
    if "restore_both" in facts:
        ids.append("restore_both")
    return {"source": "deterministic_template", "fact_ids": ids, "text": render(ids, facts), "issues": []}


def select_and_render(payload, client):
    facts = fact_catalog(payload)
    try:
        available = client.model or client.models()[0]
        feature_ids = [k for k in facts if k.startswith('feature_')]
        restoration_ids = ['none', *[k for k in facts if k.startswith('restore_')]]
        result = client.request("/chat/completions", {"model": available, "temperature": 0, "max_tokens": client.max_tokens,
            "messages": [{"role": "system", "content": FACT_SYSTEM},
                         {"role": "user", "content": json.dumps({"audience": payload["audience"], "facts": facts})}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "evidence_selection", "strict": True,
                "schema": {"type": "object", "properties": {
                    "prediction_fact": {"type": "string", "enum": ['prediction']},
                    "probability_fact": {"type": "string", "enum": ['positive_probability']},
                    "feature_facts": {"type": "array", "items": {"type": "string", "enum": feature_ids}, "minItems": 1, "maxItems": 2},
                    "restoration_fact": {"type": "string", "enum": restoration_ids}},
                    "required": ["prediction_fact", "probability_fact", "feature_facts", "restoration_fact"],
                    "additionalProperties": False}}}})
        raw = result["choices"][0]["message"]["content"]
        selection = json.loads(raw)
        ids = [selection['prediction_fact'],selection['probability_fact'],*selection['feature_facts']]
        if selection['restoration_fact'] != 'none':
            ids.append(selection['restoration_fact'])
        issues = validate_selection(ids, facts)
        if not issues:
            return {"source": "local_llm_fact_selection", "rendering": "deterministic_verified_facts",
                    "model": available, "fact_ids": ids, "raw_selection": raw, "text": render(ids, facts),
                    "issues": [], "human_review_required": True}
    except Exception as exc:
        issues = [f"Local selection failed: {type(exc).__name__}"]
    result = template_explanation(payload)
    result.update(source="deterministic_fallback", issues=issues,
                  raw_selection=locals().get('raw'), attempted_fact_ids=locals().get('ids'))
    return result
