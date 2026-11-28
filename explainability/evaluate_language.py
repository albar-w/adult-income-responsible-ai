"""Evaluate real local generations on the CLI's preselected cases.

Raw generations remain in ignored auditor results for manual semantic review.
Automated checks cannot establish factual faithfulness or formal privacy.
"""
import argparse
import json
from pathlib import Path
import re
import hashlib

from .language import LocalClient, validate, fallback, SYSTEM


def revalidate(records, cases):
    """Apply updated gates to saved generations without regenerating text."""
    if len(records) != len(cases):
        raise ValueError("Saved generations and selected payloads must have equal length")
    revised = []
    for i, (record, case) in enumerate(zip(records, cases)):
        result = dict(record)
        if result.get("case_index") != i:
            raise ValueError("Saved generation case indices are out of order")
        if "raw_text" not in result:
            revised.append(result)
            continue
        result.setdefault("generation_time_issues", result["validation_issues"])
        result.setdefault("generation_time_acceptance", result["accepted"])
        result["validation_issues"] = validate(result["raw_text"], case["payload"])
        result["accepted"] = not result["validation_issues"]
        result["delivered_source"] = "local_llm" if result["accepted"] else "deterministic_fallback"
        result["delivered_text"] = result["raw_text"] if result["accepted"] else fallback(case["payload"])
        revised.append(result)
    return revised


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--model")
    parser.add_argument("--revalidate-records", type=Path, help="Recheck saved generations without any LLM request")
    parser.add_argument("--output", type=Path, default=Path("results/llm-evaluation.json"))
    args = parser.parse_args()
    if args.revalidate_records:
        records = revalidate(json.loads(args.revalidate_records.read_text()), json.loads(args.cases.read_text()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2)+"\n")
        print(f"Accepted {sum(r['accepted'] for r in records)}/{len(records)} saved generations")
        return
    if not args.model:
        parser.error("--model is required to generate new local LLM explanations")
    client = LocalClient(args.endpoint, args.model, timeout=60)
    records = []
    for i, case in enumerate(json.loads(args.cases.read_text())):
        payload = case["payload"]
        try:
            text, model = client.generate(payload)
            issues = validate(text, payload)
            sentences = max(1, len(re.findall(r"[.!?](?:\s|$)", text)))
            record = {"case_index": i, "model": model, "raw_text": text,
                      "validation_issues": issues, "accepted": not issues,
                      "word_count": len(text.split()), "words_per_sentence": len(text.split()) / sentences,
                      "audience": payload["audience"], "manual_review": "pending"}
            record.update({"model_role": payload.get("model_role", "private"),
                "selection": case.get("selection", "unspecified"),
                "payload_sha256": hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
                "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
                "temperature": 0, "max_tokens": client.max_tokens,
                "delivered_source": "local_llm" if not issues else "deterministic_fallback",
                "delivered_text": text if not issues else fallback(payload)})
        except Exception as exc:
            record = {"case_index": i, "accepted": False, "error": type(exc).__name__}
        records.append(record)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2) + "\n")
        print(f"Case {i}: accepted={record['accepted']} issues={record.get('validation_issues', record.get('error'))}", flush=True)


if __name__ == "__main__":
    main()
