"""Evaluate real local generations on the CLI's preselected cases.

Raw generations remain in ignored auditor results for manual semantic review.
Automated checks cannot establish factual faithfulness or formal privacy.
"""
import argparse
import json
from pathlib import Path
import re

from .language import LocalClient, validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/llm-evaluation.json"))
    args = parser.parse_args()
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
        except Exception as exc:
            record = {"case_index": i, "accepted": False, "error": type(exc).__name__}
        records.append(record)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2) + "\n")
        print(f"Case {i}: accepted={record['accepted']} issues={record.get('validation_issues', record.get('error'))}", flush=True)


if __name__ == "__main__":
    main()
