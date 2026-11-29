#!/usr/bin/env python3
"""Normalize the SLMs-as-a-Judge benchmark for this project.

Reads the source JSON list, validates each record and its binary label, then
writes one JSONL row per example. Each row contains a stable example ID,
source provenance, normalized integer label, and the canonical judge prompt.
Also writes ``test_set_summary.json`` with counts by dataset and label.

Defaults:
    Input:  data/source/test_set.json
    Output: data/processed/test_set.jsonl

Run with ``--help`` to override either path. Invalid input aborts the run
rather than leaving a partial processed dataset.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS = (
    "dataset",
    "target_id",
    "implementation_id",
    "description",
    "signature",
    "method",
    "generated_by",
    "output",
    "completion_number",
    "instruction",
)


def render_prompt(record: dict) -> str:
    """Build the shared binary-judgment prompt from one source record."""
    return (
        "You are evaluating a candidate Java implementation. Decide whether it "
        "correctly implements the described function. Return exactly 1 if it is "
        "correct, or exactly 0 if it is incorrect. Return no other text.\n\n"
        f"Description:\n{record['description']}\n\n"
        f"Signature:\n{record['signature']}\n\n"
        f"Candidate implementation:\n{record['method']}\n\n"
        "Judgment:"
    )


def main() -> None:
    """Validate, normalize, and summarize the source benchmark."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=Path("data/source/test_set.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/test_set.jsonl")
    )
    args = parser.parse_args()

    # Load the original list and reject unexpected top-level formats.
    source = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise ValueError("Expected the source JSON to contain a list of records")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    required_failures = []
    # Validate records before writing; malformed inputs invalidate the output.
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        for index, item in enumerate(source):
            if not isinstance(item, dict):
                required_failures.append(f"record {index}: not an object")
                continue
            absent = [key for key in REQUIRED_FIELDS if key not in item]
            if absent:
                required_failures.append(f"record {index}: missing {absent}")
                continue
            label = item["output"].strip()
            if label not in {"0", "1"}:
                required_failures.append(
                    f"record {index} ({item['implementation_id']}): invalid label {label!r}"
                )
                continue
            # Keep stable IDs and source fields so predictions can be traced back.
            record = {
                "id": item["implementation_id"],
                "dataset": item["dataset"],
                "task_id": item["target_id"],
                "language": "java",
                "description": item["description"],
                "signature": item["signature"],
                "candidate_code": item["method"],
                "label": int(label),
                "prompt": render_prompt(item),
                "source_model": item["generated_by"],
                "source_completion_id": item["completion_number"],
                "source_instruction": item["instruction"],
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[(item["dataset"], label)] += 1

    if required_failures:
        args.output.unlink(missing_ok=True)
        raise ValueError("Invalid source data:\n" + "\n".join(required_failures[:20]))

    # Record dataset/label counts alongside the normalized data.
    summary = {
        "source": "https://raw.githubusercontent.com/crupig/llm-trained-as-a-judge-RP/refs/heads/main/SLMs-as-a-judge/data/train_test/test_set.json",
        "record_count": len(source),
        "label_counts": {
            dataset: {"0": counts[(dataset, "0")], "1": counts[(dataset, "1")]}
            for dataset in sorted({dataset for dataset, _ in counts})
        },
        "output_format": "JSONL; label is an integer (0 = incorrect, 1 = correct)",
        "prompt_note": "The prompt field is a canonical prompt generated for this experiment; source_instruction is retained for provenance.",
    }
    summary_path = args.output.with_name("test_set_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(source)} records to {args.output}")
    print(f"Wrote dataset summary to {summary_path}")


if __name__ == "__main__":
    main()
