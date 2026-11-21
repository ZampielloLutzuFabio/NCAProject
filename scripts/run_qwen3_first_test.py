#!/usr/bin/env python3
"""Run a small stratified Qwen3-8B local smoke test on Apple Silicon with MLX."""

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MODEL = "mlx-community/Qwen3-8B-4bit"
DEFAULT_INPUT = Path("data/processed/test_set.jsonl")
DEFAULT_OUTPUT = Path("results/qwen3_8b_4bit_smoke.jsonl")


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"No examples found in {path}")
    return rows


def stratified_sample(rows: list[dict], per_stratum: int, seed: int) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], int(row["label"]))].append(row)
    rng = random.Random(seed)
    chosen = []
    for key in sorted(groups):
        group = groups[key]
        if len(group) < per_stratum:
            raise ValueError(f"Not enough rows in {key}: {len(group)}")
        chosen.extend(rng.sample(group, per_stratum))
    return chosen


def parse_label(response: str) -> int | None:
    # Accept only a standalone binary answer; preserve anything else as a parse error.
    match = re.fullmatch(r"\s*([01])\s*", response)
    return int(match.group(1)) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--per-stratum", type=int, default=5,
                        help="Examples per dataset x reference-label group (default: 5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.per_stratum < 1:
        parser.error("--per-stratum must be at least 1")

    rows = stratified_sample(load_rows(args.input), args.per_stratum, args.seed)

    try:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:
        raise SystemExit(
            "MLX-LM is not installed. Create the project environment and install "
            "requirements-mlx.txt first."
        ) from exc

    mx.random.seed(args.seed)
    print(f"Loading {args.model} ...", flush=True)
    model, tokenizer = load(args.model)
    results = []
    start = time.monotonic()
    for index, row in enumerate(rows, start=1):
        messages = [{"role": "user", "content": row["prompt"]}]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            verbose=False,
            sampler=make_sampler(temp=0.7, top_p=0.8),
            max_tokens=args.max_tokens,
        )
        predicted = parse_label(response)
        result = {
            "id": row["id"],
            "dataset": row["dataset"],
            "gold_label": int(row["label"]),
            "raw_response": response,
            "predicted_label": predicted,
            "correct": predicted == int(row["label"]) if predicted is not None else None,
            "model": args.model,
            "seed": args.seed,
        }
        results.append(result)
        print(f"[{index}/{len(rows)}] {row['id']}: {response!r} -> {predicted}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")

    parsed = [r for r in results if r["predicted_label"] is not None]
    confusion = Counter((r["gold_label"], r["predicted_label"]) for r in parsed)
    counts = Counter(r["dataset"] for r in results)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_source": "Converted from Qwen/Qwen3-8B to MLX 4-bit; smoke run, not the FP16 baseline.",
        "input": str(args.input),
        "output": str(args.output),
        "selection": {
            "method": "stratified random sample by dataset and reference label",
            "per_stratum": args.per_stratum,
            "seed": args.seed,
            "examples": len(results),
        },
        "generation": {
            "enable_thinking": False,
            "temperature": 0.7,
            "top_p": 0.8,
            "max_tokens": args.max_tokens,
        },
        "answer_scoring": "Trim outer whitespace; accept only a full response of exactly 0 or 1. Explanations and all other text are parse errors.",
        "results": {
            "parsed": len(parsed),
            "parse_errors": len(results) - len(parsed),
            "accuracy_over_all_examples": sum(r["correct"] is True for r in results) / len(results),
            "accuracy_over_parsed_examples": (
                sum(r["correct"] is True for r in parsed) / len(parsed) if parsed else None
            ),
            "confusion_matrix_gold_rows_predicted_columns": {
                "gold_0_pred_0": confusion[(0, 0)],
                "gold_0_pred_1": confusion[(0, 1)],
                "gold_1_pred_0": confusion[(1, 0)],
                "gold_1_pred_1": confusion[(1, 1)],
            },
            "examples_per_dataset": dict(sorted(counts.items())),
            "elapsed_seconds": round(time.monotonic() - start, 2),
        },
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved predictions: {args.output}")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(summary["results"], indent=2))


if __name__ == "__main__":
    main()
