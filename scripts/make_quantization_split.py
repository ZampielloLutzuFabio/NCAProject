#!/usr/bin/env python3
"""Create a reproducible calibration/evaluation split from processed JSONL.

Randomly samples the requested calibration size proportionally across source
datasets, using a fixed seed. Labels do not affect selection. It writes:

* ``calibration_ids.json`` and ``evaluation_ids.json`` for repeatable pairing;
* ``calibration_prompts.txt`` containing prompt text only, with labels omitted;
* ``split_summary.json`` with the split sizes and dataset counts.

Defaults to 1,024 calibration examples and seed 42. The remaining examples are
reserved for held-out evaluation. Use ``--help`` to change input, size, seed,
or output directory.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def proportional_quotas(group_sizes: dict[str, int], total: int) -> dict[str, int]:
    """Allocate an integer sample size across datasets in proportion to size.

    Floors each exact quota, then assigns leftover examples to the datasets
    with the largest fractional remainders so the final quotas sum to total.
    """
    denom = sum(group_sizes.values())
    raw = {k: total * n / denom for k, n in group_sizes.items()}
    quotas = {k: int(v) for k, v in raw.items()}
    left = total - sum(quotas.values())
    for key in sorted(raw, key=lambda k: (raw[k] - quotas[k], k), reverse=True)[:left]:
        quotas[key] += 1
    return quotas


def main() -> None:
    """Select the split and write its IDs, prompt-only calibration text, and summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/test_set.jsonl"))
    parser.add_argument("--calibration-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data/quantization_split"))
    args = parser.parse_args()

    # Group only by benchmark source; labels are deliberately not consulted.
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    if not 0 < args.calibration_size < len(rows):
        parser.error("calibration size must be between 1 and the dataset size")
    # Give each dataset a calibration share proportional to its size.
    quotas = proportional_quotas({k: len(v) for k, v in by_dataset.items()}, args.calibration_size)

    rng = random.Random(args.seed)
    calibration = []
    for dataset in sorted(by_dataset):
        calibration.extend(rng.sample(by_dataset[dataset], quotas[dataset]))
    # Reserve every non-calibration ID for the later held-out evaluation.
    cal_ids = {r["id"] for r in calibration}
    evaluation = [r for r in rows if r["id"] not in cal_ids]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    (args.out_dir / "calibration_ids.json").write_text(
        json.dumps({"seed": args.seed, "size": len(calibration), "ids": sorted(cal_ids)}, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "evaluation_ids.json").write_text(
        json.dumps({"size": len(evaluation), "ids": [r["id"] for r in evaluation]}, indent=2) + "\n",
        encoding="utf-8",
    )
    # No reference labels or metadata go into the quantizer input.
    with (args.out_dir / "calibration_prompts.txt").open("w", encoding="utf-8", newline="\n") as f:
        for row in calibration:
            f.write(row["prompt"].strip() + "\n\n")

    summary = {
        "source": str(args.input),
        "seed": args.seed,
        "selection": "random sample proportional to benchmark dataset only; labels were not used",
        "calibration_examples": len(calibration),
        "evaluation_examples": len(evaluation),
        "calibration_by_dataset": dict(Counter(r["dataset"] for r in calibration)),
        "evaluation_by_dataset": dict(Counter(r["dataset"] for r in evaluation)),
        "quantizer_input": "calibration_prompts.txt contains prompt text only; reference labels are excluded",
    }
    (args.out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
