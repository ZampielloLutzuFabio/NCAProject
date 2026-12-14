#!/usr/bin/env python3
"""Compare quantized GGUF predictions with their F16 baselines."""

import argparse
import json
import random
from pathlib import Path

PAIRS = [
    ("qwen3_q4", "qwen3_f16"),
    ("qwen3_q2", "qwen3_f16"),
    ("mistral_q4", "mistral_f16"),
    ("mistral_q2", "mistral_f16"),
]


def load(path):
    """Read predictions indexed by task ID."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate task IDs in {path}")
    return result


def scores(rows):
    """Compute positive-class (label 1) precision, recall, and F1."""
    tp = sum(g == 1 and p == 1 for g, p in rows)
    fp = sum(g == 0 and p == 1 for g, p in rows)
    fn = sum(g == 1 and p != 1 for g, p in rows)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"f1": f1, "precision": precision, "recall": recall}


def compare(q_rows, f_rows, bootstrap_n, permutation_n, rng):
    """Return paired bootstrap intervals and a paired F1 permutation p-value."""
    if set(q_rows) != set(f_rows):
        raise ValueError("The two model files must contain the same task IDs")
    ids = sorted(q_rows)
    data = []
    for task_id in ids:
        q, f = q_rows[task_id], f_rows[task_id]
        if int(q["gold_label"]) != int(f["gold_label"]):
            raise ValueError(f"Reference labels differ for task {task_id}")
        data.append((int(q["gold_label"]), q["predicted_label"], f["predicted_label"]))

    q_score = scores([(g, q) for g, q, _ in data])
    f_score = scores([(g, f) for g, _, f in data])
    delta = {name: q_score[name] - f_score[name] for name in q_score}

    # Resample within each gold-label group, preserving the 500/500 design.
    by_label = {label: [row for row in data if row[0] == label] for label in (0, 1)}
    boot = {name: [] for name in delta}
    for _ in range(bootstrap_n):
        sample = [rng.choice(by_label[label]) for label in (0, 1)
                  for _ in range(len(by_label[label]))]
        qs = scores([(g, q) for g, q, _ in sample])
        fs = scores([(g, f) for g, _, f in sample])
        for name in boot:
            boot[name].append(qs[name] - fs[name])
    intervals = {}
    for name, values in boot.items():
        values.sort()
        intervals[name] = [values[int(.025 * bootstrap_n)], values[int(.975 * bootstrap_n)]]

    # Swap model predictions within each task to test the null of equal F1.
    observed = abs(delta["f1"])
    at_least_as_extreme = 0
    for _ in range(permutation_n):
        q_perm, f_perm = [], []
        for gold, q_pred, f_pred in data:
            if rng.random() < .5:
                q_pred, f_pred = f_pred, q_pred
            q_perm.append((gold, q_pred))
            f_perm.append((gold, f_pred))
        difference = abs(scores(q_perm)["f1"] - scores(f_perm)["f1"])
        at_least_as_extreme += difference >= observed
    p_value = (at_least_as_extreme + 1) / (permutation_n + 1)

    return {
        "n": len(data),
        "f1_permutation_p": p_value,
        "metrics": {
            name: {"quantized": q_score[name], "f16": f_score[name],
                   "delta": delta[name], "paired_bootstrap_95_ci": intervals[name]}
            for name in delta
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results/gguf_final1000"))
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.permutations < 1:
        parser.error("--bootstrap and --permutations must be positive")

    results = []
    for i, (quantized, baseline) in enumerate(PAIRS):
        result = compare(load(args.input_dir / f"{quantized}.jsonl"),
                         load(args.input_dir / f"{baseline}.jsonl"),
                         args.bootstrap, args.permutations, random.Random(args.seed + i))
        result["quantized_model"] = quantized
        result["baseline_model"] = baseline
        results.append(result)

    # Holm correction controls false positives across the four F1 comparisons.
    order = sorted(range(len(results)), key=lambda i: results[i]["f1_permutation_p"])
    adjusted, largest = [0] * len(results), 0
    for rank, i in enumerate(order):
        largest = max(largest, (len(results) - rank) * results[i]["f1_permutation_p"])
        adjusted[i] = min(1, largest)
    for i, result in enumerate(results):
        result["f1_holm_adjusted_p"] = adjusted[i]

    output = args.input_dir / "paired_uncertainty.json"
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {output}")
    print("Changes are quantized minus F16; values are positive-class metrics (label 1).")
    for result in results:
        print(f"\n{result['quantized_model']} vs {result['baseline_model']}")
        for name, value in result["metrics"].items():
            lo, hi = value["paired_bootstrap_95_ci"]
            print(f"  {name}: change {value['delta']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
        print(f"  F1 p={result['f1_permutation_p']:.4g}; "
              f"Holm-adjusted p={result['f1_holm_adjusted_p']:.4g}")


if __name__ == "__main__":
    main()
