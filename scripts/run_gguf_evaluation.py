#!/usr/bin/env python3
"""Run paired binary-judgment inference with local llama.cpp GGUF models.

The script loads the held-out IDs, optionally draws one seeded random sample
(either a fixed total or a fixed count per dataset x gold-label stratum), then
runs each selected model sequentially through a local ``llama-server``. Every
model receives the same examples and prompt. Generation is greedy and uses a
GBNF grammar that restricts responses to ``0`` or ``1``. Raw outputs are
retained in JSONL, while summaries report binary precision, recall, and F1.

By default it evaluates the four quantized variants on 1,000 examples. Add
``--include-f16`` for the two FP16 baselines, or ``--limit 0`` for the full
held-out split. By default, it samples 1,000 examples balanced across labels.
Outputs are written to
``results/gguf`` unless ``--output-dir`` is specified. See ``--help`` for all
options. Inference uses CPU only (zero GPU layers), six threads by default,
and the server executable supplied through ``--server``.
"""

import argparse
import json
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

MODELS = {
    "qwen3_q4": Path("artifacts/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf"),
    "qwen3_q2": Path("artifacts/gguf/Qwen3-8B/Qwen3-8B-Q2_K.gguf"),
    "mistral_q4": Path("artifacts/gguf/Mistral-7B-Instruct-v0.3/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf"),
    "mistral_q2": Path("artifacts/gguf/Mistral-7B-Instruct-v0.3/Mistral-7B-Instruct-v0.3-Q2_K.gguf"),
    "qwen3_f16": Path("artifacts/gguf/f16/Qwen3-8B-f16.gguf"),
    "mistral_f16": Path("artifacts/gguf/f16/Mistral-7B-Instruct-v0.3-f16.gguf"),
}
LABEL_GRAMMAR = 'root ::= "0" | "1"'


def request_json(url: str, body: dict | None = None, timeout: int = 10) -> dict:
    """Send a JSON HTTP request to llama-server and decode its JSON response."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def parse_label(text: str) -> int | None:
    """Accept only a complete binary response; never extract a label from prose."""
    match = re.fullmatch(r"\s*([01])\s*", text)
    return int(match.group(1)) if match else None


def save_metrics_charts(output_dir: Path) -> list[Path]:
    """Write one vertical-bar SVG chart for each metric."""
    summaries = []
    for path in sorted(output_dir.glob("*.summary.json")):
        summary = json.loads(path.read_text())
        if all(metric in summary for metric in ("f1", "precision", "recall")):
            summaries.append(summary)
    paths = []
    width = max(720, 150 * len(summaries) + 100)
    height, left, right, top, bottom = 500, 70, 30, 65, 105
    plot_height = height - top - bottom
    for metric, color in (("f1", "#4e79a7"), ("precision", "#f28e2b"), ("recall", "#59a14f")):
        elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="{width/2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">{metric.title()} by model</text>',
        ]
        for tick in range(0, 11, 2):
            y = top + plot_height * (1 - tick / 10)
            elements.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>')
            elements.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{tick/10:.1f}</text>')
        slot = (width - left - right) / max(1, len(summaries))
        bar_width = min(70, slot * 0.58)
        for i, summary in enumerate(summaries):
            value = max(0.0, min(1.0, float(summary[metric])))
            x = left + slot * (i + 0.5) - bar_width / 2
            bar_height = plot_height * value
            y = top + plot_height - bar_height
            elements.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}"/>')
            elements.append(f'<text x="{x+bar_width/2:.1f}" y="{y-7:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12">{value:.3f}</text>')
            label = summary["model"]
            elements.append(f'<text x="{x+bar_width/2:.1f}" y="{top+plot_height+20}" text-anchor="end" transform="rotate(-35 {x+bar_width/2:.1f} {top+plot_height+20})" font-family="sans-serif" font-size="12">{label}</text>')
        elements.append('</svg>')
        path = output_dir / f"{metric}_comparison.svg"
        path.write_text("\n".join(elements) + "\n")
        paths.append(path)
    return paths


def main() -> None:
    """Select held-out rows, run each server/model, and save predictions/metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS)[:4],
                        help="Model aliases; default runs all four quantized builds")
    parser.add_argument("--include-f16", action="store_true",
                        help="Include both FP16 builds (high memory use; may not fit this Mac)")
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument("--limit", type=int, default=None,
                              help="Random held-out examples total; default: 1000 balanced by label; use 0 for all")
    sample_group.add_argument("--per-stratum", type=int,
                              help="Examples from each dataset x reference-label group, e.g. 2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output-dir", type=Path, default=Path("results/gguf"))
    parser.add_argument("--split", type=Path, default=Path("data/quantization_split/evaluation_ids.json"))
    parser.add_argument("--input", type=Path, default=Path("data/processed/test_set.jsonl"))
    parser.add_argument("--server", type=Path, default=Path("/opt/homebrew/opt/llama.cpp/bin/llama-server"))
    args = parser.parse_args()
    aliases = args.models + (["qwen3_f16", "mistral_f16"] if args.include_f16 else [])
    limit = 1000 if args.limit is None and args.per_stratum is None else args.limit
    if limit is not None and limit < 0:
        parser.error("--limit must be 0 or greater")
    if args.per_stratum is not None and args.per_stratum < 1:
        parser.error("--per-stratum must be at least 1")
    if not args.server.exists():
        parser.error(f"llama-server not found: {args.server}; install llama.cpp or pass --server")

    # Select the shared held-out sample once, before looping over models, so
    # every configuration is compared on identical task IDs.
    # Load the canonical examples and restrict inference to the saved held-out IDs.
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    eval_ids = set(json.loads(args.split.read_text())["ids"])
    rows = [r for r in rows if r["id"] in eval_ids]
    if args.per_stratum is not None:
        groups = defaultdict(list)
        for row in rows:
            groups[(row["dataset"], int(row["label"]))].append(row)
        rng = random.Random(args.seed)
        selected = []
        for key in sorted(groups):
            if len(groups[key]) < args.per_stratum:
                parser.error(f"Not enough held-out examples in {key}: {len(groups[key])}")
            selected.extend(rng.sample(groups[key], args.per_stratum))
        rows = selected
        selection_description = f"seeded random sample of {args.per_stratum} per dataset x gold-label stratum"
    elif limit:
        groups = defaultdict(list)
        for row in rows:
            groups[int(row["label"])].append(row)
        if limit % 2:
            parser.error("--limit must be even when sampling a label-balanced set")
        per_label = limit // 2
        for label in (0, 1):
            if len(groups[label]) < per_label:
                parser.error(f"Not enough held-out examples with label {label} for --limit {limit}")
        rng = random.Random(args.seed)
        rows = rng.sample(groups[0], per_label) + rng.sample(groups[1], per_label)
        selection_description = f"seeded random sample balanced by reference label ({per_label} each)"
    else:
        selection_description = "all held-out IDs"
    if not rows:
        parser.error("No held-out rows selected; check the input and split files")

    base = f"http://127.0.0.1:{args.port}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Start one model at a time to avoid overlapping model memory on the laptop.
    for alias in aliases:
        model = MODELS[alias]
        if not model.exists():
            raise SystemExit(f"Missing model file: {model}")
        print(f"\nLoading {alias}: {model}", flush=True)
        server = subprocess.Popen(
            [str(args.server), "-m", str(model), "--host", "127.0.0.1", "--port", str(args.port),
             "--ctx-size", str(args.ctx_size), "--n-gpu-layers", "0", "--threads", "6"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            # Wait for the model to load and the local HTTP service to become healthy.
            for _ in range(900):
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited while loading {alias} (code {server.returncode})")
                try:
                    request_json(base + "/health", timeout=2)
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(2)
            else:
                raise TimeoutError(f"Timed out loading {alias}")

            start = time.monotonic()
            results = []
            # Score every row with the same deterministic decoding and binary grammar.
            for i, row in enumerate(rows, 1):
                # Keep decoding and the binary-only output grammar fixed per model.
                body = {
                    "model": alias,
                    "messages": [{"role": "user", "content": row["prompt"]}],
                    "temperature": 0,
                    "top_p": 1,
                    "max_tokens": args.max_tokens,
                    "seed": args.seed,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "grammar": LABEL_GRAMMAR,
                }
                response = request_json(base + "/v1/chat/completions", body, timeout=600)
                raw = response["choices"][0]["message"].get("content", "")
                pred = parse_label(raw)
                results.append({"id": row["id"], "dataset": row["dataset"], "gold_label": int(row["label"]),
                                "raw_response": raw, "predicted_label": pred,
                                "model": alias, "model_file": str(model), "seed": args.seed})
                print(f"[{alias} {i}/{len(rows)}] {row['id']}: {raw!r} -> {pred}", flush=True)

            # Save raw responses first; summaries can be recomputed from these records.
            out = args.output_dir / f"{alias}.jsonl"
            out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in results))
            # Invalid responses do not predict the positive class, so they count
            # as false negatives when the reference label is positive.
            true_positives = sum(
                x["gold_label"] == 1 and x["predicted_label"] == 1 for x in results
            )
            false_positives = sum(
                x["gold_label"] == 0 and x["predicted_label"] == 1 for x in results
            )
            false_negatives = sum(
                x["gold_label"] == 1 and x["predicted_label"] != 1 for x in results
            )
            precision = (
                true_positives / (true_positives + false_positives)
                if true_positives + false_positives else 0.0
            )
            recall = (
                true_positives / (true_positives + false_negatives)
                if true_positives + false_negatives else 0.0
            )
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            summary = {
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "model": alias,
                "model_file": str(model), "selection": selection_description,
                "selection_details": {"examples": len(rows), "seed": args.seed,
                                      "per_stratum": args.per_stratum},
                "seed": args.seed, "examples": len(rows),
                "f1": f1, "precision": precision, "recall": recall,
                "temperature": 0, "max_tokens": args.max_tokens,
                "output_constraint": LABEL_GRAMMAR,
                "elapsed_seconds": round(time.monotonic() - start, 2), "predictions_file": str(out),
            }
            out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            chart_paths = save_metrics_charts(args.output_dir)
            summary["chart_files"] = [str(path) for path in chart_paths]
            out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary, indent=2), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
