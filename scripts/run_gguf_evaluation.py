#!/usr/bin/env python3
"""Evaluate the local llama.cpp GGUF builds on the held-out benchmark split."""

import argparse
import json
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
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


def request_json(url: str, body: dict | None = None, timeout: int = 10) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def parse_label(text: str) -> int | None:
    match = re.fullmatch(r"\s*([01])\s*", text)
    return int(match.group(1)) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS)[:4],
                        help="Model aliases; default runs all four quantized builds")
    parser.add_argument("--include-f16", action="store_true",
                        help="Include both FP16 builds (high memory use; may not fit this Mac)")
    parser.add_argument("--limit", type=int, default=30,
                        help="Random held-out examples per model; use 0 for all (default: 30)")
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
    if args.limit < 0:
        parser.error("--limit must be 0 or greater")
    if not args.server.exists():
        parser.error(f"llama-server not found: {args.server}; install llama.cpp or pass --server")

    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    eval_ids = set(json.loads(args.split.read_text())["ids"])
    rows = [r for r in rows if r["id"] in eval_ids]
    if args.limit:
        rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))
    if not rows:
        parser.error("No held-out rows selected; check the input and split files")

    base = f"http://127.0.0.1:{args.port}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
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
            for i, row in enumerate(rows, 1):
                body = {
                    "model": alias,
                    "messages": [{"role": "user", "content": row["prompt"]}],
                    "temperature": 0,
                    "top_p": 1,
                    "max_tokens": args.max_tokens,
                    "seed": args.seed,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                response = request_json(base + "/v1/chat/completions", body, timeout=600)
                raw = response["choices"][0]["message"].get("content", "")
                pred = parse_label(raw)
                results.append({"id": row["id"], "dataset": row["dataset"], "gold_label": int(row["label"]),
                                "raw_response": raw, "predicted_label": pred,
                                "correct": pred == int(row["label"]) if pred is not None else None,
                                "model": alias, "model_file": str(model), "seed": args.seed})
                print(f"[{alias} {i}/{len(rows)}] {row['id']}: {raw!r} -> {pred}", flush=True)

            out = args.output_dir / f"{alias}.jsonl"
            out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in results))
            parsed = [x for x in results if x["predicted_label"] is not None]
            confusion = Counter((x["gold_label"], x["predicted_label"]) for x in parsed)
            summary = {
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "model": alias,
                "model_file": str(model), "selection": "fixed held-out IDs; seeded random sample" if args.limit else "all held-out IDs",
                "seed": args.seed, "examples": len(rows), "parsed": len(parsed),
                "parse_errors": len(results) - len(parsed),
                "accuracy_over_all": sum(x["correct"] is True for x in results) / len(results),
                "accuracy_over_parsed": sum(x["correct"] is True for x in parsed) / len(parsed) if parsed else None,
                "confusion_gold_rows_predicted_columns": {f"gold_{g}_pred_{p}": confusion[(g, p)] for g in (0, 1) for p in (0, 1)},
                "temperature": 0, "max_tokens": args.max_tokens,
                "elapsed_seconds": round(time.monotonic() - start, 2), "predictions_file": str(out),
            }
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
