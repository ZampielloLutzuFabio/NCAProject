# NCAProject

Project repository for Neural Code Analysis.

## First local model smoke test

The first run uses Qwen3-8B's MLX 4-bit conversion on Apple Silicon and evaluates a stratified 30-example sample (five per benchmark and reference label). This is a pipeline smoke test, not the FP16 baseline in the proposal.

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-mlx.txt
.venv/bin/python scripts/run_qwen3_first_test.py
```

Predictions and a summary are written under `results/` (ignored by Git). Use `--per-stratum N` to change the sample size; `--per-stratum 1` runs six examples.

## Shared llama.cpp quantization run

The initial comparison builds Qwen3-8B and Mistral-7B-Instruct-v0.3 as F16 GGUF, then creates `Q4_K_M` and `Q2_K` directly from each F16 file. The exact checkpoint revisions, matrix settings, and quantizer reports are recorded in `data/quantization_split/quantization_run_manifest.json`. Model weights and GGUF outputs are ignored by Git.

To reproduce the label-blind split and prepare each model's chat-formatted prompts:

```sh
.venv/bin/python scripts/make_quantization_split.py
.venv/bin/python scripts/render_calibration_prompts.py --model-dir models/Qwen3-8B --disable-thinking --output artifacts/gguf/calibration/qwen3_prompts.txt
.venv/bin/python scripts/render_calibration_prompts.py --model-dir models/Mistral-7B-Instruct-v0.3 --mistral-instruct --output artifacts/gguf/calibration/mistral_prompts.txt
```

Then run the same converter, 16-chunk CPU importance-matrix settings, and quantizer for both checkpoints:

```sh
scripts/quantize_model.sh models/Qwen3-8B Qwen3-8B artifacts/gguf/calibration/qwen3_prompts.txt
scripts/quantize_model.sh models/Mistral-7B-Instruct-v0.3 Mistral-7B-Instruct-v0.3 artifacts/gguf/calibration/mistral_prompts.txt
```

## Evaluate GGUF models

The evaluation runner starts and stops `llama-server` for each model, uses the same saved held-out IDs and evaluation prompt, and writes per-example predictions plus a summary under `results/gguf/`. It runs all four quantized builds on a seeded 30-example sample by default:

```sh
.venv/bin/python scripts/run_gguf_evaluation.py
```

Run all 4,617 held-out examples with `--limit 0`. Add `--include-f16` to include both FP16 builds (these may exceed available memory on an 18 GB Mac). You can choose particular variants, for example:

```sh
.venv/bin/python scripts/run_gguf_evaluation.py --models qwen3_q4 mistral_q2 --limit 10
```

For a balanced first comparison across every configuration, use two examples from each dataset x gold-label group (12 total) and include the FP16 baselines:

```sh
.venv/bin/python scripts/run_gguf_evaluation.py --per-stratum 2 --include-f16 --output-dir results/gguf_pilot12
```

On the current machine, prior 30-example timings suggest roughly 35 minutes of generation for these 12 examples across all six builds, plus model load time. This is a pipeline pilot only; the per-stratum sample is too small for reliable accuracy conclusions.

Each model runs sequentially so their memory use does not overlap. The benchmark run is separate from the earlier MLX Qwen smoke test.

The runner now uses llama.cpp's GBNF constrained decoding (`root ::= "0" | "1"`) for every model, so each generated answer is limited to one binary label. Scoring still trims outer whitespace and accepts only a full response of exactly `0` or `1`; any unexpected output is a parse error. Raw responses are retained, and parse errors count as incorrect in `accuracy_over_all`. Earlier unconstrained runs remain useful as exploratory results but should not be compared directly with newly constrained runs.

### Analysis protocol

Correctness is a binary outcome per benchmark item. Compare model/precision conditions on the same item IDs, report accuracy and parse errors overall and by benchmark, and retain confusion matrices. The runner's summaries include per-benchmark class counts and accuracy. For the current greedy decoding setting (`temperature=0`), analyze one paired outcome per item and report uncertainty using task-level resampling or paired tests.

For a stochastic robustness study, hold the task set fixed across runs, vary generation seeds, report mean and standard deviation across repetitions, and account for repeated observations of each item with a task-clustered GEE or logistic mixed-effects model. Lecture 8 describes 10 repetitions; first estimate runtime before applying that to the full held-out set. Manually inspect a sample of judgments and invalid-format outputs, while retaining the strict binary scoring rule above.
