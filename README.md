# Does Quantization Affect LLM-as-a-Judge Accuracy for Code Generation?

Neural Code Analysis 2026 project. The experiment studies whether reducing model weight precision changes an LLM's accuracy when judging whether a candidate Java implementation is correct.

**Team member:** Fabio Fabrizio Zampiello Lutzu  
**Models:** Qwen3-8B and Mistral-7B-Instruct-v0.3  

## Project and evaluation overview

The benchmark contains 5,641 Java examples from MBPP-Java (2,501), HumanEval-Java (1,625), and CoderEval (1,515). Its labels are `0` for incorrect code and `1` for correct code. Overall there are 4,004 label-0 examples and 1,637 label-1 examples.

The study compares each model's F16 baseline with Q4\_K\_M and Q2\_K versions. The evaluator gives every configuration the same prompt and held-out task IDs. Each response must be exactly `0` or `1`; correctness is scored against the benchmark label, and unexpected responses count as parse errors and as incorrect in overall accuracy.

The split reserves 1,024 label-blind examples as a calibration pool and 4,617 examples for held-out evaluation. The calibration pool was sampled proportionally across datasets using seed 42; the labels were not used in selection or supplied to the quantizer. Because local CPU matrix generation was slow, the initial importance matrix used 16 chunks of 2,048 tokens from the rendered calibration prompts, rather than all calibration text.

## Setup on a new machine

The large model checkpoints, GGUF artifacts, llama.cpp source, and results are excluded from Git. A fresh checkout therefore needs those local assets before it can reproduce model conversion or inference. The commands below assume macOS, Homebrew, and `uv`.

```sh
brew install llama.cpp
uv venv .venv
git clone https://github.com/ggml-org/llama.cpp.git tools/llama.cpp-src
git -C tools/llama.cpp-src checkout b1b770d90d94cad9e9ea5b993bdbc383a522fb28
uv pip install --python .venv/bin/python \
  -r tools/llama.cpp-src/requirements/requirements-convert_hf_to_gguf.txt
```

Download the pinned model revisions with Hugging Face's `hf` CLI (the files are several gigabytes each):

```sh
./.venv/bin/hf download Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --local-dir models/Qwen3-8B

./.venv/bin/hf download mistralai/Mistral-7B-Instruct-v0.3 \
  --revision c170c708c41dac9275d15a8fff4eca08d52bab71 \
  --local-dir models/Mistral-7B-Instruct-v0.3
```

The local llama.cpp binaries should match the pinned source revision for exact reproduction. The current quantization and evaluation scripts call the Homebrew-installed `llama-imatrix`, `llama-quantize`, and `llama-server` binaries; check their version/commit before running on another machine.

## Models and quantization

The checkpoints are pinned to these Hugging Face revisions:

| Model | Hugging Face ID | Revision |
|---|---|---|
| Qwen3-8B | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Mistral-7B-Instruct-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` |

Both models were converted to F16 GGUF with the same pinned llama.cpp source revision (`b1b770d90d94cad9e9ea5b993bdbc383a522fb28`). Each model's Q4\_K\_M and Q2\_K variants were quantized directly from its F16 GGUF using the same llama.cpp quantizer. Q2\_K is a 2-bit-class format; the quantizer reports average sizes of 3.20 bits per weight for Qwen and 3.00 for Mistral because tensor types are mixed.

The complete revisions, settings, matrix counts, and quantizer size reports are in [`data/quantization_split/quantization_run_manifest.json`](data/quantization_split/quantization_run_manifest.json). Model checkpoints and GGUF files are local, large artifacts excluded from Git.

## Directory guide

| Path | Contents |
|---|---|
| `data/source/` | Original downloaded benchmark JSON. |
| `data/processed/` | Normalized JSONL benchmark and dataset/label summary. |
| `data/quantization_split/` | Calibration/evaluation IDs, prompt-only calibration text, split counts, and quantization manifest. |
| `scripts/` | Data preparation, split creation, calibration prompt rendering, model quantization, and GGUF evaluation code. |
| `models/` | Downloaded Hugging Face checkpoints, pinned to the revisions above; ignored by Git. |
| `artifacts/gguf/` | F16 GGUFs, importance matrices, Q4\_K\_M and Q2\_K GGUFs; ignored by Git. |
| `tools/llama.cpp-src/` | Pinned llama.cpp source used by the Hugging Face-to-GGUF converter; ignored by Git. |
| `results/` | Raw per-example predictions and summaries; ignored by Git. |

## Scripts and how to use them

Run commands from the project root.

### 1. Prepare the benchmark

`scripts/prepare_test_set.py` validates source records and binary labels, creates stable IDs and canonical prompts, writes normalized JSONL, and saves a dataset/label summary.

```sh
./.venv/bin/python scripts/prepare_test_set.py
```

Defaults are `data/source/test_set.json` to `data/processed/test_set.jsonl`.

### 2. Create or regenerate the calibration split

`scripts/make_quantization_split.py` samples calibration IDs proportionally by dataset, without consulting labels. It writes calibration IDs, held-out evaluation IDs, a prompt-only calibration text file, and a split summary.

```sh
./.venv/bin/python scripts/make_quantization_split.py --calibration-size 1024 --seed 42
```

This regenerates files in `data/quantization_split/`; preserve the saved IDs once an experiment has started so every configuration stays paired on the same examples.

### 3. Render calibration prompts

`scripts/render_calibration_prompts.py` selects the fixed calibration IDs and wraps their prompts in each model's chat format. Labels are omitted.

```sh
./.venv/bin/python scripts/render_calibration_prompts.py \
  --model-dir models/Qwen3-8B --disable-thinking \
  --output artifacts/gguf/calibration/qwen3_prompts.txt

./.venv/bin/python scripts/render_calibration_prompts.py \
  --model-dir models/Mistral-7B-Instruct-v0.3 --mistral-instruct \
  --output artifacts/gguf/calibration/mistral_prompts.txt
```

### 4. Convert and quantize a model

`scripts/quantize_model.sh` converts one Hugging Face checkpoint to F16 GGUF, computes its importance matrix from rendered calibration prompts, and creates Q4\_K\_M and Q2\_K files directly from that F16 source. It uses the local llama.cpp source and Homebrew `llama-imatrix`/`llama-quantize` binaries. CPU matrix generation defaults to 16 chunks; set `CALIBRATION_CHUNKS` to change this.

```sh
scripts/quantize_model.sh models/Qwen3-8B Qwen3-8B \
  artifacts/gguf/calibration/qwen3_prompts.txt

scripts/quantize_model.sh models/Mistral-7B-Instruct-v0.3 Mistral-7B-Instruct-v0.3 \
  artifacts/gguf/calibration/mistral_prompts.txt
```

### 5. Evaluate GGUF builds locally

`scripts/run_gguf_evaluation.py` selects the held-out sample once, then launches and stops a local `llama-server` for each model in sequence. It uses greedy decoding (`temperature=0`) and a GBNF constraint that allows only `0` or `1`. Raw responses are retained; summaries include accuracy, parse errors, confusion matrix, per-dataset counts/accuracy, and an accuracy estimate weighted to the full held-out dataset/label distribution.

Small balanced pilot: two examples from each dataset x label group (12 examples total) across the four quantized variants and both F16 baselines:

```sh
./.venv/bin/python scripts/run_gguf_evaluation.py \
  --per-stratum 2 --include-f16 --output-dir results/gguf_pilot12
```

The completed 300-example balanced pilot used 50 examples per dataset x label group:

```sh
./.venv/bin/python scripts/run_gguf_evaluation.py \
  --per-stratum 50 --include-f16 --output-dir results/gguf_midway300 --port 8081
```

Use `--port` if the default local port 8080 is busy. `--include-f16` adds both F16 baselines. To run the full 4,617-example held-out set, use `--limit 0`; save it to a new output directory, for example `--output-dir results/gguf_full`. FP16 inference is slow on the current CPU setup, so estimate runtime before starting the full run.

### OpenRouter status

The evaluator described above currently uses a local `llama-server`; it does not yet call the OpenRouter API. The final project plan is to use OpenRouter for final inference, but the API runner and availability of the exact model/precision variants still need to be confirmed before that workflow can replace the local one.

## Results to date

### Initial historical MLX smoke test

The early Qwen3-8B MLX 4-bit smoke test used 30 examples balanced across dataset and label groups. It achieved 25/30 (83.3%) with no parse errors. It is retained in `results/qwen3_8b_4bit_smoke.*` for historical reference, not as an F16 baseline or part of the shared llama.cpp comparison.

### Current 300-example constrained pilot

All six configurations were run on the same 300 held-out examples with zero parse errors. The sample is intentionally balanced, so the balanced accuracy is an average over equally represented dataset/label groups. The weighted estimate adjusts to the actual held-out group proportions.

| Model | Balanced accuracy | Weighted held-out estimate |
|---|---:|---:|
| Qwen3-8B F16 | 68.3% | 75.6% |
| Qwen3-8B Q4\_K\_M | 68.0% | 74.4% |
| Qwen3-8B Q2\_K | 60.0% | 70.5% |
| Mistral-7B-Instruct-v0.3 F16 | 57.3% | 39.3% |
| Mistral-7B-Instruct-v0.3 Q4\_K\_M | 56.0% | 37.3% |
| Mistral-7B-Instruct-v0.3 Q2\_K | 52.3% | 32.4% |

The pilot took about 7.8 hours of aggregate inference on the current machine. It is preliminary: 50 examples per stratum are not enough to establish statistical significance. The full per-example outputs and summaries are under `results/gguf_midway300/`; 12-example constrained pilot results are under `results/gguf_pilot12/`. Unconstrained exploratory runs are under `results/gguf/` and should not be compared directly with constrained runs.

## Analysis and next steps

Treat correctness as a binary outcome per task. Compare each quantized build against its own F16 baseline using the same task IDs; report overall and per-dataset results, parse errors, confusion matrices, and uncertainty. The current temperature-0 setup is deterministic, so repeated identical runs add little. A stochastic repeated-run study would require fixed task IDs, varied seeds, and task-clustered analysis.

Remaining work: confirm and implement the OpenRouter workflow, complete the full held-out evaluation, analyze paired disagreements and uncertainty, manually audit a sample of judgments, and write the final report by 16 December 2026.
