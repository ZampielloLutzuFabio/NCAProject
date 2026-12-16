# Does Quantization Affect LLM-as-a-Judge Accuracy for Code Generation?

This repository contains the code and benchmark data for a controlled study of how post-training weight quantization affects an LLM's ability to judge whether a Java implementation is correct. The study compares Qwen3-8B and Mistral-7B-Instruct-v0.3 at F16, Q4_K_M, and Q2_K precision. Every configuration receives the same prompts and evaluation examples.

The final evaluation uses a seeded, label-balanced sample of 1,000 held-out examples (500 correct and 500 incorrect) from MBPP-Java, HumanEval-Java, and CoderEval. Inference is local through llama.cpp, with greedy decoding and a grammar that restricts each answer to `0` or `1`. The analysis reports positive-class F1, precision, recall, paired bootstrap confidence intervals, paired F1 permutation tests, and Holm-adjusted p-values.

## Contents

| Path | Purpose |
|---|---|
| `data/source/test_set.json` | Source benchmark records used by the study. |
| `data/processed/` | Generated normalized JSONL benchmark and its dataset/label summary; recreated during setup. |
| `data/quantization_split/` | Generated calibration/evaluation IDs, label-free calibration prompts, and split summary; recreated during setup. |
| `scripts/prepare_test_set.py` | Validate and normalize the source benchmark. |
| `scripts/make_quantization_split.py` | Create the label-blind calibration and held-out split. |
| `scripts/render_calibration_prompts.py` | Render calibration prompts in each model's chat format. |
| `scripts/quantize_model.sh` | Convert a model to F16 GGUF, compute an importance matrix, and create Q4_K_M and Q2_K GGUF files. |
| `scripts/run_gguf_evaluation.py` | Run local, paired inference and save predictions, summaries, and metric charts. |
| `scripts/analyze_paired_uncertainty.py` | Compare each quantized model with its F16 baseline and estimate uncertainty. |

Only the original benchmark file under `data/source/` is tracked in Git. Processed benchmark files, split files, model checkpoints, generated GGUF files, the llama.cpp checkout, and evaluation outputs are local artifacts and are excluded from Git. The commands below recreate the generated files. The source benchmark is included in the repository.

## Requirements

The documented setup targets macOS and uses Homebrew, `uv`, and a local CPU inference workflow. You will need several gigabytes of storage per checkpoint and GGUF file; model downloads and conversion require additional free space. Inference is CPU-only in the supplied runner and can take many hours per configuration.

Install the tools:

```sh
brew install llama.cpp
brew install uv
```

Create the Python environment and clone the llama.cpp revision used by this project:

```sh
uv venv .venv
git clone https://github.com/ggml-org/llama.cpp.git tools/llama.cpp-src
git -C tools/llama.cpp-src checkout b1b770d90d94cad9e9ea5b993bdbc383a522fb28
uv pip install --python .venv/bin/python \
  -r tools/llama.cpp-src/requirements/requirements-convert_hf_to_gguf.txt
```

The converter dependencies provide the `hf` download command and the Transformers tokenizer used to render Qwen calibration prompts. If your environment does not expose `hf` after installing the requirements, install Hugging Face Hub into the project environment:

```sh
uv pip install --python .venv/bin/python huggingface_hub transformers sentencepiece
```

## Download the pinned model checkpoints

The study used these fixed Hugging Face revisions:

| Model | Repository | Revision |
|---|---|---|
| Qwen3-8B | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Mistral-7B-Instruct-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` |

Download them to the paths expected by the scripts:

```sh
mkdir -p models
./.venv/bin/hf download Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --local-dir models/Qwen3-8B

./.venv/bin/hf download mistralai/Mistral-7B-Instruct-v0.3 \
  --revision c170c708c41dac9275d15a8fff4eca08d52bab71 \
  --local-dir models/Mistral-7B-Instruct-v0.3
```

If Hugging Face requires authentication to download a checkpoint, authenticate with `./.venv/bin/hf auth login` and retry. Keep the downloaded model directories at the paths shown above, or adjust the commands and script arguments consistently.

## Recreate the data preparation and calibration split

Run commands from the repository root. Normalize the included benchmark and create the deterministic split:

```sh
./.venv/bin/python scripts/prepare_test_set.py
./.venv/bin/python scripts/make_quantization_split.py \
  --calibration-size 1024 --seed 42
```

The split selects calibration examples proportionally by dataset, without using their labels. It reserves 1,024 calibration examples and 4,617 held-out examples. The calibration labels are not supplied to the quantizer. The saved IDs are used to keep calibration and evaluation membership fixed.

Render the calibration prompts in each model's format:

```sh
./.venv/bin/python scripts/render_calibration_prompts.py \
  --model-dir models/Qwen3-8B --disable-thinking \
  --output artifacts/gguf/calibration/qwen3_prompts.txt

./.venv/bin/python scripts/render_calibration_prompts.py \
  --model-dir models/Mistral-7B-Instruct-v0.3 --mistral-instruct \
  --output artifacts/gguf/calibration/mistral_prompts.txt
```

The initial study calibration used 16 chunks of 2,048 tokens for each model because of local CPU runtime constraints. This is the default in the quantization script; the `CALIBRATION_CHUNKS` environment variable can change the chunk count, but changing it creates different quantized model files and will not exactly reproduce the reported experiment.

## Convert and quantize the models

For each model, the script converts the pinned Hugging Face checkpoint to F16 GGUF, calculates an importance matrix from the label-free rendered prompts, and creates Q4_K_M and Q2_K directly from that F16 file. Run:

```sh
scripts/quantize_model.sh models/Qwen3-8B Qwen3-8B \
  artifacts/gguf/calibration/qwen3_prompts.txt

scripts/quantize_model.sh models/Mistral-7B-Instruct-v0.3 \
  Mistral-7B-Instruct-v0.3 \
  artifacts/gguf/calibration/mistral_prompts.txt
```

The script uses `llama-imatrix` and `llama-quantize` from the Homebrew llama.cpp installation and the converter from the pinned source checkout. The quantized files are written under `artifacts/gguf/`; F16 files are under `artifacts/gguf/f16/`. The reported Q2_K files average about 3.0–3.2 bits per weight because the format mixes tensor types.

## Run the final 1,000-example evaluation

The evaluation script starts a local `llama-server` for one model at a time, uses CPU inference, and stops the server before starting the next model. Run all four quantized versions and both F16 baselines on the same seeded label-balanced sample:

```sh
./.venv/bin/python scripts/run_gguf_evaluation.py \
  --include-f16 \
  --limit 1000 \
  --seed 42 \
  --output-dir results/gguf_final1000 \
  --server "$(brew --prefix llama.cpp)/bin/llama-server"
```

The run produces one JSONL prediction file and one summary JSON file per model configuration. It also produces SVG comparison charts for F1, precision, and recall. The script runs configurations sequentially and defaults to six CPU threads, a 4,096-token context, and at most 32 generated tokens. F16 inference is substantially slower than quantized inference; allow many hours for the complete six-configuration run.

The `--limit 1000` sample contains 500 examples from each reference-label class and is selected from the held-out IDs using seed 42. This is label-balanced, not balanced across datasets. To evaluate the full 4,617-example held-out split instead, use `--limit 0` and write to a separate output directory:

```sh
./.venv/bin/python scripts/run_gguf_evaluation.py \
  --include-f16 --limit 0 --seed 42 \
  --output-dir results/gguf_full \
  --server "$(brew --prefix llama.cpp)/bin/llama-server"
```

For a small pilot balanced across each dataset-by-label group, use `--per-stratum N`; for example, `--per-stratum 50` evaluates 300 examples total. Do not pass `--limit` together with `--per-stratum`.

## Analyze paired uncertainty

After all six prediction files have been created, run:

```sh
./.venv/bin/python scripts/analyze_paired_uncertainty.py \
  --input-dir results/gguf_final1000 \
  --bootstrap 10000 \
  --permutations 10000 \
  --seed 42
```

The script requires matching task IDs in every quantized/F16 pair. It reports changes as quantized minus F16 for positive-class F1, precision, and recall. Bootstrap resampling preserves both the task pairing and the 500/500 label balance and gives 95% confidence intervals. Paired permutation tests assess F1 differences; Holm correction adjusts the four F1 p-values. Results are saved to `results/gguf_final1000/paired_uncertainty.json`.

## Output and reproducibility notes

Generated model files, processed data, split manifests, predictions, summaries, charts, and uncertainty results are local and ignored by Git. Preserve the same data split, model revisions, prompt format, quantization settings, inference parameters, and sampled task IDs when comparing runs. The model revisions, llama.cpp revision, quantization formats, and calibration settings used for the reported experiment are documented above.

The final experiment used a label-balanced 1,000-example subset, two models, three precision configurations, and Java benchmarks. Results should not be assumed to generalize to other models, programming languages, label distributions, or hardware. The paired analysis tests each quantized configuration against its own F16 baseline; it does not perform a separate interaction test comparing quantization effects across models or levels.
