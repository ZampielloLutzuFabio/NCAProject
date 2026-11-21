# Neural Code Analysis project context

## Project

**Research question:** Does quantization affect LLM-as-a-judge accuracy for code generation?

This is a controlled empirical experiment on whether model quantization changes an LLM's ability to judge whether candidate code correctly solves a programming task.

## Research questions

- **RQ1:** How does quantization affect LLM accuracy when judging whether generated code solves a programming task?
- **RQ2:** Does the effect differ between quantization levels and models?

## Planned methodology

- Evaluate two open-source LLMs: Qwen3-8B and Mistral-7B-Instruct-v0.3.
- Evaluate each model in FP16, INT4, and INT2.
- Reuse the test set from the SLMs-as-a-Judge project at [the source JSON](https://raw.githubusercontent.com/crupig/llm-trained-as-a-judge-RP/refs/heads/main/SLMs-as-a-judge/data/train_test/test_set.json).
- Give each model the task description and candidate implementation, ask for a binary correct/incorrect judgment, and compare predictions to the reference labels.
- Keep benchmark instances and prompt format consistent across model configurations.
- Compare accuracy by configuration and inspect disagreements between FP16 and quantized versions.

## Test set inspection and preparation

- The source contains 5,641 Java examples: 2,501 `mbpp-java`, 1,625 `humaneval-java`, and 1,515 `CoderEval`.
- Source labels are strings `0` (incorrect) and `1` (correct); normalized labels are integers. Overall counts are 4,004 incorrect and 1,637 correct, so the classes are imbalanced.
- The repository keeps the downloaded source at `data/source/test_set.json` and normalized JSONL at `data/processed/test_set.jsonl`. Each normalized row has a stable implementation ID, task and candidate fields, integer reference label, canonical evaluation prompt, and source provenance fields.
- Regenerate the processed file with `python3 scripts/prepare_test_set.py`. Summary counts and format notes are in `data/processed/test_set_summary.json`.
- The source's per-example `instruction` field is retained as provenance, while `prompt` is generated consistently for this experiment.

## First local model run

- The development machine is an Apple M3 Pro MacBook Pro with 18 GB unified memory. The full BF16 weights are too large to fit comfortably, so the initial local smoke test uses `mlx-community/Qwen3-8B-4bit`, converted from `Qwen/Qwen3-8B`.
- This 4-bit run checks the pipeline only; it is not the proposal's FP16 baseline and should not be reported as that condition.
- `scripts/run_qwen3_first_test.py` samples five examples for each benchmark x reference-label group (30 total, seed 42), asks for a binary response with Qwen3 thinking disabled, and writes per-example responses plus an accuracy/parse summary under ignored `results/`.
- Setup and launch commands are in `README.md`; dependencies are listed in `requirements-mlx.txt`.

## Quantization procedure to use

Use the process from `quantization-seminar.pdf` (slides 106-107), consistently for both model families:

1. Download and record the exact Hugging Face checkpoint revision.
2. Pin and record one `llama.cpp` Git commit for all model conversions and quantizations.
3. Convert each checkpoint once to F16 GGUF with `convert_hf_to_gguf.py --outtype f16`.
4. Create the Q4 and Q2 conditions from that same F16 GGUF using `llama-quantize` (planned formats: `Q4_K_M` and `Q2_K`). Do not quantize one quantized file again.
5. Keep conversion/quantizer version and flags the same across models. Run all precision conditions with the same inference engine and evaluation prompt/decoding settings.

The seminar notes that curated calibration data can improve quantization quality and reports better retained accuracy for mixed calibration (random plus code instances) than random-only or code-only in its cited experiment. For this project, use a mixed, representative calibration sample drawn from the provided benchmark itself, as requested. Split it before quantization: reserve 1,024 examples for calibration and hold the remaining examples out for evaluation. Select the calibration subset with a fixed seed, stratified by benchmark dataset only; do not use labels for selection or expose labels to the quantizer. Reuse the exact same calibration IDs for every model and precision, and document that evaluation is on the held-out remainder rather than the full original test set. The seminar recommends quantization up to 4 bits generally; retain Q2 as the project's deliberately aggressive condition and report it separately.

The seminar's sample shell script has spacing/quoting issues and only shows Q4_K_M; apply its intended conversion flow with corrected commands and add the Q2_K condition for this study. Its 2-bit/AQLM section uses a separate algorithm; use the shared llama.cpp quantizer for both models and bit levels for comparability. The local Qwen3 MLX 4-bit smoke run is exploratory; rerun Qwen3 through this shared llama.cpp process before using its measurements in the model/precision comparison.

For the first local quantization run, the calibration source is the same fixed, label-blind set of 1,024 benchmark items, rendered separately with each model's chat template. Because CPU-only calibration-matrix computation is very slow on this laptop, `llama-imatrix` is limited to 16 chunks at a 2,048-token context for this run. Record this as a hardware-driven calibration-coverage limitation; the 1,024 calibration IDs remain disjoint from the 4,617 evaluation IDs.

The initial model builds are complete. Both checkpoints were converted to F16 GGUF and directly quantized to `Q4_K_M` and `Q2_K` with the same llama.cpp commit. The exact checkpoint revisions, output paths, matrix-entry counts, and quantizer size/BPW reports are recorded in `data/quantization_split/quantization_run_manifest.json`. `Q2_K` is a 2-bit-class format; its actual average bits per weight are 3.2 for Qwen3-8B and 3.0 for Mistral-7B-Instruct-v0.3 because the quantizer uses mixed tensor types.

## First deadline: midway reporting — 19 November 2026

Complete the following for the midway report:

1. Review relevant literature.
2. Inspect the benchmark and establish its size, label format, and evaluation requirements.
3. Select a second model based on feasibility.
4. Verify the quantization methods for the planned configurations.
5. Run an initial experiment.

## Evaluation and analysis guidance from Lecture 8

The user supplied `Lecture 8 - Evaluation-and-analysis (1).pdf` (the slides identify it as Lecture 07, “Evaluating LLMs for Software Engineering Tasks”). Apply the lecture's binary-outcome guidance to this judge-accuracy task:

- Define each model/task outcome as binary correctness: 1 only when the accepted 0/1 judgment matches the reference label; 0 for a wrong judgment or invalid-format response. Report parse errors separately as well, so strict-format failures remain visible.
- Compare configurations on the same task IDs. Tasks are the paired experimental units; do not treat model outputs on the same task as independent observations.
- Report overall accuracy and results by benchmark dataset, along with class counts and confusion matrices. For one deterministic output per task (`temperature=0`), use task-paired comparisons and uncertainty estimates, rather than pretending there are repeated generations.
- If adding stochastic repeated generations, keep the task set fixed, use independent run seeds, report mean and SD across repetitions, and use a task-clustered GEE or logistic mixed-effects model to account for repeated observations of each task. The lecture's example uses 10 repetitions; feasibility should be measured before committing to that many full-set runs.
- Manually audit a sample of judge decisions and all/representative invalid-format outputs. This checks whether prompt behavior and reference labels support the automated interpretation; it does not change the pre-registered strict 0/1 scoring rule.

The current GGUF runner uses greedy decoding (`temperature=0`) and paired held-out examples. Its summaries include per-dataset class counts, parse rate, and accuracy. The existing GGUF summaries have been backfilled with these breakdowns. The initial 30-example smoke comparisons are exploratory; run the full held-out split before drawing conclusions.

The GGUF evaluation runner now constrains decoding with the model-independent GBNF grammar `root ::= "0" | "1"` for every configuration. This enforces the required answer format rather than allowing Mistral to spend its response explaining its judgment. Keep strict parsing and raw-response retention as checks. Results from this constrained protocol must be labeled separately from the earlier unconstrained inference runs; rerun the same pilot across all configurations before comparing their accuracies.

## Final deadline — 16 December 2026

Complete evaluations for all model configurations, compare accuracy results, analyze prediction disagreements, discuss limitations and threats to validity, and write the final report.

