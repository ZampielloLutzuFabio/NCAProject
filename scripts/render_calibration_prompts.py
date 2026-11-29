#!/usr/bin/env python3
"""Render the fixed calibration IDs using a model-specific chat format.

Reads canonical prompts from the processed JSONL and selects only IDs in
``calibration_ids.json``. Reference labels are never copied to the output.
For Qwen, uses the local Hugging Face tokenizer's chat template; for Mistral,
``--mistral-instruct`` writes its ``[INST]`` format directly. The optional
``--disable-thinking`` flag disables Qwen's thinking mode in the template.

Requires the model files locally and writes a blank-line-separated text file
for ``llama-imatrix``. Use ``--help`` to override paths or inspect options.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    """Select calibration rows, format prompts, and save prompt-only text."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=Path("data/processed/test_set.jsonl"))
    parser.add_argument("--ids", type=Path, default=Path("data/quantization_split/calibration_ids.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--mistral-instruct", action="store_true",
                        help="Render the Mistral [INST] chat format directly")
    args = parser.parse_args()

    # Use the saved ID manifest so every model receives the same calibration items.
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    id_data = json.loads(args.ids.read_text(encoding="utf-8"))
    wanted = set(id_data["ids"])
    selected = [row for row in rows if row["id"] in wanted]
    if len(selected) != len(wanted):
        raise ValueError("Some calibration IDs were not found in the input dataset")

    # Load a Hugging Face tokenizer only when its template is needed.
    tokenizer = None
    if not args.mistral_instruct:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        # Keep labels out; the quantizer sees only the formatted input prompts.
        for row in selected:
            if args.mistral_instruct:
                # llama.cpp adds the BOS token from GGUF metadata; keep it out
                # of the text to avoid a duplicate beginning-of-sequence token.
                prompt = f"[INST] {row['prompt']} [/INST]"
            else:
                options = {"tokenize": False, "add_generation_prompt": True}
                if args.disable_thinking:
                    options["enable_thinking"] = False
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}], **options
                )
            out.write(prompt + "\n\n")

    print(f"Wrote {len(selected)} label-blind prompts to {args.output}")


if __name__ == "__main__":
    main()
