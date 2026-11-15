#!/usr/bin/env python3
"""Wrap the fixed, label-blind calibration prompts in a model's chat template."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=Path("data/processed/test_set.jsonl"))
    parser.add_argument("--ids", type=Path, default=Path("data/quantization_split/calibration_ids.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--mistral-instruct", action="store_true",
                        help="Render the Mistral [INST] chat format directly")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    id_data = json.loads(args.ids.read_text(encoding="utf-8"))
    wanted = set(id_data["ids"])
    selected = [row for row in rows if row["id"] in wanted]
    if len(selected) != len(wanted):
        raise ValueError("Some calibration IDs were not found in the input dataset")

    tokenizer = None
    if not args.mistral_instruct:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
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
