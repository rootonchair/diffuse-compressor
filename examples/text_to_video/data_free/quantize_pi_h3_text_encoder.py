"""Quantize the pi-H3 / MiniMax-H3 text encoder (Qwen3-VL) to bitsandbytes NF4.

Only the language-model linears are quantized. The vision tower stays in bf16.
The output is a Transformers folder that loads with ``from_pretrained``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

DEFAULT_MODEL_ID = "multimodalart/MiniMax-H3-Pruned"
DEFAULT_OUTPUT = Path("outputs/text_encoders/pi-h3-qwen3-vl-nf4")
# MiniMax-H3 reads an intermediate hidden state, so the base checkpoint ships no lm_head.
UNUSED_KEYS = ["lm_head.weight"]


def nf4_config():
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
        llm_int8_skip_modules=["model.visual", "lm_head"],
    )


def quantize_text_encoder(
    model_id: str | Path, output: str | Path, *, subfolder: str = "text_encoder", device: str = "cuda"
) -> Path:
    from transformers import Qwen3VLForConditionalGeneration

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, subfolder=subfolder, dtype=torch.bfloat16, quantization_config=nf4_config(), device_map={"": device}
    )
    # A missing lm_head is randomly initialized on load; do not write it out.
    # (save_pretrained ignores its state_dict argument for bitsandbytes models.)
    model._keys_to_ignore_on_save = [*(model._keys_to_ignore_on_save or []), *UNUSED_KEYS]
    model.save_pretrained(output)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--subfolder", default="text_encoder")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    print(f"Saved {quantize_text_encoder(args.model_id, args.output, subfolder=args.subfolder, device=args.device)}")


if __name__ == "__main__":
    main()
