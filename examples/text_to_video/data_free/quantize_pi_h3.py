"""Quantize pi-H3 (few-step MiniMax-H3) with data-free SVDQuant (no calibration data).

pi-H3 is published as adapters on the AdaLN-pruned MiniMax-H3 transformer. An
adapter holds rank-64 LoRA factors for most blocks and full replacement weights
for the rest, plus the DWD pixel head for the ``*_dwd_adapter`` variants. This
script merges the adapter into the base weights first, so the checkpoint is a
plain transformer that needs no LoRA at inference, then quantizes it without
ever running it.

The attention and SwiGLU linears of the 50 transformer blocks and the 2 text
refiner blocks become SVDQ W4A4 targets (312 in total). The rank-8 AdaLN
projections, the input/output projections and the DWD pixel head stay dense.
Every target is exported under its own module path, so the checkpoint carries a
nunchaku-lite runtime manifest.

    python examples/text_to_video/data_free/quantize_pi_h3.py --precision nvfp4 \\
        --adapter pi_h3_1_5_4step_dwd_adapter --offload-model --compute-device cuda

Needs LakonLab (https://github.com/Lakonik/LakonLab), which defines the pi-H3
transformer class. See ``data_free_arg_parser`` for the shared options.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from diffuse_compressor import (
    CalibrationSpec,
    ExportSpec,
    LoggingConfig,
    SvdqTargetQuant,
    TargetConfig,
    TargetRule,
    inspect_target_config,
    quantize_and_export,
)
from examples.text_to_video.utils import (
    check_data_free_args,
    data_free_arg_parser,
    data_free_artifact_cache,
    data_free_output,
    data_free_spec,
)

BASE_MODEL_ID = "multimodalart/MiniMax-H3-Pruned"
ADAPTER_REPO = "Lakonik/pi-H3"
DEFAULT_ADAPTER = "pi_h3_1_5_4step_dwd_adapter"

BLOCK_STACKS = ("token_refiner.refiner_blocks", "transformer_blocks")
SVDQ_BLOCK_LEAVES = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")

_LORA_A, _LORA_B = ".lora_A.weight", ".lora_B.weight"


def pi_h3_target_config() -> TargetConfig:
    """Return the pi-H3 target config: SVDQ for every attention and feed-forward block linear."""

    return TargetConfig(
        targets=[
            TargetRule(
                modules=(f"{stack}.*.{leaf}",), export_name=f"{stack}.{{0}}.{leaf}", quant=SvdqTargetQuant()
            )
            for stack in BLOCK_STACKS
            for leaf in SVDQ_BLOCK_LEAVES
        ],
    )


def split_adapter(adapter: Mapping[str, torch.Tensor]) -> tuple[dict[str, tuple], dict[str, torch.Tensor]]:
    """Split adapter tensors into LoRA pairs keyed by base weight name, and replacement tensors.

    Raises:
        ValueError: If a LoRA factor has no partner, or a key is an unknown LoRA variant.
    """

    pairs: dict[str, tuple] = {}
    replacements: dict[str, torch.Tensor] = {}
    for key, value in adapter.items():
        key = key.removeprefix("transformer.")
        if key.endswith(_LORA_A) or key.endswith(_LORA_B):
            is_a = key.endswith(_LORA_A)
            name = key.removesuffix(_LORA_A if is_a else _LORA_B) + ".weight"
            a, b = pairs.get(name, (None, None))
            pairs[name] = (value, b) if is_a else (a, value)
        elif "lora" in key:
            raise ValueError(f"Unsupported LoRA tensor in the adapter: {key}")
        else:
            replacements[key] = value
    unpaired = sorted(name for name, (a, b) in pairs.items() if a is None or b is None)
    if unpaired:
        raise ValueError(f"LoRA factors without a partner: {unpaired[:4]}")
    return pairs, replacements


def merge_adapter(
    base: Iterable[tuple[str, torch.Tensor]],
    adapter: Mapping[str, torch.Tensor],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    compute_device: str | torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Merge a pi-H3 adapter into base transformer tensors and return the full state dict.

    Replacement tensors win over base tensors, and LoRA pairs are added as
    ``W + B @ A`` in float32 (the adapters ship no alpha, so the scale is 1).

    Args:
        base: ``(name, tensor)`` pairs of the pruned base transformer, consumed one at a time.
        adapter: Adapter state dict.
        dtype: Dtype of the returned floating-point tensors.
        device: Device of the returned tensors.
        compute_device: Device for the LoRA products (default: ``device``).

    Raises:
        ValueError: If a LoRA pair has no base weight, or one that the adapter also replaces.
    """

    def place(value: torch.Tensor) -> torch.Tensor:
        return value.to(device, dtype if value.is_floating_point() else value.dtype)

    compute_device = compute_device or device
    pairs, replacements = split_adapter(adapter)
    both = sorted(pairs.keys() & replacements.keys())
    if both:
        raise ValueError(f"The adapter both replaces and adapts: {both[:4]}")
    merged: dict[str, torch.Tensor] = {}
    for name, value in base:
        # The pruned base stores the AdaLN biases as `folded_bias` buffers beside `linear`.
        if name.endswith(".folded_bias"):
            name = name.removesuffix("folded_bias") + "linear.bias"
        if name in replacements:
            continue
        if name in pairs:
            a, b = (factor.to(compute_device, torch.float32) for factor in pairs.pop(name))
            value = value.to(compute_device, torch.float32).addmm_(b, a)
        merged[name] = place(value)
    if pairs:
        raise ValueError(f"LoRA targets missing from the base transformer: {sorted(pairs)[:4]}")
    for name, value in replacements.items():
        merged[name] = place(value)
    return merged


def _snapshot(model_id: str, subfolder: str) -> Path:
    """Return the local folder of ``model_id/subfolder``, downloading only that folder if needed."""

    root = Path(model_id)
    if not root.is_dir():
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(model_id, allow_patterns=[f"{subfolder}/*"]))
    folder = root / subfolder
    if not folder.is_dir():
        raise FileNotFoundError(f"{model_id} has no {subfolder!r} folder")
    return folder


def _iter_safetensors(folder: Path) -> Iterable[tuple[str, torch.Tensor]]:
    """Yield every tensor of a Diffusers model folder, following its shard index if there is one."""

    from safetensors import safe_open

    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        files = sorted(set(weight_map.values()))
    else:
        files = ["diffusion_pytorch_model.safetensors"]
    for file in files:
        with safe_open(folder / file, framework="pt") as handle:
            for name in handle.keys():
                yield name, handle.get_tensor(name)


def load_pi_h3_transformer(
    model_id: str,
    *,
    device: str,
    dtype: torch.dtype,
    adapter_repo: str = ADAPTER_REPO,
    adapter: str = DEFAULT_ADAPTER,
    merge_device: str | torch.device | None = None,
) -> nn.Module:
    """Build the pi-H3 transformer with ``adapter`` merged into the ``model_id`` base weights.

    Raises:
        RuntimeError: If the merged tensors do not match the model exactly.
    """

    from accelerate import init_empty_weights
    from lakonlab.models.architectures.diffusers.minimax_h3 import _MiniMaxH3Transformer3DModelMod

    adapter_dir = _snapshot(adapter_repo, adapter)
    state_dict = merge_adapter(
        _iter_safetensors(_snapshot(model_id, "transformer")),
        dict(_iter_safetensors(adapter_dir)),
        dtype=dtype,
        device=device,
        compute_device=merge_device,
    )
    # Buffers stay real: the rotary frequencies are non-persistent and never come from a checkpoint.
    with init_empty_weights(include_buffers=False):
        model = _MiniMaxH3Transformer3DModelMod.from_config(json.loads((adapter_dir / "config.json").read_text()))
    model.load_state_dict(state_dict, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


def run_model_cli(argv: list[str] | None = None) -> None:
    """Merge a pi-H3 adapter and run data-free quantization."""

    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = data_free_arg_parser(BASE_MODEL_ID)
    parser.add_argument("--adapter-repo", default=ADAPTER_REPO, help="Hugging Face repo or local folder of adapters.")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Adapter folder inside --adapter-repo.")
    args = parser.parse_args(argv)
    check_data_free_args(parser, args)
    spec = data_free_spec(args)
    target_config = pi_h3_target_config()
    transformer = load_pi_h3_transformer(
        args.model_id,
        device="cpu" if args.offload_model else args.device,
        dtype=getattr(torch, args.dtype),
        adapter_repo=args.adapter_repo,
        adapter=args.adapter,
        merge_device=args.compute_device,
    )
    if args.inspect_config:
        print(inspect_target_config(transformer, target_config).format_text())
        return
    model_name = args.adapter.removesuffix("_adapter").replace("_", "-")
    output = data_free_output(args, model_name)
    artifact_cache = data_free_artifact_cache(args, f"outputs/calibration/{model_name}")
    quantize_and_export(
        model=transformer,
        spec=spec,
        target_config=target_config,
        calibration=None if artifact_cache is None else CalibrationSpec(artifact_cache=artifact_cache),
        export=ExportSpec(output=output),
        logging=LoggingConfig(enabled=not args.no_run_log, log_dir=args.log_dir, name=output.stem),
    )


if __name__ == "__main__":
    run_model_cli()
