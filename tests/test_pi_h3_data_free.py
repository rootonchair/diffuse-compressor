"""pi-H3 data-free script: adapter merging and the target layout."""

import pytest
import torch
from torch import nn

from diffuse_compressor import collect_quant_targets
from examples.text_to_video.data_free import quantize_pi_h3 as pi_h3


def test_merge_adds_lora_replaces_weights_and_renames_folded_bias():
    base = {
        "blocks.0.to_out.weight": torch.randn(6, 8),
        "blocks.1.to_out.weight": torch.randn(6, 8),
        "blocks.0.to_q.weight": torch.randn(6, 8),
        "blocks.0.adaln_proj.folded_bias": torch.randn(6),
        "norm_out.folded_bias": torch.randn(6),
    }
    a, b = torch.randn(2, 8), torch.randn(6, 2)
    adapter = {
        "transformer.blocks.0.to_out.lora_A.weight": a,
        "transformer.blocks.0.to_out.lora_B.weight": b,
        "blocks.1.to_out.weight": torch.ones(6, 8),
        "norm_out.linear.bias": torch.ones(6),
        "dwd_head.weight": torch.ones(3),
    }
    original = {name: value.clone() for name, value in base.items()}
    merged = pi_h3.merge_adapter(base.items(), adapter, dtype=torch.float32)

    torch.testing.assert_close(merged["blocks.0.to_out.weight"], original["blocks.0.to_out.weight"] + b @ a)
    assert torch.equal(merged["blocks.1.to_out.weight"], torch.ones(6, 8))
    assert torch.equal(merged["blocks.0.to_q.weight"], original["blocks.0.to_q.weight"])
    assert torch.equal(merged["blocks.0.adaln_proj.linear.bias"], original["blocks.0.adaln_proj.folded_bias"])
    assert torch.equal(merged["norm_out.linear.bias"], torch.ones(6))
    assert torch.equal(merged["dwd_head.weight"], torch.ones(3))
    assert not any("lora" in name or "folded" in name for name in merged)


@pytest.mark.parametrize(
    "adapter, message",
    [
        ({"x.lora_A.weight": torch.ones(2, 4)}, "without a partner"),
        ({"x.lora_magnitude_vector": torch.ones(4)}, "Unsupported LoRA"),
        ({"y.lora_A.weight": torch.ones(2, 4), "y.lora_B.weight": torch.ones(4, 2)}, "missing from the base"),
        (
            {"x.lora_A.weight": torch.ones(2, 4), "x.lora_B.weight": torch.ones(4, 2), "x.weight": torch.ones(4, 4)},
            "both replaces and adapts",
        ),
    ],
)
def test_merge_rejects_adapters_it_cannot_apply(adapter, message):
    with pytest.raises(ValueError, match=message):
        pi_h3.merge_adapter({"x.weight": torch.ones(4, 4)}.items(), adapter)


class _FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        gate = nn.Module()
        gate.proj = nn.Linear(64, 256, bias=False)
        self.net = nn.ModuleList([gate, nn.Identity(), nn.Linear(128, 64, bias=False)])


class _Block(nn.Module):
    def __init__(self, adaln: bool):
        super().__init__()
        self.attn = nn.Module()
        for name in ("to_q", "to_k", "to_v"):
            setattr(self.attn, name, nn.Linear(64, 64, bias=False))
        self.attn.to_out = nn.ModuleList([nn.Linear(64, 64, bias=False), nn.Identity()])
        self.ff = _FeedForward()
        if adaln:
            self.adaln_proj = nn.Module()
            self.adaln_proj.linear = nn.Linear(8, 64)


def test_targets_cover_both_stacks_and_leave_adaln_and_heads_dense():
    model = nn.Module()
    model.token_refiner = nn.Module()
    model.token_refiner.refiner_blocks = nn.ModuleList([_Block(False) for _ in range(2)])
    model.transformer_blocks = nn.ModuleList([_Block(True) for _ in range(3)])
    model.proj_out = nn.Linear(64, 64)
    model.dwd_pixel_refiner = nn.Linear(64, 64)

    targets = collect_quant_targets(model, pi_h3.pi_h3_target_config())
    assert {target.export_name for target in targets} == {
        f"{stack}.{index}.{leaf}"
        for stack, count in (("token_refiner.refiner_blocks", 2), ("transformer_blocks", 3))
        for index in range(count)
        for leaf in pi_h3.SVDQ_BLOCK_LEAVES
    }
    assert all(tuple(target.module_names) == (target.export_name,) for target in targets)
