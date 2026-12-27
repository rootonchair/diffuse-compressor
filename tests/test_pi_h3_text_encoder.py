import pytest
import torch

pytest.importorskip("bitsandbytes")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
    pytest.skip("needs Qwen3-VL", allow_module_level=True)

from safetensors import safe_open

from examples.text_to_video.data_free.quantize_pi_h3_text_encoder import quantize_text_encoder


def test_nf4_text_encoder_round_trip(tmp_path):
    config = transformers.Qwen3VLConfig(
        text_config=dict(
            vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16,
            rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[4, 2, 2]),
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, deepstack_visual_indexes=[0]
        ),
    )
    torch.manual_seed(0)
    dense = transformers.Qwen3VLForConditionalGeneration(config).to(torch.bfloat16).eval()
    dense.save_pretrained(
        tmp_path / "base" / "text_encoder",
        state_dict={k: v for k, v in dense.state_dict().items() if not k.startswith("lm_head.")},
    )

    output = quantize_text_encoder(tmp_path / "base", tmp_path / "nf4", device="cpu")

    keys = {key for path in output.glob("*.safetensors") for key in safe_open(path, "pt").keys()}
    assert [key for key in keys if key.startswith("lm_head.")] == []
    assert any("language_model" in key and "quant_state" in key for key in keys)
    assert not any("visual" in key and "quant_state" in key for key in keys)

    loaded = transformers.Qwen3VLForConditionalGeneration.from_pretrained(output, device_map={"": "cpu"}).eval()
    assert loaded.dtype == torch.bfloat16
    ids = torch.arange(1, 9)[None]
    with torch.no_grad():
        expected = dense.model(input_ids=ids, output_hidden_states=True).hidden_states[2].float()
        actual = loaded.model(input_ids=ids, output_hidden_states=True).hidden_states[2].float()
    assert torch.cosine_similarity(actual, expected, dim=-1).min() > 0.95
    with pytest.raises(FileExistsError):
        quantize_text_encoder(tmp_path / "base", output, device="cpu")
