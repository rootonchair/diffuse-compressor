# pi-H3 architecture and tensor shapes

Adapter `pi_h3_1_5_4step_dwd_adapter` on `multimodalart/MiniMax-H3-Pruned`.
Weight shapes are read from the checkpoint headers and are `[out, in]`.

## Runtime shapes

768×1344, 124 frames, a 115-token prompt, batch 1. All text, video and audio
tokens share one sequence; there is no cross-attention.

| Tensor | Shape |
| --- | --- |
| Video tokens in | `[1, 37296, 96]` (37 latent frames × 24 × 42 tokens; 24 channels × 2 × 2 patch) |
| Audio tokens in | `[1, 414, 32]` |
| Text embeddings in | `[1, 115, 5120]` |
| Block hidden states | `[1, 37825, 5376]` (115 + 37296 + 414 tokens) |
| Timestep embedding | `[1, 8]` |
| Position ids | `[37825, 3]` |
| Query, key, value | `[1, 56, 37825, 128]` |
| Output frames | `[1, 3, 124, 768, 1344]` |

## Transformer weights

| Module | Weight shape | Count |
| --- | --- | --- |
| `proj_in` | `[5376, 96]` | 1 |
| `audio_proj_in` | `[5376, 32]` | 1 |
| `context_embedder` | `[5376, 5120]` | 1 |
| `time_embedder.table` | `[1025, 8]` | 1 |
| `attn.to_q`, `to_k`, `to_v` | `[7168, 5376]` | 52 each |
| `attn.to_out.0` | `[5376, 7168]` | 52 |
| `attn.norm_q`, `norm_k` | `[128]` | 52 each |
| `ff.net.0.proj` (SwiGLU gate and value) | `[28672, 5376]` | 52 |
| `ff.net.2` | `[5376, 14336]` | 52 |
| `norm1`, `norm2` | `[5376]` | 52 each |
| `adaln_proj.linear` (6 values × 3 modalities × 5376) | `[96768, 8]` | 50 |
| `norm_out.linear`, `dwd_norm_out.linear` | `[10752, 8]` | 1 each |
| `proj_out` | `[96, 5376]` | 1 |
| `audio_proj_out` | `[32, 5376]` | 1 |

52 = 50 main blocks + 2 text refiner blocks. The refiner blocks have no AdaLN.

## Pixel head (`dwd_pixel_refiner`)

| Module | Weight shape | Count |
| --- | --- | --- |
| `feature_expand` | `[8192, 5376]` | 1 |
| `register_tokens` | `[1, 4, 2048]` | 1 |
| `attn.to_qkv` | `[6144, 2048]` | 8 |
| `attn.to_out` | `[2048, 2048]` | 8 |
| `ff.w1` | `[16384, 2048]` | 8 |
| `ff.w2` | `[2048, 8192]` | 8 |
| `proj_out` | `[3072, 2048]` | 1 |
| `first_frame_proj_out` | `[768, 2048]` | 1 |

## Text encoder (Qwen3-VL language model, 51 layers)

| Module | Weight shape |
| --- | --- |
| `embed_tokens` | `[151936, 5120]` |
| `q_proj` | `[8192, 5120]` |
| `k_proj`, `v_proj` | `[1024, 5120]` |
| `o_proj` | `[5120, 8192]` |
| `gate_proj`, `up_proj` | `[25600, 5120]` |
| `down_proj` | `[5120, 25600]` |

## Quantized layers (312, rank 32)

| Tensor | `to_q/k/v` | `to_out.0` | `ff.net.0.proj` | `ff.net.2` |
| --- | --- | --- | --- | --- |
| `qweight` (int8, two 4-bit values per byte) | `[7168, 2688]` | `[5376, 3584]` | `[28672, 2688]` | `[5376, 7168]` |
| `proj_down` | `[5376, 32]` | `[7168, 32]` | `[5376, 32]` | `[14336, 32]` |
| `proj_up` | `[7168, 32]` | `[5376, 32]` | `[28672, 32]` | `[5376, 32]` |
| `smooth_factor` | `[5376]` | `[7168]` | `[5376]` | `[14336]` |
| `wscales`, INT4 (one per 64 inputs) | `[84, 7168]` | `[112, 5376]` | `[84, 28672]` | `[224, 5376]` |
| `wscales`, NVFP4 (one per 16 inputs) | `[336, 7168]` | `[448, 5376]` | `[336, 28672]` | `[896, 5376]` |

`proj_down` is stored as `[in, rank]`. NVFP4 also stores `wcscales` `[out]` and
`wtscale` `[1]`. INT4 and INT4 + Hadamard have the same shapes.
