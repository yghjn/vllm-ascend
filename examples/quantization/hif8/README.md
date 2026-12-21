# W8A8_HIF8 quantization for Ascend 950

HiFloat8 (HiF8) is an Ascend-specific 8-bit float format. These three scripts
produce a `W8A8_HIF8` checkpoint from a BF16 one and serve it.

Everything here needs an **Ascend 950 (A5)** except step 2: the HiFloat8 matmul
and the HiFloat8 cast exist on no other hardware, and
`AscendW8A8HIF8LinearMethod` refuses to build elsewhere rather than failing
part-way through weight loading.

ModelSlim cannot currently export `W8A8_HIF8`, which is why the export lives
here rather than being a ModelSlim recipe.

## 1. Export (A5, one card is enough)

```bash
python export_w8a8_hif8.py \
    --src  /models/GLM-5.3-Flash-BF16 \
    --dst  /models/GLM-5.3-Flash-W8A8-HIF8
```

Reads one input tensor at a time and buffers one output shard in host memory. For each quantized linear it writes HiFloat8
codes as `uint8 [out_features, in_features]` plus a `float32
[out_features, 1]` per-output-channel scale, copies every other tensor
through, and writes `quant_model_description.json`.

By default only the dense MLP projections (`mlp.gate_proj`, `mlp.up_proj`,
`mlp.down_proj`) are quantized. Use the separate flags below for attention and
routed experts. The LM head and multimodal tower remain unchanged.

### Full GLM-5.3-Flash decoder

Start from the **BF16** release. The native FP8 release needs a separate
dequantization step that this tool does not implement. Before creating any
output shards, the exporter checks both config levels, the ModelSlim
description and every safetensors header. It rejects quantization metadata,
FP8 payloads (even in unselected layers), inverse scales, weight scales and
offsets. Selected floating weights may be BF16, FP16 or FP32. Use a fresh
output directory.

```bash
python export_w8a8_hif8.py \
    --src /models/GLM-5.3-Flash-BF16 \
    --dst /models/GLM-5.3-Flash-W8A8-HIF8 --include-all
```

The following counts refer to individual source matrices before packing
in the 45-layer Flash BF16 checkpoint.

| Selection | Dense | Shared | DSA | KDA | Routed | Total |
|---|---:|---:|---:|---:|---:|---:|
| Default | 9 | 0 | 0 | 0 | 0 | 9 |
| `--include-shared-experts` | 9 | 126 | 0 | 0 | 0 | 135 |
| `--include-all` | 9 | 126 | 44 | 306 | 36,288 | 36,773 |

`--include` replaces the default suffix list. The group flags add to that
list. `--include-all` always includes all five groups, even with a custom
suffix list. Shared experts use ordinary gate/up and down linears in each
sparse layer. Keep
`megamoe_shared_expert_fusion` disabled when using these linears.

All selectors respect the decoder boundary from `text_config.num_hidden_layers`
(or the flat config). Layer 45 is the MTP draft and stays in source precision,
including when a custom suffix matches a draft projection. Keep the source
config with the shards so layer indices can be checked.

### GLM-5.3-Flash routed experts

```bash
python export_w8a8_hif8.py --src /models/GLM-5.3-Flash-BF16 \
    --dst /models/GLM-5.3-Flash-W8A8-HIF8 --include-routed-experts
```

This adds all routed decoder experts to the selected linears. Combine it
with `--include-dsa`, `--include-kda` and `--include-shared-experts` as
needed. A generic `--include` suffix cannot select individual routed experts.
The router and MTP experts keep their source precision.

Start from an unquantized checkpoint with `mlp_layer_types` and
`n_routed_experts` in the text config. Each sparse layer must contain
separate `mlp.experts.<id>.{gate,up,down}_proj.weight` matrices for every
logical expert. The exporter checks completeness across shards before
encoding. The verifier checks the full expert set even though the runtime
uses expert zero to resolve the scheme.

The loader stacks gate then up in W13 and down in W2. For E local experts,
hidden size H and local intermediate size I, the contiguous ND weights
have shapes `[E,H,2I]` and `[E,I,H]` after loading. FP32 scales have shapes
`[E,2I]` and `[E,H]`. Communication uses the original activation dtype.
Each rank quantizes its dispatched tokens before GMM1 and the SwiGLU
output before GMM2. In `dynamic_pertensor` mode each GMM folds its own
scalar into the per-channel scales. In `cast` mode both use weight scales
alone.

Keep `enable_fused_mc2=0`, `combine_quant_mode=0` and dynamic EPLB disabled.
The grouped path uses separate GMM and activation calls. On A5, compare
both activation modes with the BF16 baseline, first on one MoE layer
and then with expert parallelism. Include uneven routing, an empty expert
and a rank receiving zero tokens. Check scale-down reload separately
before relying on fault recovery.

### GLM-5.3-Flash attention projections

Enable either family independently or use both flags together. These flags
add to the default dense MLP selection or the explicit `--include` list.

```bash
python export_w8a8_hif8.py --src /models/GLM-5.3-Flash-BF16 \
    --dst /models/GLM-5.3-Flash-W8A8-HIF8 --include-dsa --include-kda
```

The exporter reads `layer_types` from `config.json` (under `text_config` when
present). It checks the requested weights across all shard headers before
encoding any tensor. Missing projections, unknown layer types and ambiguous
names fail the export. Decoder indices beyond the list, including MTP, are
excluded from these flags. Avoid a broad `--include self_attn.o_proj` when
selecting just one family, since explicit suffix matches still apply.

| Flag | Layer type | Fused inputs in load order | Other projections |
|---|---|---|---|
| `--include-dsa` | `deepseek_sparse_attention` | `q_a_proj`, `kv_a_proj_with_mqa` | `q_b_proj`, `o_proj` |
| `--include-kda` | `linear_attention` | `q_proj`, `k_proj`, `v_proj`, `b_proj`, `f_a_proj`, `g_a_proj` | `f_b_proj`, `g_b_proj`, `o_proj` |

The checkpoint keeps the original names, including nested `forget_gate`
projections. All members of a fused group must use one recipe. The KDA
loader shards Q/K/V/b scales with their output channels and replicates
the complete f_a and g_a scales on every rank. A missing or FLOAT recipe
for an entire KDA input projection leaves it in BF16.

These options only change linear projections. DSA uses the native projection
path for HiF8. The indexer, `kv_b_proj`, KDA convolutions and recurrent state
keep their original precision. Check prefill and decode separately on A5
against the BF16 baseline in step 3, including TP=1 and the target TP size.

## 2. Verify (anywhere -- no NPU, no vLLM)

```bash
python verify_w8a8_hif8_export.py --model /models/GLM-5.3-Flash-W8A8-HIF8
```

Checks the result against what the runtime scheme loads: dtypes, the
`[out, 1]` scale shape, that the recipe and the shards name the same tensors,
that nothing forbidden got quantized, that fused projection groups agree on
the recipe, that the codes are not all zero, and
that the index covers every tensor. Run this before spending an A5 slot --
each check is a failure that would otherwise appear as a confusing load error
or as a silent fallback to unquantized weights.

## 3. Serve and compare (A5)

```bash
python offline_inference_hif8.py \
    --model /models/GLM-5.3-Flash-W8A8-HIF8 \
    --tensor-parallel-size 4 \
    --baseline /models/GLM-5.3-Flash
```

`quantization="ascend"` is the whole configuration: the recipe file selects the
scheme per layer.

## Activation recipes

The activation recipe is a property of the checkpoint, stored as
`hif8_act_quant_mode` in the description, and is independent of weight
quantization -- so **one export serves every ablation**. Switch with:

```bash
python offline_inference_hif8.py --model ... --act-quant-mode cast
```

| Mode | Activation quantization | Linear matmul scales |
|---|---|---|
| `dynamic_pertensor` (default) | One scale per input tensor | Separate weight and activation scales |
| `cast` | Plain HiFloat8 cast | Weight scale only |

In `dynamic_pertensor` mode, `npu_dynamic_quant` computes a single activation
scale for the entire input tensor. Linear passes the per-channel weight scale
unchanged to `npu_quant_matmul`. Its `pertoken_scale` argument is a contiguous
FP32 vector that repeats the same activation scale for every flattened input row.

Passing the scales separately avoids a `TransQuantParamV2` conversion on each
dynamic Linear call on A5. Rounding can differ slightly from multiplying the
scales before the matmul. Existing checkpoints work without re-export.
Routed expert GMMs still combine the two scales before each grouped matmul.

## Weight layout

Routed GMM weights stay in contiguous ND as described above.
Linear weights are stored in `FRACTAL_NZ`, following `weight_nz_mode` and the tree's
usual opt-outs (`skip_weight_nz_conversion`, a k=1/n=1 shape). The cast runs on
the loaded `[out, in]` codes and the transpose is applied to its result: that is
the order the DeepSeek-V4.1 prototype validated on A5, and reversing the two
changes the buffer `npu_quant_matmul` is handed. When the cast is declined the
weight stays a plain contiguous ND buffer. The separate scale arguments
were tested with both ND and `FRACTAL_NZ` weights on Ascend 950 with
torch_npu 2.10.0.post7 and CANN 9.3.0.P257.

## Knobs

| flag | default | meaning |
|---|---|---|
| `--include` | the three dense MLP projections | linear leaf names to quantize |
| `--include-shared-experts` | off | add all three shared projections per sparse layer |
| `--include-all` | off | include dense, shared, DSA, KDA and routed groups |
| `--include-dsa` | off | add sparse attention projections |
| `--include-routed-experts` | off | add all GLM sparse decoder experts |
| `--include-kda` | off | add linear attention projections |
| `--weight-range` | 16 | divisor of `max(abs(row))` forming the weight scale |
| `--act-quant-mode` | `dynamic_pertensor` | stored in the description |
| `--dst-type-max` | 16 | activation clamp, stored in the description |

`--weight-range` and `--dst-type-max` are different knobs that happen to share
a default: the first scales weights at export, the second scales activations at
runtime. Both come from the DeepSeek-V4.1 prototype and neither has been swept.

## Regression checks

Run from the repository root in the development environment.

```bash
python -m pytest -q tests/ut/quantization/methods/w8a8/test_{w8a8_hif8,hif8_moe}.py
python -m pytest -q tests/ut/quantization/test_hif8*export.py
python -m pytest -q tests/ut/models/test_glm5next_kda_pcp.py -k hif8
python -m pytest -q tests/e2e/pull_request/one_card/test_hif8_w8a8_a5.py
python -m pytest -q tests/e2e/pull_request/four_card/test_glm5_3_flash_hif8_linear.py
```

The CPU loader test checks every rank at TP 1, 2, 4 and 8. Q/K/V and B
scales are sharded while both 128-channel low-rank projections are replicated.
The local packed widths are 24,896, 12,576, 6,416 and 3,336 respectively.

The single-card A5 tests use those local shapes to compare ND and NZ linear
results against a CPU reference. They also check both ND expert GMMs with
independent activation scales, uneven dispatch, an empty expert and an empty
rank. These tests simulate local dimensions only.

The four-card A5 test runs both activation modes on one synthetic nine-layer
TP4+EP model with MTP. It checks 52 packed linear modules and six routed
MoE layers together during prefill and graph decode. Real checkpoint loading,
TP8 communication and accuracy against BF16 require separate validation.
