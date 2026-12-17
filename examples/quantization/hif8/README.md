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
    --src  /models/GLM-5.3-Flash \
    --dst  /models/GLM-5.3-Flash-W8A8-HIF8
```

Reads one input tensor at a time and buffers one output shard in host memory. For each quantized linear it writes HiFloat8
codes as `uint8 [out_features, in_features]` plus a `float32
[out_features, 1]` per-output-channel scale, copies every other tensor
through, and writes `quant_model_description.json`.

By default only the dense MLP projections (`mlp.gate_proj`, `mlp.up_proj`,
`mlp.down_proj`) are quantized. Use the separate flags below for attention and
routed experts. The LM head and multimodal tower remain unchanged.

### Shared experts are opt-in

`mlp.shared_experts.*` is left alone by default even though it is the same
`Glm5NextMLP` class as a dense layer's MLP, running for every token. On
GLM-5.3-Flash it is the larger half: 1.08B parameters across the 42 MoE
layers against the three dense layers' 0.45B. Opt in with

```bash
python export_w8a8_hif8.py --src ... --dst ... \
    --include mlp.gate_proj mlp.up_proj mlp.down_proj \
              mlp.shared_experts.gate_proj \
              mlp.shared_experts.up_proj \
              mlp.shared_experts.down_proj
```

but check `megamoe_shared_expert_fusion` first (it follows
`enable_fused_mc2 == 3`, and is off by default). When that fusion is on,
`AscendSharedExperts` collects the shared linears' raw `weight.data` into the
routed MoE operator's payload, and its only gate is the *routed* experts'
quantization type -- it cannot see that the shared linears are HiF8. With
MXFP routed experts on A5 the fusion stays enabled and would read HiFloat8
bytes under an MXFP contract. With the INT8 routed experts in use today it is
already disabled, so that combination is safe by coincidence rather than by
construction, and nothing asserts it.

### GLM-5.3-Flash routed experts

```bash
python export_w8a8_hif8.py --src /models/GLM-5.3-Flash \
    --dst /models/GLM-5.3-Flash-W8A8-HIF8 --include-routed-experts
```

This adds all routed decoder experts to the selected linears. Combine it
with `--include-dsa`, `--include-kda` and the shared expert list above as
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
python export_w8a8_hif8.py --src /models/GLM-5.3-Flash \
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
| `--include-routed-experts` | off | add all GLM sparse decoder experts |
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

| mode | activations | run on A5? |
|---|---|---|
| `dynamic_pertensor` | one scale per matmul input (default) | no |
| `cast` | plain cast, no scale | yes |

Both recipes are per-tensor, and there is no per-row (per-token) one. A per-row
recipe is not in the requirement, and it is the only recipe that would need the
kernel's `pertoken_scale` argument back -- which would force the weights out of
`FRACTAL_NZ` (see *Weight layout*). A per-tensor scale needs no second
argument: the scheme folds it into the per-output-channel weight scale before
the matmul, forming the same product the kernel would form internally.

`cast` is the recipe the DeepSeek-V4.1 HiF8 prototype ran on A5.
`dynamic_pertensor` is built from the documented `npu_dynamic_quant` behaviour
and op-plugin's A5 matmul tests but has not itself been run on hardware, so
start a bring-up with `cast` and move to the default once it is green.

## Weight layout

Linear weights are stored in `FRACTAL_NZ`, following `weight_nz_mode` and the tree's
usual opt-outs (`skip_weight_nz_conversion`, a k=1/n=1 shape). The cast runs on
the loaded `[out, in]` codes and the transpose is applied to its result: that is
the order the DeepSeek-V4.1 prototype validated on A5, and reversing the two
changes the buffer `npu_quant_matmul` is handed. When the cast is declined the
weight stays a plain contiguous ND buffer, which is the form op-plugin's HiF8
matmul tests use. Both forms issue the same kernel call, because the activation
recipe never adds a second scale argument.

## Knobs

| flag | default | meaning |
|---|---|---|
| `--include` | the three dense MLP projections | linear leaf names to quantize |
| `--include-dsa` | off | add sparse attention projections |
| `--include-routed-experts` | off | add all GLM sparse decoder experts |
| `--include-kda` | off | add linear attention projections |
| `--weight-range` | 16 | divisor of `max|row|` forming the weight scale |
| `--act-quant-mode` | `dynamic_pertensor` | stored in the description |
| `--dst-type-max` | 16 | activation clamp, stored in the description |

`--weight-range` and `--dst-type-max` are different knobs that happen to share
a default: the first scales weights at export, the second scales activations at
runtime. Both come from the DeepSeek-V4.1 prototype and neither has been swept.
