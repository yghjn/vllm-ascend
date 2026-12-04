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

Reads the source tensor by tensor -- the model is never instantiated, so peak
memory is one weight matrix. For each quantized linear it writes HiFloat8
codes as `uint8 [out_features, in_features]` plus a `float32
[out_features, 1]` per-output-channel scale, copies every other tensor
through, and writes `quant_model_description.json`.

By default only the dense MLP projections (`mlp.gate_proj`, `mlp.up_proj`,
`mlp.down_proj`) are quantized. Expert weights, the LM head and any
multimodal tower are never quantized: MoE is outside the scheme's scope, and a
quantized expert produces a checkpoint that will not load.

## 2. Verify (anywhere -- no NPU, no vLLM)

```bash
python verify_w8a8_hif8_export.py --model /models/GLM-5.3-Flash-W8A8-HIF8
```

Checks the result against what the runtime scheme loads: dtypes, the
`[out, 1]` scale shape, that the recipe and the shards name the same tensors,
that nothing forbidden got quantized, that the codes are not all zero, and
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
| `dynamic_pertoken` | one scale per row | no |
| `static_pertensor` | scale fixed at 1.0, for ablation | no |
| `cast` | plain cast, no scale | yes |

`cast` is the recipe the DeepSeek-V4.1 HiF8 prototype ran on A5. The scaled
modes are built from the documented `npu_dynamic_quant` behaviour and
op-plugin's A5 matmul tests but have not themselves been run on hardware, so
start a bring-up with `cast` and move to the default once it is green.

## Knobs

| flag | default | meaning |
|---|---|---|
| `--include` | the three dense MLP projections | linear leaf names to quantize |
| `--weight-range` | 16 | divisor of `max|row|` forming the weight scale |
| `--act-quant-mode` | `dynamic_pertensor` | stored in the description |
| `--dst-type-max` | 16 | activation clamp, stored in the description |

`--weight-range` and `--dst-type-max` are different knobs that happen to share
a default: the first scales weights at export, the second scales activations at
runtime. Both come from the DeepSeek-V4.1 prototype and neither has been swept.
