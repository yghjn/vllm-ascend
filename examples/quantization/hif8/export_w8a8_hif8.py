# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline W8A8_HIF8 export: a BF16 checkpoint to a HiFloat8 one.

HiFloat8 is an Ascend-specific 8-bit float format with no ``torch.dtype`` and
no host-side converter: the only way to produce the codes is the A5 cast
``torch_npu.npu_dtype_cast(x, dtype=torch_npu.hifloat8)``, so this script runs
on an Ascend 950 (one card is enough). ModelSlim cannot produce W8A8_HIF8
checkpoints today, which is why this lives here.

The source model is read tensor by tensor and never instantiated: going
through a model loader would need the whole BF16 model resident, and vLLM's
quantization path expects an already-quantized checkpoint, so it cannot be
used to produce one. The host buffers one output shard at a time.

What it writes, matching what ``AscendW8A8HIF8LinearMethod`` expects to load:

* ``<linear>.weight``        uint8 HiFloat8 codes, ``[out_features, in_features]``
                             -- NOT transposed; the scheme transposes in
                             ``process_weights_after_loading``.
* ``<linear>.weight_scale``  float32, ``[out_features, 1]``
* ``<linear>.weight_offset``  zeros in the source dtype, ``[out_features, 1]``
                             (the recipe is symmetric; the parameter exists
                             because the scheme declares it)
* every other tensor copied through unchanged
* ``quant_model_description.json`` naming each tensor ``W8A8_HIF8`` or
  ``FLOAT``, plus the checkpoint-level activation recipe

The activation recipe is stored, not baked in: weight quantization is
independent of it, so one export serves every activation ablation -- rewrite
``hif8_act_quant_mode`` in the description instead of re-exporting.

Usage::

    python export_w8a8_hif8.py --src /models/GLM-5.3-Flash --dst /models/GLM-5.3-Flash-W8A8-HIF8

Verify the result with ``verify_w8a8_hif8_export.py``, which needs no NPU.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Collection, Iterable
from pathlib import Path

import regex as re
import torch

if __package__:
    from .glm5_attention import attention_weights
    from .glm5_moe import mlp_weights, routed_weights
else:
    from glm5_attention import attention_weights
    from glm5_moe import mlp_weights, routed_weights

# Divisor of max|row| that forms the per-channel weight scale, so the scaled
# weight lands in [-WEIGHT_RANGE, WEIGHT_RANGE] rather than using HiFloat8's
# full (far wider) range. 16 is the value the DeepSeek-V4.1 HiF8 prototype ran
# on A5. Distinct from the activation-side hif8_dst_type_max, which happens to
# default to the same number.
DEFAULT_WEIGHT_RANGE = 16.0
DEFAULT_ACT_QUANT_MODE = "dynamic_pertensor"
DEFAULT_DST_TYPE_MAX = 16.0

DEFAULT_INCLUDE = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
# Generic suffix matches must never select a partial routed expert group.
ALWAYS_EXCLUDE = (".experts.", ".mlp.gate.weight", "lm_head", "vision", "visual", "mm_projector")

COPY_FILES = (
    "config.json",
    "configuration.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "multimodal.json",
    "chat_template.jinja",
)
INDEX_FILE = "model.safetensors.index.json"


def to_hif8_codes(scaled: torch.Tensor, device: str) -> torch.Tensor:
    """Cast a pre-scaled tensor to HiFloat8 codes, returned as uint8 on CPU.

    The single NPU-dependent step in this script. Kept as one function so a
    host-side encoder can be substituted here if one is ever written, and so
    tests can stub it.
    """
    try:
        import torch_npu
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(
            "torch_npu is required to produce HiFloat8 codes. This export runs on an Ascend 950 (A5)."
        ) from exc
    if not hasattr(torch_npu, "hifloat8"):
        raise SystemExit("this torch_npu has no torch_npu.hifloat8; install a build that exposes the HiFloat8 dtype.")
    cast = torch_npu.npu_dtype_cast(scaled.to(device).to(torch.bfloat16), dtype=torch_npu.hifloat8)
    if cast.dtype != torch.uint8:
        cast = cast.view(torch.uint8)
    return cast.cpu()


def quantize_linear_weight(weight: torch.Tensor, weight_range: float, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel HiFloat8 codes plus FP32 scales for a ``[out, in]`` matrix."""
    if weight.dim() != 2:
        raise ValueError(f"expected a 2-D linear weight, got shape {tuple(weight.shape)}")
    as_float = weight.to(torch.float32)
    # clamp_min keeps an all-zero row from producing a zero scale, which would
    # divide every weight in that row to nan.
    row_scale = as_float.abs().amax(dim=1).clamp_min(1e-12) / weight_range
    codes = to_hif8_codes(as_float / row_scale.unsqueeze(1), device)
    return codes, row_scale.unsqueeze(1).to(torch.float32)


def should_quantize(name: str, include: Iterable[str]) -> bool:
    """True for a weight tensor of a linear the scheme can serve."""
    if not name.endswith(".weight"):
        return False
    if any(token in name for token in ALWAYS_EXCLUDE):
        return False
    module = name[: -len(".weight")]
    return any(module.endswith(leaf) for leaf in include)


def _shard_files(src: Path) -> list[Path]:
    files = sorted(src.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no .safetensors files in {src}")
    return files


def select_weights(
    config: dict,
    names: Collection[str],
    include: tuple[str, ...] = DEFAULT_INCLUDE,
    *,
    include_dsa: bool = False,
    include_kda: bool = False,
    include_routed_experts: bool = False,
    include_shared_experts: bool = False,
    include_all: bool = False,
) -> set[str]:
    """Apply the same main-decoder boundary to suffixes and structured groups."""
    text = config.get("text_config") or config
    limit = text.get("num_hidden_layers") or len(text.get("mlp_layer_types") or text.get("layer_types") or [])

    def main_weight(name: str) -> bool:
        layer = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        return "mtp" not in name.lower().split(".") and not (limit and layer and int(layer[1]) >= limit)

    names = {name for name in names if main_weight(name)}
    selected = {name for name in names if should_quantize(name, include)}
    if include_all:
        selected.update(mlp_weights(config, names, shared=False))
    if include_all or include_shared_experts:
        selected.update(mlp_weights(config, names, shared=True))
    if include_all or include_dsa or include_kda:
        selected.update(
            attention_weights(config, names, dsa=include_all or include_dsa, kda=include_all or include_kda)
        )
    if include_all or include_routed_experts:
        selected.update(routed_weights(config, names))
    return selected


def _source_headers(src: Path, shards: list[Path], config: dict) -> dict[str, str]:
    from safetensors import safe_open

    hint = "Expected an unquantized BF16 checkpoint. Native FP8 conversion is unsupported"
    if (src / "quant_model_description.json").exists() or any(
        section.get("quantization_config") for section in (config, config.get("text_config") or {})
    ):
        raise ValueError(f"{hint}: found quantization metadata")
    headers = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as reader:
            for name in reader.keys():  # noqa: SIM118
                dtype = reader.get_slice(name).get_dtype()
                if (
                    dtype.startswith("F8")
                    or name.endswith(("_scale_inv", ".scale_inv", ".weight_scale", ".weight_offset"))
                    or (name.endswith(".weight") and dtype in ("I8", "U8"))
                ):
                    raise ValueError(f"{hint}: {name} ({dtype}) in {shard.name}")
                headers[name] = dtype
    return headers


def export(
    src: Path,
    dst: Path,
    include: tuple[str, ...],
    weight_range: float,
    act_quant_mode: str,
    dst_type_max: float,
    device: str,
    *,
    include_dsa: bool = False,
    include_kda: bool = False,
    include_routed_experts: bool = False,
    include_shared_experts: bool = False,
    include_all: bool = False,
) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    shards = _shard_files(src)
    path = src / "config.json"
    config = json.loads(path.read_text()) if path.exists() else {}
    headers = _source_headers(src, shards, config)
    selected = select_weights(
        config,
        headers,
        include,
        include_dsa=include_dsa,
        include_kda=include_kda,
        include_routed_experts=include_routed_experts,
        include_shared_experts=include_shared_experts,
        include_all=include_all,
    )
    for name in selected:
        if headers[name] not in ("BF16", "F16", "F32"):
            raise ValueError(f"Expected floating point BF16 source weights, got {headers[name]} for {name}")
    if not selected:
        raise SystemExit(f"no tensor matched --include {list(include)}")
    if src.resolve() == dst.resolve():
        raise ValueError("Use a separate output directory")

    dst.mkdir(parents=True, exist_ok=True)
    description: dict[str, object] = {"group_size": 0, "metadata": {}}
    tensor_to_file: dict[str, str] = {}
    quantized = 0

    for shard in shards:
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard), framework="pt") as reader:
            # safe_open is not a dict and has no __iter__; keys() is its API.
            for name in reader.keys():  # noqa: SIM118
                tensor = reader.get_tensor(name)
                if name not in selected:
                    out_tensors[name] = tensor
                    description[name] = "FLOAT"
                    continue
                codes, scale = quantize_linear_weight(tensor, weight_range, device)
                module = name[: -len(".weight")]
                out_tensors[name] = codes
                out_tensors[f"{module}.weight_scale"] = scale
                out_tensors[f"{module}.weight_offset"] = torch.zeros(scale.shape, dtype=tensor.dtype)
                for suffix in ("weight", "weight_scale", "weight_offset"):
                    description[f"{module}.{suffix}"] = "W8A8_HIF8"
                quantized += 1
                print(f"  quantized {module}: {tuple(tensor.shape)} {tensor.dtype} -> uint8 + fp32[{scale.numel()}]")
        for name in out_tensors:
            tensor_to_file[name] = shard.name
        save_file(out_tensors, str(dst / shard.name), metadata={"format": "pt"})
        print(f"wrote {shard.name} ({len(out_tensors)} tensors)")

    description["hif8_act_quant_mode"] = act_quant_mode
    description["hif8_dst_type_max"] = dst_type_max
    (dst / "quant_model_description.json").write_text(json.dumps(description, indent=2, sort_keys=True))

    if (src / INDEX_FILE).exists():
        index = json.loads((src / INDEX_FILE).read_text())
        index["weight_map"] = tensor_to_file
        # total_size no longer matches, and nothing reads it for correctness;
        # drop it rather than publish a wrong number.
        index.get("metadata", {}).pop("total_size", None)
        (dst / INDEX_FILE).write_text(json.dumps(index, indent=2, sort_keys=True))
        print(f"wrote {INDEX_FILE} ({len(tensor_to_file)} tensors)")

    for name in COPY_FILES:
        source = src / name
        if source.exists():
            shutil.copy2(source, dst / name)
    print(f"\nquantized {quantized} linear weights; wrote {dst}")
    return description


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="source BF16 checkpoint directory")
    parser.add_argument("--dst", type=Path, required=True, help="output W8A8_HIF8 checkpoint directory")
    parser.add_argument(
        "--include",
        nargs="+",
        default=list(DEFAULT_INCLUDE),
        help="linear leaf names to quantize (default: the dense MLP projections)",
    )
    parser.add_argument("--include-dsa", action="store_true", help="also quantize GLM-5.3 DSA projections")
    parser.add_argument("--include-kda", action="store_true", help="also quantize GLM-5.3 KDA projections")
    parser.add_argument("--include-routed-experts", action="store_true", help="quantize all GLM decoder routed experts")
    parser.add_argument("--include-shared-experts", action="store_true", help="also quantize shared expert MLPs")
    parser.add_argument(
        "--include-all", action="store_true", help="include dense, shared, DSA, KDA and routed projections"
    )
    parser.add_argument("--weight-range", type=float, default=DEFAULT_WEIGHT_RANGE)
    parser.add_argument("--act-quant-mode", default=DEFAULT_ACT_QUANT_MODE)
    parser.add_argument("--dst-type-max", type=float, default=DEFAULT_DST_TYPE_MAX)
    parser.add_argument("--device", default="npu:0", help="device used for the HiFloat8 cast")
    args = parser.parse_args()

    if args.weight_range <= 0:
        raise SystemExit("--weight-range has to be greater than zero")
    export(
        src=args.src,
        dst=args.dst,
        include=tuple(args.include),
        weight_range=args.weight_range,
        act_quant_mode=args.act_quant_mode,
        dst_type_max=args.dst_type_max,
        device=args.device,
        include_dsa=args.include_dsa,
        include_kda=args.include_kda,
        include_routed_experts=args.include_routed_experts,
        include_all=args.include_all,
        include_shared_experts=args.include_shared_experts,
    )


if __name__ == "__main__":
    main()
