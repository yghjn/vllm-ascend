#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""HiF8 (HiFloat8) W8A8 Linear for DeepSeek-V4 family checkpoints.

Torch has no HiFloat8 dtype, so HiF8 tensors are carried as ``torch.uint8`` codes and the
kernels are told how to read them via ``*_dtype=torch_npu.hifloat8``. Weights are per output
row, quantized at load time from the checkpoint's block-FP8 matrix; activations are cast per
call at unit scale, uncalibrated. ``wo_a`` is grouped and keeps the MXFP8 3D layout for
``npu_transpose_quant_batchmatmul``. Enabled by ``VLLM_ASCEND_DSV41_HIF8_LINEAR=1``, MoE
untouched; knobs and rationale in README sections 3 and 6.
"""

import math
from typing import Any

import torch
import torch_npu

from vllm_ascend.utils import FP8_METHOD, maybe_trans_nz

from ..base import AscendLinearScheme
from ..registry import register_scheme
from .w8a8_mxfp8 import AscendW8A8MXFP8DSDynamicLinearMethod

HIF8_LINEAR_ENV = "VLLM_ASCEND_DSV41_HIF8_LINEAR"
_HIF8_FLOAT_INPUTS = (torch.bfloat16, torch.float16, torch.float32)


def _env(name, default):
    import os

    return os.environ.get(name, default)


def hif8_weight_range():
    """Divisor of max|row| forming the weight scale. torch raises on none of 0 / inf / nan /
    negative, which silently zero or poison every weight, so they are refused here."""
    name = "VLLM_ASCEND_DSV41_HIF8_WEIGHT_RANGE"
    value = _env(name, "16")
    if value == "dyn":
        return None
    try:
        weight_range = float(value)
    except ValueError:
        weight_range = float("nan")
    if not math.isfinite(weight_range) or weight_range <= 0:
        raise ValueError(
            f'{name}="{value}" has to be a finite number greater than zero (the default '
            'is 16), or "dyn": it is the divisor of max|row| that forms the per-channel '
            "weight scale."
        )
    return weight_range


def hif8_mx_linear_suffixes() -> tuple:
    value = _env("VLLM_ASCEND_DSV41_HIF8_MX_LINEARS", "")
    return tuple(part.strip() for part in value.split(",") if part.strip())


def keep_linear_on_mxfp8(prefix: str) -> bool:
    return any(prefix.endswith(suffix) for suffix in hif8_mx_linear_suffixes())


def ensure_cp_compatible() -> None:
    """Refuse HiF8 under CP rather than return wrong numbers: dsa_cp.py projects wo_a itself and
    reads weight_scale as e8m0, and switches full o_proj weights for wo_a *and* wo_b -- hence
    both. The escape hatch the error names has not been run here (no CP setup); README sec 3."""
    from vllm_ascend.attention.utils import enable_pcp
    from vllm_ascend.utils import enable_dsa_cp

    if not (enable_dsa_cp() or enable_pcp()):
        return
    if not (keep_linear_on_mxfp8("wo_a") and keep_linear_on_mxfp8("wo_b")):
        raise NotImplementedError(
            "VLLM_ASCEND_DSV41_HIF8_LINEAR=1 does not support context parallel: "
            "attention/context_parallel/dsa_cp.py projects wo_a without the HiF8 branch "
            "and would read its int64 weight scale as e8m0, and it switches full o_proj "
            "weights for both wo_a and wo_b, which this scheme does not support. Disable "
            "context parallel, or set VLLM_ASCEND_DSV41_HIF8_MX_LINEARS=wo_a,wo_b to keep "
            "the whole o_proj on MXFP8 (the other five Linears stay on HiF8)."
        )


def ensure_wo_pair_consistent(prefix: str) -> None:
    """A HiF8 ``wo_a`` needs a HiF8 ``wo_b``, since wo_a emits codes wo_b consumes un-recast.
    The reverse is safe (MXFP8 wo_a emits bf16), and is what ``ensure_cp_compatible`` asks
    for, so only this direction is rejected."""
    if not prefix.endswith("wo_a") or keep_linear_on_mxfp8(prefix):
        return
    sibling = prefix[: -len("wo_a")] + "wo_b"
    if keep_linear_on_mxfp8(sibling):
        raise ValueError(
            f"VLLM_ASCEND_DSV41_HIF8_MX_LINEARS keeps {sibling} on MXFP8 while {prefix} "
            "stays on HiF8: wo_a emits HiF8 codes that wo_b consumes without a re-cast, so "
            "an MXFP8 wo_b would read them as a float activation. Keep both on MXFP8, or "
            "neither."
        )


def _quantize_weight_rows(dense: torch.Tensor):
    """Per-row HiF8 codes (uint8) + FP32 row scales for a [rows, cols] matrix."""
    weight_range = hif8_weight_range()
    if weight_range is None:
        quantized, row_scale = torch_npu.npu_dynamic_quant(dense.to(torch.bfloat16), dst_type=torch_npu.hifloat8)
        return _as_hif8_codes(quantized), row_scale.to(torch.float32).view(-1)
    row_scale = dense.float().abs().amax(dim=1).clamp_min(1e-12) / weight_range
    scaled = (dense.float() / row_scale.view(-1, 1)).to(torch.bfloat16)
    return _as_hif8_codes(torch_npu.npu_dtype_cast(scaled, dtype=torch_npu.hifloat8)), row_scale


def hif8_linear_enabled() -> bool:
    import os

    return os.environ.get(HIF8_LINEAR_ENV, "0") == "1"


def _dequantize_block_fp8(weight: torch.Tensor, block_scale: torch.Tensor, block: int) -> torch.Tensor:
    """[out, in] E4M3 with [ceil(out/block), ceil(in/block)] scales -> FP32 dense matrix."""
    if block_scale.dtype == torch.float8_e8m0fnu:
        block_scale = block_scale.to(torch.float32)
    out_features, in_features = weight.shape
    dense_scale = block_scale.to(torch.float32).repeat_interleave(block, dim=0)[:out_features]
    dense_scale = dense_scale.repeat_interleave(block, dim=1)[:, :in_features]
    return weight.to(torch.float32) * dense_scale


def _as_hif8_codes(quantized: torch.Tensor) -> torch.Tensor:
    return quantized if quantized.dtype == torch.uint8 else quantized.view(torch.uint8)


@register_scheme(FP8_METHOD, "ds_linear_hif8")
class AscendW8A8HIF8DSDynamicLinearMethod(AscendLinearScheme):
    """Loads exactly like ``ds_linear`` (same parameters / checkpoint tensors), runs as HiF8.

    ``ds_linear`` is held, not subclassed, to reuse its checkpoint schema without inheriting
    its *identity*: upstream sites dispatching on ``isinstance(scheme, ...MXFP8...)`` would
    read these HiF8 codes and int64 weight_scale as e8m0 (ops/cv_linear.py raises on the first
    forward, deepseek_v4/indexer.py miscomputes silently). Cost: no Cube/Vector overlap for
    wq_a / wkv / wq_b, and ``apply`` quantizes the activation itself. README section 3."""

    # What upstream reads off the scheme by name rather than by type, since not being an
    # MXFP8 instance is the point; the one exception, is_mx_quant_type(), is handled below.
    supports_unaligned_tp_groups = True
    model_dtype = None
    supports_weight_switch = False
    weight_switch_gather_specs = ()
    weight_switch_output_gather_specs = ()

    def __init__(self, weight_block_size):
        hif8_weight_range()  # at build time, not after ten minutes of weight loading
        self._ds = AscendW8A8MXFP8DSDynamicLinearMethod(weight_block_size)
        self.group_size = self._ds.group_size
        self.block_size = self._ds.block_size
        self.o_lora_rank = self._ds.o_lora_rank

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        return self._ds.get_weight(input_size, output_size, params_dtype)

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        params = self._ds.get_pergroup_param(input_size, output_size, params_dtype, layer_type)
        # ds_linear gets this from method_adapters.py's is_mx_quant_type() fallback, which
        # answers by isinstance and would skip this scheme; the _input_dim key says it directly.
        params["_input_dim"] = 1
        return params

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        dense = _dequantize_block_fp8(layer.weight.data, layer.weight_scale.data, self.block_size)
        prefix = getattr(layer, "prefix", "")
        if prefix.endswith("wo_a"):
            # Group count comes from the loaded output shard, since the layer may be on OTP
            # rather than the model's TP group (same rule as the MXFP8 path).
            rank = self.o_lora_rank
            rows, cols = dense.shape
            if rows % rank:
                raise ValueError(
                    f"{prefix}: wo_a output shard {rows} is not a multiple of o_lora_rank {rank}")
            groups = rows // rank
            grouped = dense.view(groups, rank, cols).transpose(0, 1).reshape(rank, groups * cols)
            codes, row_scale = _quantize_weight_rows(grouped)
            # [rank, groups, cols] -> [groups, cols (group_in), rank]: the MXFP8 wo_a layout.
            codes = codes.view(rank, groups, cols).permute(1, 2, 0).contiguous()
            layer.weight.data = codes
            layer.weight_scale.data = torch_npu.npu_trans_quant_param(row_scale.to(torch.float32)).view(-1)
            layer.hif8_bmm_x1_scale = torch_npu.npu_trans_quant_param(
                torch.ones(1, dtype=torch.float32, device=codes.device))
            layer.hif8_quant_scale = torch.ones(1, dtype=torch.bfloat16, device=codes.device)
        else:
            codes, row_scale = _quantize_weight_rows(dense)
            codes = codes.contiguous()
            # maybe_trans_nz, not npu_format_cast, to keep the tree's opt-outs (k=1/n=1 and
            # skip_weight_nz_conversion). The cast stays *before* the transpose, unlike the
            # MXFP8 path: that is the order the kernel and README section 1 were validated on,
            # and reordering changes the buffer npu_quant_matmul gets, so it is asserted below.
            weight = codes if getattr(layer, "skip_weight_nz_conversion", False) else maybe_trans_nz(codes)
            if tuple(weight.shape) != tuple(dense.shape):
                raise ValueError(
                    f"{prefix}: NZ cast changed the logical shape, {tuple(dense.shape)} -> "
                    f"{tuple(weight.shape)}; the transposed view below assumes it does not")
            layer.weight.data = weight.transpose(0, 1)
            layer.weight_scale.data = torch_npu.npu_trans_quant_param(row_scale.to(torch.float32)).view(-1)
        del dense
        layer.is_hif8 = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            # MXFP8 fused-quant conventions carry an MX per-token scale this kernel cannot take.
            raise TypeError(
                f"{getattr(layer, 'prefix', 'linear')}: HiF8 Linear got a pre-quantized "
                f"{type(x).__name__} input, which is the MXFP8 fused-quant calling convention.")
        original_shape = x.shape
        if x.dim() > 2:
            x = x.view(-1, x.shape[-1])
        if x.dtype in _HIF8_FLOAT_INPUTS:
            output_dtype = x.dtype
            x = torch_npu.npu_dtype_cast(x, dtype=torch_npu.hifloat8)
        else:
            # Already HiF8 codes -- the wo_a batch matmul feeds wo_b without a re-cast.
            output_dtype = torch.bfloat16
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)
        output = torch_npu.npu_quant_matmul(
            x,
            layer.weight,
            layer.weight_scale,
            bias=bias,
            x1_dtype=torch_npu.hifloat8,
            x2_dtype=torch_npu.hifloat8,
            output_dtype=output_dtype,
        )
        if len(original_shape) > 2:
            output = output.view(*original_shape[:-1], -1)
        return output


def apply_hif8_wo_a(wo_a: torch.nn.Module, o: torch.Tensor, perm_x1, perm_x2, perm_y) -> torch.Tensor:
    """HiF8 grouped o_a projection; returns HiF8 codes that wo_b consumes without a re-cast."""
    o = torch_npu.npu_quantize(o, wo_a.hif8_quant_scale, None, torch_npu.hifloat8, -1, False)
    return torch_npu.npu_transpose_quant_batchmatmul(
        o,
        wo_a.weight,
        dtype=torch_npu.hifloat8,
        x1_scale=wo_a.hif8_bmm_x1_scale,
        x2_scale=wo_a.weight_scale,
        group_sizes=(0, 0, 0),
        perm_x1=perm_x1,
        perm_x2=perm_x2,
        perm_y=perm_y,
        batch_split_factor=1,
        x1_dtype=torch_npu.hifloat8,
        x2_dtype=torch_npu.hifloat8,
    )


__all__ = ["AscendW8A8HIF8DSDynamicLinearMethod", "apply_hif8_wo_a", "ensure_cp_compatible",
           "ensure_wo_pair_consistent", "hif8_linear_enabled", "keep_linear_on_mxfp8",
           "HIF8_LINEAR_ENV"]
