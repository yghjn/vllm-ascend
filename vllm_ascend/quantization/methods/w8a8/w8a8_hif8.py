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
"""W8A8 HiFloat8 linear and routed expert schemes for Ascend 950 (A5).

HiFloat8 is an Ascend-specific 8-bit float format. Neither torch nor
vllm-ascend has a ``torch.dtype`` for it: ``torch_npu.hifloat8`` is an ACL
dtype enum, so both the weight and the quantized activation travel as
``torch.uint8`` payloads and the matmul is told what they really hold through
``x1_dtype``/``x2_dtype``. This mirrors how the MXFP4 schemes pass packed
4-bit payloads.

The linear scheme deliberately derives from :class:`AscendLinearScheme` rather than
from ``AscendW8A8DynamicLinearMethod``, even though the two have a similar
shape. A dozen call sites (``ops/cv_linear.py``, ``attention/dsa_v1.py``,
``models/deepseek_v4/indexer.py`` and others) dispatch on
``isinstance(..., AscendW8A8DynamicLinearMethod)`` and then re-quantize with
the plain INT8 ``npu_dynamic_quant``; a subclass would be silently routed into
those INT8 paths.

Kernel-argument provenance, since none of it can be exercised off A5. Every
linear matmul this scheme issues has one and the same argument shape: uint8 operands,
one FP32 per-output-channel ``scale``, no ``pertoken_scale``, and
``x1_dtype == x2_dtype == torch_npu.hifloat8``. That shape is op-plugin's own
A5 test ``test_npu_quant_matmul.py::test_npu_quant_matmul_hif8_perchannel``,
which runs it with ND operands, and it is also what the DeepSeek-V4.1 HiF8
prototype ran on A5, which runs it with the weight in FRACTAL_NZ -- so both
halves of what this file does have a source behind them. A per-tensor
activation scale does not add a second argument: it is folded into the
per-channel weight scale before the call, forming the same product the kernel
would form from a separate ``pertoken_scale`` (``..._hif8_doublescale`` states
that semantics, its reference value being ``scale * pertoken_scale``).

One caveat on all of the above: op-plugin's HiF8 tests cannot currently
execute. ``scale_clone = scale_clone.clone()`` self-references before
assignment, so they raise ``UnboundLocalError`` before reaching the kernel.
They are the implementer's authoritative statement of the argument shape, not
a passing run.

A per-row (per-token) activation recipe is deliberately absent. It is not in
the requirement, it is the only recipe that would need ``pertoken_scale``
back, and carrying it would force the weights back to ND, because NZ combined
with a per-row scale is a combination neither source above has run.
"""

from typing import Any

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import is_internal_npu_format, maybe_trans_nz

from ..base import AscendLinearScheme, PreparedLinearInput, require_hif8_weight_format
from ..registry import register_scheme
from .w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

# Checkpoint-level metadata keys, read from ``quant_model_description.json``
# next to ``kv_cache_type``/``fa_quant_type``. The activation recipe is a
# property of the checkpoint, so it is one value for the whole model rather
# than a per-layer entry.
HIF8_ACT_QUANT_MODE_KEY = "hif8_act_quant_mode"
HIF8_DST_TYPE_MAX_KEY = "hif8_dst_type_max"

# ``dynamic_pertensor``  one scale per matmul input, computed on device and
#                        folded into the weight scale before the matmul.
# ``cast``               plain dtype cast, no scale at all. The cheapest path
#                        and the baseline the requirement calls "cast as
#                        quantization".
#
# Both recipes are per-tensor by construction; see the module docstring for
# why there is no per-row recipe.
#
# Validation status, so a reader does not assume the default is the proven one:
# ``cast`` is the only mode that has been run on A5 end to end (it is what the
# DeepSeek-V4.1 HiF8 prototype used for every activation, at unit scale).
# ``dynamic_pertensor`` is built from documented ``npu_dynamic_quant``
# behaviour and op-plugin's A5 matmul tests, and has not been run on hardware
# here.
HIF8_ACT_QUANT_MODES = ("dynamic_pertensor", "cast")
DEFAULT_HIF8_ACT_QUANT_MODE = "dynamic_pertensor"

# ``dst_type_max`` rescales the activation into ``[-max, max]`` instead of
# HiFloat8's own maximum (which is far wider than any activation needs, so the
# format's low exponents go unused). Only meaningful for ``hifloat8``; 0.0 asks
# the kernel for the format maximum. 16 is the value the GLM-5.3-Flash recipe
# uses.
DEFAULT_HIF8_DST_TYPE_MAX = 16.0


def _resolve_hif8_options() -> tuple[str, float]:
    """Read the HiFloat8 activation recipe from the loaded checkpoint config."""
    quant_description: dict[str, Any] = {}
    vllm_config = get_current_vllm_config()
    quant_config = getattr(vllm_config, "quant_config", None)
    if quant_config is not None:
        quant_description = getattr(quant_config, "quant_description", None) or {}

    act_quant_mode = quant_description.get(HIF8_ACT_QUANT_MODE_KEY, DEFAULT_HIF8_ACT_QUANT_MODE)
    if act_quant_mode not in HIF8_ACT_QUANT_MODES:
        raise ValueError(
            f"Unsupported {HIF8_ACT_QUANT_MODE_KEY}={act_quant_mode!r} in the quantization "
            f"description. Supported values are {', '.join(HIF8_ACT_QUANT_MODES)}."
        )

    dst_type_max = quant_description.get(HIF8_DST_TYPE_MAX_KEY, DEFAULT_HIF8_DST_TYPE_MAX)
    try:
        dst_type_max = float(dst_type_max)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{HIF8_DST_TYPE_MAX_KEY}={dst_type_max!r} in the quantization description is not a number."
        ) from exc
    # aclnnDynamicQuantV4 accepts [0, 32768]; 0.0 means "use the HiFloat8 maximum".
    if not 0.0 <= dst_type_max <= 32768.0:
        raise ValueError(f"{HIF8_DST_TYPE_MAX_KEY}={dst_type_max} is outside the supported range [0, 32768].")

    logger.info_once(
        "[quantization] W8A8_HIF8 activations: mode=%s, dst_type_max=%s",
        act_quant_mode,
        dst_type_max,
    )
    return act_quant_mode, dst_type_max


class _HiF8Activation:
    """Share cast and per-tensor semantics across linear and grouped matmuls."""

    act_quant_type: torch.dtype = torch_npu.hifloat8
    act_quant_mode: str
    dst_type_max: float

    def _quantize_activation(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Quantize ``x`` to HiFloat8 according to the configured mode.

        Returns the uint8 payload and a single-element dequantization scale,
        or ``None`` when the mode produces no scale. Both recipes are
        per-tensor, so the scale never carries a row dimension.
        """
        if self.act_quant_mode == "cast":
            return torch_npu.npu_dtype_cast(x, self.act_quant_type), None

        return torch_npu.npu_dynamic_quant(
            x,
            dst_type=self.act_quant_type,
            quant_mode="pertensor",
            dst_type_max=self.dst_type_max,
        )

    def _fold_activation_scale(self, weight_scale: torch.Tensor, act_scale: torch.Tensor | None) -> torch.Tensor:
        """Combine the per-tensor activation scale into the per-channel weight scale.

        The kernel forms ``scale * pertoken_scale`` internally, so folding a
        single-element activation scale into ``scale`` is the same arithmetic
        with one argument fewer -- which is what keeps every call on the
        argument shape that FRACTAL_NZ weights are validated for.
        """
        if act_scale is None:
            return weight_scale
        if act_scale.numel() != 1:
            raise ValueError(
                f"W8A8_HIF8 expected a per-tensor activation scale, got shape {tuple(act_scale.shape)}. "
                "A per-row scale would have to go back to the kernel's pertoken_scale, which this "
                "scheme does not use."
            )
        return weight_scale * act_scale.reshape(1).to(weight_scale.dtype)


@register_scheme("W8A8_HIF8", "linear")
class AscendW8A8HIF8LinearMethod(_HiF8Activation, AscendLinearScheme):
    """Linear method for Ascend W8A8_HIF8.

    HiFloat8 per-channel weights; the activation recipe is selected by the
    checkpoint's ``hif8_act_quant_mode``.
    """

    # The weight-switch helpers gather/repeat named parameters; HiFloat8 has no
    # validated switch recipe yet, so leave it off rather than guess.
    supports_weight_switch = False

    def __init__(self) -> None:
        require_hif8_weight_format()
        self.act_quant_mode, self.dst_type_max = _resolve_hif8_options()

    def get_weight(
        self,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        # torch has no HiFloat8 dtype, so ``torch.empty`` cannot allocate one.
        # The payload is uint8 and the matmul is told the truth via x2_dtype.
        return {"weight": torch.empty(output_size, input_size, dtype=torch.uint8)}

    def get_perchannel_param(
        self,
        output_size: int,
        params_dtype: torch.dtype,
    ) -> dict[str, Any]:
        params_dict: dict[str, Any] = {}
        params_dict["weight_scale"] = torch.empty(output_size, 1, dtype=torch.float32)
        params_dict["weight_offset"] = torch.empty(output_size, 1, dtype=params_dtype)
        return params_dict

    def prepare_input_for_overlap(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
    ) -> PreparedLinearInput | None:
        if x.dim() != 2 or x.dtype == torch.uint8:
            return None
        quantized_x, scale = self._quantize_activation(x)
        return PreparedLinearInput(quantized_x, scale, x.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PreparedLinearInput,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        # A prepared input is always 2-D: prepare_input_for_overlap declines
        # anything else, so only the direct path has to flatten.
        batched_shape = None
        if isinstance(x, PreparedLinearInput):
            quantized_x = x.quantized
            act_scale = x.scale
            output_dtype = x.output_dtype
        else:
            output_dtype = x.dtype
            if x.dim() > 2:
                # npu_quant_matmul takes 2-D operands here; collapse the
                # leading dimensions and restore them on the output, as the
                # DeepSeek-V4.1 HiF8 prototype does on A5.
                batched_shape = x.shape
                x = x.reshape(-1, x.shape[-1])
            quantized_x, act_scale = self._quantize_activation(x)

        output = torch_npu.npu_quant_matmul(
            quantized_x,
            layer.weight,
            self._fold_activation_scale(layer.weight_scale, act_scale),
            bias=None,
            output_dtype=output_dtype,
            x1_dtype=self.act_quant_type,
            x2_dtype=self.act_quant_type,
        )
        if batched_shape is not None:
            output = output.view(*batched_shape[:-1], -1)
        # The bias is added outside the matmul, as the W8A8FP8_DYNAMIC scheme
        # does: npu_quant_matmul mishandles a bias on the 8-bit float paths
        # (see the TODO in w8a8fp8_dynamic.py). The DeepSeek-V4.1 HiF8
        # prototype does pass an FP32 bias into the kernel on A5, so this is a
        # deliberately conservative choice rather than a kernel restriction --
        # it costs one elementwise add and cannot be wrong.
        if bias is not None:
            output = (output + bias).to(output_dtype)
        return output

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The NZ cast runs on the loaded [out, in] codes and the transpose is
        # applied to its result. That is the order the DeepSeek-V4.1 HiF8
        # prototype validated on A5, and it asserts the same invariant as
        # below, because swapping the two changes the buffer npu_quant_matmul
        # actually receives.
        codes = layer.weight.data
        logical_shape = tuple(codes.shape)
        skip_nz = getattr(layer, "skip_weight_nz_conversion", False)
        weight = codes if skip_nz else maybe_trans_nz(codes)
        if is_internal_npu_format(weight):
            if tuple(weight.shape) != logical_shape:
                raise ValueError(
                    f"W8A8_HIF8: the FRACTAL_NZ cast changed the logical shape, {logical_shape} -> "
                    f"{tuple(weight.shape)}; the transposed view below assumes it does not."
                )
            # A transposed view over the NZ buffer. Calling .contiguous() here
            # would materialize it back into ND and undo the cast.
            layer.weight.data = weight.transpose(0, 1)
        else:
            # maybe_trans_nz declined -- weight_nz_mode=0, a k=1/n=1 shape, or
            # skip_weight_nz_conversion. Keep the plain contiguous ND buffer
            # that op-plugin's HiF8 tests use.
            layer.weight.data = weight.transpose(0, 1).contiguous()
        layer.weight_scale.data = layer.weight_scale.data.flatten()
        # Passed to the kernel as a plain FP32 per-channel scale, matching
        # op-plugin's HiF8 tests. The DeepSeek-V4.1 prototype instead routes it
        # through npu_trans_quant_param; that is an open question that needs an
        # A5 run to settle, and it only matters for performance -- the FP32 form
        # is what the tests on hardware used. ``weight_scale_fp32`` is kept
        # because ops/fused_moe/shared_experts.py reads it off a gate_up_proj
        # when the shared experts are quantized (an opt-in for this scheme).
        layer.weight_scale_fp32 = layer.weight_scale.data.to(torch.float32)
        layer.weight_offset.data = layer.weight_offset.data.flatten()


@register_scheme("W8A8_HIF8", "moe")
class AscendW8A8HIF8FusedMoEMethod(_HiF8Activation, AscendW8A8DynamicFusedMoEMethod):
    """Stacked ND experts with independent rank-local scaling at each GMM."""

    quant_type = QuantType.W8A8_HIF8
    supports_eplb = False
    fused_activations = frozenset()

    def __init__(self):
        require_hif8_weight_format()
        super().__init__()
        config = get_ascend_config()
        if self.use_expert_weight_list or config.enable_fused_mc2 or config.combine_quant_mode:
            raise ValueError("HiF8 MoE requires stacked experts, non-fused MC2 and unquantized communication")
        self.act_quant_mode, self.dst_type_max = _resolve_hif8_options()

    def get_weight(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        return {
            "w13_weight": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, hidden_sizes, dtype=torch.uint8
            ),
            "w2_weight": torch.empty(num_experts, hidden_sizes, intermediate_size_per_partition, dtype=torch.uint8),
        }

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        params = {}
        for name, width in (("w13", 2 * intermediate_size_per_partition), ("w2", hidden_sizes)):
            params[f"{name}_weight_scale"] = torch.empty(num_experts, width, 1, dtype=torch.float32)
            params[f"{name}_weight_offset"] = torch.empty(num_experts, width, 1, dtype=params_dtype)
        return params

    def _gmm(
        self,
        inputs: MoEMlpComputeInput,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        act_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        return torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight],
            scale=[self._fold_activation_scale(scale, act_scale)],
            x_dtype=torch_npu.hifloat8,
            weight_dtype=torch_npu.hifloat8,
            group_list=inputs.group_list,
            group_list_type=inputs.group_list_type,
            split_item=2,
            group_type=0,
            output_dtype=self.in_dtype,
        )[0]

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        layer = mlp_compute_input.layer
        x = mlp_compute_input.hidden_states
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("HiF8 experts require unquantized BF16/FP16 dispatch")
        if x.shape[0] == 0:
            return x.new_empty((0, layer.w13_weight.shape[-1]))
        codes, scale = self._quantize_activation(x)
        return self._gmm(mlp_compute_input, codes, layer.w13_weight, layer.w13_weight_scale_fp32, scale)

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        if hidden_states.shape[0] == 0:
            return hidden_states, None
        return self._quantize_activation(hidden_states)

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty((0, layer.w2_weight.shape[-1]), dtype=self.in_dtype)
        return self._gmm(mlp_compute_input, hidden_states, layer.w2_weight, layer.w2_weight_scale, act_out_scale)
