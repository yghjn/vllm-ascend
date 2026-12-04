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
"""W8A8 HiFloat8 linear scheme for Ascend 950 (A5).

HiFloat8 is an Ascend-specific 8-bit float format. Neither torch nor
vllm-ascend has a ``torch.dtype`` for it: ``torch_npu.hifloat8`` is an ACL
dtype enum, so both the weight and the quantized activation travel as
``torch.uint8`` payloads and the matmul is told what they really hold through
``x1_dtype``/``x2_dtype``. This mirrors how the MXFP4 schemes pass packed
4-bit payloads.

The scheme deliberately derives from :class:`AscendLinearScheme` rather than
from ``AscendW8A8DynamicLinearMethod``, even though the two have a similar
shape. A dozen call sites (``ops/cv_linear.py``, ``attention/dsa_v1.py``,
``models/deepseek_v4/indexer.py`` and others) dispatch on
``isinstance(..., AscendW8A8DynamicLinearMethod)`` and then re-quantize with
the plain INT8 ``npu_dynamic_quant``; a subclass would be silently routed into
those INT8 paths.

Kernel-argument provenance, since none of it can be exercised off A5:
``npu_quant_matmul`` with ND uint8 operands, an FP32 per-channel ``scale``, an
FP32 ``pertoken_scale`` and ``x1_dtype == x2_dtype == torch_npu.hifloat8`` is
the exact shape of op-plugin's own A5 test
``test_npu_quant_matmul.py::test_npu_quant_matmul_hif8_pertoken``, and the
no-``pertoken_scale`` variant used by the ``cast`` mode is its
``..._hif8_perchannel`` sibling. Those two tests are why the weights stay in
ND here (see :meth:`process_weights_after_loading`).
"""

from typing import Any

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.logger import logger

from ..base import AscendLinearScheme, PreparedLinearInput, require_hif8_weight_format
from ..registry import register_scheme

# Checkpoint-level metadata keys, read from ``quant_model_description.json``
# next to ``kv_cache_type``/``fa_quant_type``. The activation recipe is a
# property of the checkpoint, so it is one value for the whole model rather
# than a per-layer entry.
HIF8_ACT_QUANT_MODE_KEY = "hif8_act_quant_mode"
HIF8_DST_TYPE_MAX_KEY = "hif8_dst_type_max"

# ``dynamic_pertensor``  one scale per matmul input, computed on device.
# ``dynamic_pertoken``   one scale per row; strictly more accurate, more vector
#                        work and a per-row scale tensor to carry.
# ``static_pertensor``   scale fixed at 1.0. Kept for ablation: it isolates the
#                        format's own dynamic range from the scaling.
# ``cast``               plain dtype cast, no scale at all. The cheapest path
#                        and the baseline the requirement calls "cast as
#                        quantization".
#
# Validation status, so a reader does not assume the default is the proven one:
# ``cast`` is the only mode that has been run on A5 end to end (it is what the
# DeepSeek-V4.1 HiF8 prototype used for every activation, at unit scale). The
# three scaled modes are built from documented ``npu_dynamic_quant`` behaviour
# and op-plugin's A5 matmul tests, and have not been run on hardware here.
HIF8_ACT_QUANT_MODES = ("dynamic_pertensor", "dynamic_pertoken", "static_pertensor", "cast")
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


@register_scheme("W8A8_HIF8", "linear")
class AscendW8A8HIF8LinearMethod(AscendLinearScheme):
    """Linear method for Ascend W8A8_HIF8.

    HiFloat8 per-channel weights; the activation recipe is selected by the
    checkpoint's ``hif8_act_quant_mode``.
    """

    act_quant_type: torch.dtype = torch_npu.hifloat8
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

    def _quantize_activation(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Quantize ``x`` to HiFloat8 according to the configured mode.

        Returns the uint8 payload and the scale the matmul needs, or ``None``
        when the mode produces no scale.
        """
        if self.act_quant_mode == "cast":
            return torch_npu.npu_dtype_cast(x, self.act_quant_type), None

        if self.act_quant_mode == "static_pertensor":
            quantized_x = torch_npu.npu_dtype_cast(x, self.act_quant_type)
            scale = torch.ones(1, dtype=torch.float32, device=x.device)
            return quantized_x, scale

        quant_mode = "pertensor" if self.act_quant_mode == "dynamic_pertensor" else "pertoken"
        quantized_x, scale = torch_npu.npu_dynamic_quant(
            x,
            dst_type=self.act_quant_type,
            quant_mode=quant_mode,
            dst_type_max=self.dst_type_max,
        )
        return quantized_x, scale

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
            pertoken_scale = x.scale
            output_dtype = x.output_dtype
        else:
            output_dtype = x.dtype
            if x.dim() > 2:
                # npu_quant_matmul takes 2-D operands here; collapse the
                # leading dimensions and restore them on the output, as the
                # DeepSeek-V4.1 HiF8 prototype does on A5.
                batched_shape = x.shape
                x = x.reshape(-1, x.shape[-1])
            quantized_x, pertoken_scale = self._quantize_activation(x)

        need_unsqz = False
        if pertoken_scale is not None and pertoken_scale.dim() == 2:
            need_unsqz = True
            quantized_x = quantized_x.squeeze(dim=1)
            pertoken_scale = pertoken_scale.squeeze(dim=1)

        if pertoken_scale is not None and pertoken_scale.numel() == 1 and quantized_x.dim() >= 1:
            # A per-tensor recipe yields a scale of shape (1,), while
            # npu_quant_matmul's pertoken_scale is indexed per row. Broadcasting
            # one value over the rows is numerically identical and keeps a
            # single matmul call for every mode.
            pertoken_scale = pertoken_scale.reshape(1).expand(quantized_x.shape[0]).contiguous()

        output = torch_npu.npu_quant_matmul(
            quantized_x,
            layer.weight,
            layer.weight_scale,
            pertoken_scale=pertoken_scale,
            bias=None,
            output_dtype=output_dtype,
            x1_dtype=self.act_quant_type,
            x2_dtype=self.act_quant_type,
        )
        if need_unsqz:
            output = output.unsqueeze(dim=1)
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
        layer.weight.data = layer.weight.data.transpose(0, 1).contiguous()
        # HiFloat8 weights stay in ND. op-plugin's A5 HiF8 matmul tests pass
        # plain contiguous operands with no FRACTAL_NZ cast, and the
        # pertoken_scale variant this scheme relies on is one of them; the
        # DeepSeek-V4.1 prototype does NZ-cast its weights, but it feeds the
        # per-channel-only kernel configuration, so NZ-plus-pertoken_scale is a
        # combination neither source has run. ND is the validated one.
        layer.weight_scale.data = layer.weight_scale.data.flatten()
        # Passed to the kernel as a plain FP32 per-channel scale, matching
        # op-plugin's HiF8 tests. The DeepSeek-V4.1 prototype instead routes it
        # through npu_trans_quant_param; that is an open question that needs an
        # A5 run to settle, and it only matters for performance -- the FP32 form
        # is what the tests on hardware used.
        layer.weight_scale_fp32 = layer.weight_scale.data.to(torch.float32)
        layer.weight_offset.data = layer.weight_offset.data.flatten()
