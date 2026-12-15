# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-card W8A8_HIF8 linear regression with synthetic Flash weights.

Build on the functional Flash smoke test: the same synthetic
nine-layer-plus-MTP checkpoint recipe, plus ``W8A8_HIF8`` recipes on the dense
layers' MLP linears, so the scheme is selected, its uint8 weights and FP32
per-channel scales are loaded and reshaped, and ``npu_quant_matmul`` runs with
``x1_dtype == x2_dtype == torch_npu.hifloat8`` end to end in full-decode-only
graph mode. Weights stay synthetic (no checkpoint download): the recipe drives
scheme selection, the uint8 payload handling and the HiF8 matmul, so this is a
functional regression, not an accuracy baseline.

Only the dense layers' ``mlp`` linears are moved onto HiF8. MoE is out of
scope for the scheme, and the attention projections on this model feed paths
(``attention/dsa_v1.py``, ``ops/cv_linear.py``) that dispatch on the INT8
dynamic scheme's type, which this scheme deliberately is not -- flipping those
would exercise a path the scheme was not designed for.

Both activation recipes are covered: ``cast`` is the mode the DeepSeek-V4.1
HiF8 prototype ran on A5, and ``dynamic_pertensor`` is the production default,
whose ``npu_dynamic_quant`` call has never been run on hardware here.
"""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from vllm import SamplingParams
from vllm.model_executor.model_loader import register_model_loader

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.four_card.test_glm5_3_flash import (
    NUM_SPECULATIVE_TOKENS,
    OUTPUT_TOKENS,
    TP_SIZE,
    FlashDummyLoader,
    FlashWorker,
    _write_model,
)
from vllm_ascend.utils import vllm_version_is

ASSETS = Path(__file__).with_name("glm53flash_assets")
LOADER = "glm53flash_hif8_linear_dummy"
PARAM_SUFFIXES = (".weight", ".weight_scale", ".weight_offset")
SCHEME_NAME = "AscendW8A8HIF8LinearMethod"
DST_TYPE_MAX = 16.0
# The parametrized activation recipe reaches the spawned workers through the
# environment, the same way this test's HCCL settings do.
ACT_MODE_ENV = "VLLM_ASCEND_TEST_HIF8_ACT_QUANT_MODE"
# HiFloat8 codes 8..15 decode to +1.0 .. +1.875: the 4-bit "dot" field is 1, so
# the exponent is 0 and the low three bits are the mantissa. They avoid the
# zero codes (0, 128) and the saturating codes (111, 239), so the matmul sees
# well-conditioned weights instead of the all-zero fill the base loader would
# give a non-floating-point parameter.
HIF8_CODE_LO = 8
HIF8_CODE_HI = 16


def _hif8_plan() -> tuple[int, tuple[str, ...]]:
    """Dense-layer MLP linears that the base recipe quantizes, from the assets.

    Derived from the same template ``_write_model`` copies, so the two cannot
    drift: every ``W8A8_DYNAMIC`` MLP parameter on the dense source layer
    becomes a ``W8A8_HIF8`` one here.
    """
    text_config = json.loads((ASSETS / "config.json").read_text())
    template = json.loads((ASSETS / "quant.json").read_text())
    dense_prefix = "model.layers.0."
    leaves = set()
    for key, value in template.items():
        if value != "W8A8_DYNAMIC" or not key.startswith(dense_prefix) or ".experts." in key:
            continue
        leaf = key[len(dense_prefix) :]
        if not leaf.startswith("mlp."):
            continue
        for suffix in PARAM_SUFFIXES:
            if leaf.endswith(suffix):
                leaves.add(leaf[: -len(suffix)])
                break
    return text_config["first_k_dense_replace"], tuple(sorted(leaves))


FIRST_K_DENSE, HIF8_LEAVES = _hif8_plan()
HIF8_LAYERS = tuple(range(FIRST_K_DENSE))


def _write_hif8_linear_model(destination, act_quant_mode):
    """Write the synthetic Flash model, then move dense MLP linears to HiF8.

    Mirrors what a ModelSlim W8A8_HIF8 export would declare: the recipe on each
    quantized parameter, plus the two checkpoint-level keys the scheme reads
    for its activation recipe.
    """
    config = _write_model(destination)
    quant_path = destination / "quant_model_description.json"
    quant = json.loads(quant_path.read_text())
    flipped = 0
    for layer in HIF8_LAYERS:
        for leaf in HIF8_LEAVES:
            for suffix in PARAM_SUFFIXES:
                key = f"model.language_model.layers.{layer}.{leaf}{suffix}"
                if quant.get(key) == "W8A8_DYNAMIC":
                    quant[key] = "W8A8_HIF8"
                    flipped += 1
    assert flipped, "no dense MLP parameter was moved onto W8A8_HIF8; the asset recipe changed"
    quant["hif8_act_quant_mode"] = act_quant_mode
    quant["hif8_dst_type_max"] = DST_TYPE_MAX
    quant_path.write_text(json.dumps(quant))
    return config


def _layer_ids_of(name):
    return {int(match) for match in re.findall(r"layers\.(\d+)", name)}


@register_model_loader(LOADER)
class FlashHif8LinearLoader(FlashDummyLoader):
    """Flash dummy weights, with valid HiFloat8 codes for the uint8 weights.

    The base loader zeroes every non-floating-point parameter, and an all-zero
    HiFloat8 weight decodes to +0.0, which would make the matmul output
    identically zero and the regression vacuous.
    """

    def load_weights(self, model, model_config):
        super().load_weights(model, model_config)
        with torch.no_grad():
            for name, value in model.named_parameters():
                if value.dtype != torch.uint8 or not name.endswith("weight"):
                    continue
                seed = int.from_bytes(hashlib.sha256(f"hif8:{name}".encode()).digest()[:8], "little")
                generator = torch.Generator(device=value.device).manual_seed(seed)
                value.random_(HIF8_CODE_LO, HIF8_CODE_HI, generator=generator)


class FlashHif8LinearWorker(FlashWorker):
    """HiF8 linear checks layered on the Flash model-path checks."""

    model_runner: Any  # Supplied by the worker extension host at runtime.

    def check_hif8_linear_paths(self):
        assert self.check_flash_paths()
        expected_mode = os.environ[ACT_MODE_ENV]
        hif8_modules = []
        for name, module in self.model_runner.model.named_modules():
            method = getattr(module, "quant_method", None)
            if method is None:
                continue
            scheme = getattr(method, "quant_method", method)
            if type(scheme).__name__ == SCHEME_NAME:
                hif8_modules.append((name, module, scheme))
        assert hif8_modules, f"no module is on {SCHEME_NAME}"
        # Exactly the dense layers' MLP linears, and nothing from the experts.
        assert {layer_id for name, _, _ in hif8_modules for layer_id in _layer_ids_of(name)} == set(HIF8_LAYERS)
        for name, module, scheme in hif8_modules:
            assert ".mlp." in name, f"{name} is on HiF8 but is not an MLP linear"
            assert ".experts." not in name, f"{name} is an expert weight; MoE is out of scope"
            # process_weights_after_loading ran: the payload is still uint8,
            # transposed to [in, out], with one FP32 scale per output channel.
            # The logical shape is the same whether or not the buffer under
            # it was cast to FRACTAL_NZ, so these checks hold either way.
            weight = module.weight.data
            scale = module.weight_scale.data
            assert weight.dtype == torch.uint8, f"{name}.weight is {weight.dtype}, not uint8"
            assert weight.dim() == 2, f"{name}.weight is {weight.dim()}-D"
            assert scale.dim() == 1, f"{name}.weight_scale is {scale.dim()}-D, not flattened"
            assert scale.dtype == torch.float32, f"{name}.weight_scale is {scale.dtype}"
            assert scale.numel() == weight.shape[1], (
                f"{name}: {scale.numel()} scales for {weight.shape[1]} output channels"
            )
            assert torch.isfinite(module.weight_scale_fp32).all(), f"{name}.weight_scale_fp32 is not finite"
            # The loader's codes survived loading, so the matmul is not fed the
            # all-zero weights that would make the token stream meaningless.
            assert bool((weight >= HIF8_CODE_LO).all() and (weight < HIF8_CODE_HI).all()), (
                f"{name}.weight left the HiFloat8 code range this test fills"
            )
            # The checkpoint-level activation recipe reached the scheme.
            assert scheme.act_quant_mode == expected_mode
            assert scheme.dst_type_max == DST_TYPE_MAX
        return True


@pytest.mark.parametrize("act_quant_mode", ["cast", "dynamic_pertensor"])
def test_glm53flash_hif8_linear_tp4(tmp_path, monkeypatch, act_quant_mode):
    for name, value in {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
        ACT_MODE_ENV: act_quant_mode,
    }.items():
        monkeypatch.setenv(name, value)
    model = tmp_path / "model"
    config = _write_hif8_linear_model(model, act_quant_mode)
    assert config["architectures"] == ["Glm5NextForConditionalGeneration"]
    settings = dict(
        load_format=LOADER,
        worker_extension_cls=f"{__name__}.FlashHif8LinearWorker",
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        quantization="ascend",
        distributed_executor_backend="mp",
        max_model_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        # The wrapper still initializes its vision tower; this smoke sends
        # token IDs only and does not validate multimodal prompt expansion.
        limit_mm_per_prompt={"image": 0, "video": 0},
        block_size=128,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        **({"mamba_cache_mode": "none"} if vllm_version_is("0.34.0") else {}),
        gpu_memory_utilization=0.8,
        seed=1024,
        enforce_eager=False,
        # The dummy weights carry no acceptance signal; this exercises the HiF8
        # linear path under speculative decoding, not draft acceptance.
        speculative_config={
            "method": "deepseek_mtp",
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            "enforce_eager": False,
        },
        additional_config={"enable_cpu_binding": False, "enable_fused_mc2": 0, "enable_flashcomm1": True},
    )
    settings["compilation_config"] = {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [6, 12, 24],
    }
    with VllmRunner(str(model), **settings) as runner:
        assert runner.model.collective_rpc("check_hif8_linear_paths") == [True] * TP_SIZE
        params = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True, detokenize=False)
        # 127/128/129 straddle the input and chunk boundaries.
        for lengths in ((128,), (127, 128, 129)):
            outputs = runner.model.generate(
                [{"prompt_token_ids": [10 + i % 1000 for i in range(length)]} for length in lengths],
                params,
                use_tqdm=False,
            )
            assert len(outputs) == len(lengths)
            for output in outputs:
                assert output.finished and len(output.outputs) == 1
                tokens = list(output.outputs[0].token_ids)
                assert len(tokens) == OUTPUT_TOKENS
                assert all(0 <= token < config["text_config"]["vocab_size"] for token in tokens)
