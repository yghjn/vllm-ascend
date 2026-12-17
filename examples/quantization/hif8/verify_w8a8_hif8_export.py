# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check a W8A8_HIF8 checkpoint against what the runtime scheme will load.

Runs anywhere -- no NPU, no vLLM, no model instantiation; it reads the
safetensors headers and the quantized tensors only. Run it after
``export_w8a8_hif8.py`` and before spending an A5 slot on serving: every check
here is a failure mode that would otherwise surface as a confusing load error
or, worse, as a silent fallback to unquantized weights.

Usage::

    python verify_w8a8_hif8_export.py --model /models/GLM-5.3-Flash-W8A8-HIF8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

if __package__:
    from .glm5_attention import DSA_PACK, KDA_PACK
    from .glm5_moe import routed_weights
else:
    from glm5_attention import DSA_PACK, KDA_PACK
    from glm5_moe import routed_weights

QUANT_TYPE = "W8A8_HIF8"
# Duplicated from the scheme on purpose: this script runs without an NPU or
# vLLM, so it cannot import w8a8_hif8 (which imports torch_npu).
ACT_QUANT_MODES = ("dynamic_pertensor", "cast")
SUFFIXES = ("weight", "weight_scale", "weight_offset")
NEVER_QUANTIZED = ("lm_head", "vision", "visual", "mm_projector")
# Projections that vLLM fuses into a single layer: gate_proj and up_proj
# become one gate_up_proj. get_quant_type_for_layer expands the fused prefix
# back into its shards and raises ValueError unless every shard carries the
# same recipe, so a half-quantized pair passes every other check here and
# then kills the load -- on the machine whose time costs the most.
FUSED_GROUPS = (("gate_proj", "up_proj"), DSA_PACK, KDA_PACK)
DESCRIPTION = "quant_model_description.json"
INDEX_FILE = "model.safetensors.index.json"


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.notes: list[str] = []

    def fail(self, message: str) -> None:
        self.errors.append(message)

    def note(self, message: str) -> None:
        self.notes.append(message)


def _check_fused_groups(description: dict, present: dict, report: Report) -> None:
    """Flag fused linears whose checkpoint shards disagree on the recipe.

    Recognize GLM KDA by its gate projections so ordinary QKV models are unaffected.
    """
    for group in FUSED_GROUPS:
        parents: dict[str, dict[str, str]] = {}
        for name in present:
            if not name.endswith(".weight"):
                continue
            module = name[: -len(".weight")].replace(".self_attn.forget_gate.", ".self_attn.")
            for leaf in group:
                if module.endswith(f".{leaf}"):
                    parent = module[: -(len(leaf) + 1)]
                    parents.setdefault(parent, {})[leaf] = description.get(name, "<no entry>")
                    break
        for parent, recipes in sorted(parents.items()):
            if len(recipes) != len(group):
                if group == KDA_PACK and not recipes.keys() & {"b_proj", "f_a_proj", "g_a_proj"}:
                    continue
                if group != ("gate_proj", "up_proj") and QUANT_TYPE in recipes.values():
                    report.fail(f"{parent}: missing fused projections {sorted(set(group) - recipes.keys())}")
                continue
            found = set(recipes.values())
            if len(found) == 1 or QUANT_TYPE not in found:
                continue
            detail = ", ".join(f"{leaf}={recipes[leaf]!r}" for leaf in group)
            report.fail(
                f"{parent}: fused group {group} disagrees ({detail}); vLLM merges these into one "
                "layer and get_quant_type_for_layer raises ValueError unless every shard matches"
            )


def verify(model: Path) -> Report:
    from safetensors import safe_open

    report = Report()
    description_path = model / DESCRIPTION
    if not description_path.exists():
        report.fail(f"{DESCRIPTION} is missing; vLLM would not select the ascend quantization path")
        return report
    description = json.loads(description_path.read_text())

    mode = description.get("hif8_act_quant_mode")
    if mode is None:
        report.note("hif8_act_quant_mode is absent; the scheme will use its default (dynamic_pertensor)")
    elif mode not in ACT_QUANT_MODES:
        report.fail(f"hif8_act_quant_mode={mode!r} is not one of {ACT_QUANT_MODES}")
    dst_type_max = description.get("hif8_dst_type_max")
    if dst_type_max is not None and not 0.0 <= float(dst_type_max) <= 32768.0:
        report.fail(f"hif8_dst_type_max={dst_type_max} is outside [0, 32768]")

    shards = sorted(model.glob("*.safetensors"))
    if not shards:
        report.fail(f"no .safetensors files in {model}")
        return report

    present: dict[str, tuple] = {}
    dtypes: dict[str, str] = {}
    quantized_modules: set[str] = set()
    for shard in shards:
        with safe_open(str(shard), framework="pt") as reader:
            # safe_open is not a dict and has no __iter__; keys() is its API.
            for name in reader.keys():  # noqa: SIM118
                slice_ = reader.get_slice(name)
                present[name] = tuple(slice_.get_shape())
                dtypes[name] = slice_.get_dtype()
                if description.get(name) == QUANT_TYPE and name.endswith(".weight"):
                    quantized_modules.add(name[: -len(".weight")])

    if not quantized_modules:
        report.fail(f"no tensor is marked {QUANT_TYPE}; the model would serve unquantized")
        return report

    # Every tensor needs a recipe entry, or the parser leaves it unclassified.
    for name in present:
        if name not in description:
            report.fail(f"{name} has no entry in {DESCRIPTION}")
    # And every recipe entry needs a tensor, or loading fails on a missing key.
    for name, value in description.items():
        if name.startswith("hif8_") or name in ("group_size", "metadata"):
            continue
        if name not in present:
            report.fail(f"{DESCRIPTION} names {name}, which no shard contains")

    routed = {f"{module}.weight" for module in quantized_modules if ".experts." in module}
    for name in present:
        if ".experts." in name and name.endswith(".weight") and dtypes[name] == "U8" and name not in routed:
            report.fail(f"{name}: uint8 expert weight without a {QUANT_TYPE} recipe")
    if routed:
        try:
            expected = routed_weights(json.loads((model / "config.json").read_text()), present)
            if routed != expected:
                report.fail(
                    f"Inconsistent routed expert recipes: missing {sorted(expected - routed)[:3]}, "
                    f"unexpected {sorted(routed - expected)[:3]}"
                )
        except (OSError, ValueError) as exc:
            report.fail(f"Invalid routed expert checkpoint: {exc}")

    for module in sorted(quantized_modules):
        if module.endswith(".mlp.gate") or any(token in module for token in NEVER_QUANTIZED):
            report.fail(f"{module} is quantized but must not be (router, LM head and vision tower are unsupported)")
        names = {suffix: f"{module}.{suffix}" for suffix in SUFFIXES}
        missing = [name for name in names.values() if name not in present]
        if missing:
            report.fail(f"{module}: missing {missing}")
            continue
        for suffix, name in names.items():
            if description.get(name) != QUANT_TYPE:
                report.fail(f"{name} is {description.get(name)!r}, expected {QUANT_TYPE}")
        weight_shape = present[names["weight"]]
        if dtypes[names["weight"]] != "U8":
            report.fail(f"{names['weight']} is {dtypes[names['weight']]}, expected uint8 HiFloat8 codes")
        if len(weight_shape) != 2:
            report.fail(f"{names['weight']} has shape {weight_shape}, expected 2-D [out, in]")
            continue
        out_features = weight_shape[0]
        if dtypes[names["weight_scale"]] != "F32":
            report.fail(f"{names['weight_scale']} is {dtypes[names['weight_scale']]}, expected float32")
        for suffix in ("weight_scale", "weight_offset"):
            shape = present[names[suffix]]
            if tuple(shape) != (out_features, 1):
                report.fail(
                    f"{names[suffix]} has shape {tuple(shape)}, expected ({out_features}, 1) "
                    "-- one entry per output channel of the untransposed weight"
                )

    _check_fused_groups(description, present, report)

    # A cast that silently produced nothing shows up as all-zero codes, which
    # decode to +0.0 and would serve a model that outputs noise.
    sample = sorted(quantized_modules)[0]
    codes = scale = None
    for shard in shards:
        with safe_open(str(shard), framework="pt") as candidate:
            if f"{sample}.weight" not in set(candidate.keys()):
                continue
            codes = candidate.get_tensor(f"{sample}.weight")
            if f"{sample}.weight_scale" in set(candidate.keys()):
                scale = candidate.get_tensor(f"{sample}.weight_scale")
            break
    if codes is None:
        report.fail(f"{sample}.weight could not be read back")
    elif int(torch.count_nonzero(codes)) == 0:
        report.fail(f"{sample}.weight is entirely zero codes; the HiFloat8 cast produced nothing")
    if scale is not None:
        if not bool(torch.isfinite(scale).all()):
            report.fail(f"{sample}.weight_scale contains non-finite values")
        if bool((scale <= 0).any()):
            report.fail(f"{sample}.weight_scale contains non-positive values")

    if (model / INDEX_FILE).exists():
        weight_map = json.loads((model / INDEX_FILE).read_text()).get("weight_map", {})
        uncovered = sorted(set(present) - set(weight_map))
        if uncovered:
            report.fail(f"{INDEX_FILE} does not map {len(uncovered)} tensors, e.g. {uncovered[:3]}")

    report.note(f"{len(quantized_modules)} linear weights on {QUANT_TYPE}, {len(present)} tensors total")
    report.note(f"activation recipe: mode={mode}, dst_type_max={dst_type_max}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="exported W8A8_HIF8 checkpoint directory")
    args = parser.parse_args()

    report = verify(args.model)
    for note in report.notes:
        print(f"  {note}")
    if report.errors:
        print(f"\nFAILED: {len(report.errors)} problem(s)")
        for error in report.errors:
            print(f"  - {error}")
        sys.exit(1)
    print("\nOK: the checkpoint matches the HiF8 weight format")


if __name__ == "__main__":
    main()
