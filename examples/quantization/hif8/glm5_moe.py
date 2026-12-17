# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve the complete GLM decoder expert set for export and verification."""

from __future__ import annotations

from collections.abc import Collection

EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _mlp_layers(config: dict) -> list[str]:
    text = config.get("text_config") or config
    layers = text.get("mlp_layer_types")
    if not isinstance(layers, list) or len(layers) != text.get("num_hidden_layers", len(layers)):
        raise ValueError("Expected one mlp_layer_types entry per decoder layer")
    if "sparse" not in layers or any(kind not in ("dense", "sparse") for kind in layers):
        raise ValueError("Expected dense/sparse mlp_layer_types with at least one sparse layer")

    return layers


def mlp_weights(config: dict, names: Collection[str], *, shared: bool) -> set[str]:
    """Resolve complete dense or shared MLPs within the main decoder."""
    selected = set()
    for index, kind in enumerate(_mlp_layers(config)):
        if (kind == "sparse") != shared:
            continue
        suffix = "mlp.shared_experts" if shared else "mlp"
        prefixes = [
            f"{root}.layers.{index}.{suffix}" for root in ("model", "language_model.model", "model.language_model")
        ]
        matches = [prefix for prefix in prefixes if f"{prefix}.gate_proj.weight" in names]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous {suffix} at layer {index}")
        for projection in EXPERT_PROJECTIONS:
            name = f"{matches[0]}.{projection}.weight"
            if name not in names:
                raise ValueError(f"Missing MLP weight {name}")
            selected.add(name)
    return selected


def routed_weights(config: dict, names: Collection[str]) -> set[str]:
    """Require one unpacked gate/up/down triple per logical expert."""
    text = config.get("text_config") or config
    count = text.get("n_routed_experts")
    if not isinstance(count, int) or count < 1:
        raise ValueError("Expected a positive n_routed_experts")
    layers = _mlp_layers(config)
    selected = set()
    for index, kind in enumerate(layers):
        if kind != "sparse":
            continue
        prefixes = [
            f"{root}.layers.{index}.mlp.experts" for root in ("model", "language_model.model", "model.language_model")
        ]
        matches = [prefix for prefix in prefixes if f"{prefix}.0.gate_proj.weight" in names]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous expert 0 gate_proj at layer {index}")
        for expert in range(count):
            for projection in EXPERT_PROJECTIONS:
                name = f"{matches[0]}.{expert}.{projection}.weight"
                if name not in names:
                    raise ValueError(f"Missing routed weight {name}")
                selected.add(name)
    return selected
