# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash projection selection shared by the standalone HiF8 tools."""

from __future__ import annotations

from collections.abc import Iterable

import regex as re

DSA = "deepseek_sparse_attention"
KDA = "linear_attention"
DSA_PACK = ("q_a_proj", "kv_a_proj_with_mqa")
KDA_PACK = ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj")
PROJECTIONS = {
    DSA: (*DSA_PACK, "q_b_proj", "o_proj"),
    KDA: (*KDA_PACK, "f_b_proj", "g_b_proj", "o_proj"),
}


def attention_weights(config: dict, names: Iterable[str], *, dsa: bool, kda: bool) -> set[str]:
    """Resolve exact source names. Only the main decoder participates, never MTP."""
    text = config.get("text_config") or config
    layers = text.get("layer_types")
    if not isinstance(layers, list) or not layers or len(layers) != text.get("num_hidden_layers", len(layers)):
        raise ValueError("Expected one layer_types entry per decoder layer")
    wanted = {kind for kind, enabled in ((DSA, dsa), (KDA, kda)) if enabled}
    for kind in wanted:
        if kind not in layers:
            raise ValueError(f"No {kind} layers in layer_types")

    available: dict[tuple[int, str], str] = {}
    for name in names:
        match = re.fullmatch(
            r"(?:model|model\.language_model|language_model\.model)\.layers\.(\d+)\.self_attn\.(?:forget_gate\.)?(\w+)\.weight",
            name,
        )
        if match:
            key = (int(match[1]), match[2])
            if key in available:
                raise ValueError(f"Ambiguous projection: {available[key]} and {name}")
            available[key] = name

    selected = set()
    for index, kind in enumerate(layers):
        if kind not in PROJECTIONS:
            raise ValueError(f"Unknown layer_types[{index}]: {kind!r}")
        if kind in wanted:
            for leaf in PROJECTIONS[kind]:
                if (index, leaf) not in available:
                    raise ValueError(f"Missing {kind} projection at layers.{index}.self_attn.{leaf}")
                selected.add(available[index, leaf])
    return selected
