# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

ASSETS = Path(__file__).resolve().parents[2] / "e2e/pull_request/four_card/glm53flash_assets"


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(ASSETS.parents[4] / "examples/quantization/hif8"))
    return tuple(
        importlib.import_module(name) for name in ("export_w8a8_hif8", "verify_w8a8_hif8_export", "glm5_attention")
    )


@pytest.mark.parametrize("dsa,kda", [(False, False), (True, False), (False, True), (True, True)])
def test_attention_export(tmp_path, monkeypatch, dsa, kda, tools):
    exporter, verifier, _ = tools
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    config = json.loads((ASSETS / "config.json").read_text())
    (src / "config.json").write_text(json.dumps({"text_config": config}))
    template = json.loads((ASSETS / "quant.json").read_text())
    names = []
    for index, kind in enumerate(config["layer_types"]):
        source = "model.layers.0." if kind == "linear_attention" else "model.layers.3."
        names.extend(
            key.replace(source, f"model.layers.{index}.") for key in template if key.startswith(source + "self_attn.")
        )
    names.extend(
        [
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.9.self_attn.o_proj.weight",
            "model.layers.0.mlp.experts.0.up_proj.weight",
        ]
    )
    for idx in range(2):
        save_file(
            {key: torch.ones(4, 8, dtype=torch.bfloat16) for key in names[idx::2]}, str(src / f"{idx}.safetensors")
        )
    monkeypatch.setattr(exporter, "to_hif8_codes", lambda x, device: x.to(torch.uint8))
    desc = exporter.export(src, dst, exporter.DEFAULT_INCLUDE, 16, "cast", 16, "cpu", include_dsa=dsa, include_kda=kda)
    report = verifier.verify(dst)
    assert not report.errors, report.errors
    selected = {name for name in names if desc[name] == "W8A8_HIF8"}
    assert len(selected) == 2 + 4 * 2 * dsa + 9 * 7 * kda
    assert ("model.layers.3.self_attn.o_proj.weight" in selected) == dsa
    assert ("model.layers.0.self_attn.o_proj.weight" in selected) == kda
    assert ("model.layers.0.self_attn.forget_gate.f_a_proj.weight" in selected) == kda
    assert not any(
        "indexer" in key or "kv_b_proj" in key or "experts." in key or "layers.9." in key for key in selected
    )
    for shard in dst.glob("*.safetensors"):
        tensors = load_file(str(shard))
        for name in selected.intersection(tensors):
            torch.testing.assert_close(tensors[name + "_scale"], torch.full((4, 1), 1 / 16))


@pytest.mark.parametrize(
    "layers", [[], ["unknown", "linear_attention"], ["deepseek_sparse_attention", "linear_attention"]]
)
def test_invalid_or_missing_attention_weights(layers, tools):
    with pytest.raises(ValueError):
        tools[2].attention_weights({"layer_types": layers}, [], dsa=False, kda=True)


@pytest.mark.parametrize(
    "leaves",
    [
        ("q_a_proj", "kv_a_proj_with_mqa"),
        ("q_proj", "k_proj", "v_proj", "b_proj", "forget_gate.f_a_proj", "g_a_proj"),
    ],
)
@pytest.mark.parametrize("missing", [False, True])
def test_reject_partial_pack(leaves, missing, tools):
    verifier = tools[1]
    names = [f"model.layers.0.self_attn.{leaf}.weight" for leaf in leaves]
    desc = dict.fromkeys(names, "W8A8_HIF8")
    if missing:
        del desc[names[-1]]
    else:
        desc[names[-1]] = "FLOAT"
    report = verifier.Report()
    verifier._check_fused_groups(desc, desc, report)
    assert len(report.errors) == 1
