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


@pytest.mark.parametrize("bad", ["top", "nested", "scale_inv", "fp8", "int8", "description", "weight_scale"])
def test_preflight_before_first_shard(tmp_path, monkeypatch, tools, bad):
    exporter, _, _ = tools
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    config = {"text_config": {"num_hidden_layers": 2}}
    if bad in ("top", "nested"):
        (config if bad == "top" else config["text_config"])["quantization_config"] = {"quant_method": "fp8"}
    if bad == "description":
        (src / "quant_model_description.json").write_text("{}")
    (src / "config.json").write_text(json.dumps(config))
    weight = torch.ones(4, 8, dtype=torch.bfloat16)
    save_file({"model.layers.0.mlp.up_proj.weight": weight}, str(src / "a.safetensors"))
    name = "model.layers.1.mlp.down_proj.weight"
    if bad == "fp8":
        name = "model.layers.1.self_attn.kv_b_proj.weight"
        weight = weight.to(torch.float8_e4m3fn)
    elif bad == "int8":
        weight = weight.to(torch.int8)
    elif bad in ("scale_inv", "weight_scale"):
        name += "_scale_inv" if bad == "scale_inv" else "_scale"
    save_file({name: weight}, str(src / "b.safetensors"))
    monkeypatch.setattr(exporter, "to_hif8_codes", lambda *_: pytest.fail("cast before preflight"))
    with pytest.raises(ValueError, match="BF16"):
        exporter.export(src, dst, exporter.DEFAULT_INCLUDE, 16, "cast", 16, "cpu")
    assert not dst.exists()


def test_full_decoder_selection(tmp_path, monkeypatch, tools):
    exporter, verifier, attn = tools
    config = {
        "text_config": {
            "num_hidden_layers": 2,
            "layer_types": [attn.DSA, attn.KDA],
            "mlp_layer_types": ["dense", "sparse"],
            "n_routed_experts": 2,
        }
    }

    def triple(prefix):
        return {f"model.layers.{prefix}.{leaf}_proj.weight" for leaf in ("gate", "up", "down")}

    dense = triple("0.mlp")
    shared = triple("1.mlp.shared_experts")
    routed = triple("1.mlp.experts.0") | triple("1.mlp.experts.1")
    attention = {
        f"model.layers.{i}.self_attn.{leaf}.weight"
        for i, kind in enumerate([attn.DSA, attn.KDA])
        for leaf in attn.PROJECTIONS[kind]
    }
    expected = dense | shared | routed | attention
    excluded = (
        triple("2.mlp")
        | triple("2.mlp.shared_experts")
        | triple("2.mlp.experts.0")
        | {
            "model.layers.2.self_attn.o_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.0.self_attn.kv_b_proj.weight",
            "model.layers.0.self_attn.indexer.wk.weight",
            "model.layers.1.self_attn.conv1d.weight",
            "model.visual.layers.0.mlp.up_proj.weight",
        }
    )
    names = expected | excluded
    assert exporter.select_weights(config, names) == dense
    assert exporter.select_weights(config, names, include_shared_experts=True) == dense | shared
    assert exporter.select_weights(config, names, (), include_all=True) == expected
    assert exporter.select_weights(config, names, ("up_proj", "o_proj")) == {
        n for n in dense | shared | attention if n.endswith((".up_proj.weight", ".o_proj.weight"))
    }
    with pytest.raises(ValueError, match="Missing"):
        exporter.select_weights(config, names - {next(iter(shared))}, include_shared_experts=True)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(config))
    save_file({n: torch.ones(4, 4, dtype=torch.bfloat16) for n in names}, str(src / "model.safetensors"))
    monkeypatch.setattr(exporter, "to_hif8_codes", lambda x, _: x.to(torch.uint8))
    desc = exporter.export(src, dst, exporter.DEFAULT_INCLUDE, 16, "cast", 16, "cpu", include_all=True)
    assert {n for n in names if desc[n] == "W8A8_HIF8"} == expected
    assert all(desc[n] == "FLOAT" for n in excluded)
    report = verifier.verify(dst)
    assert not report.errors, report.errors
