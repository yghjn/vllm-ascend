# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples/quantization/hif8"))
    exporter = importlib.import_module("export_w8a8_hif8")
    monkeypatch.setattr(exporter, "to_hif8_codes", lambda x, device: x.to(torch.uint8))
    return exporter, importlib.import_module("verify_w8a8_hif8_export")


def _source(src, missing=None):
    src.mkdir()
    config = {"num_hidden_layers": 2, "mlp_layer_types": ["dense", "sparse"], "n_routed_experts": 2}
    (src / "config.json").write_text(json.dumps({"text_config": config}))
    names = []
    for expert in range(2):
        tensors = {}
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            if (expert, leaf) == missing:
                continue
            name = f"model.language_model.layers.1.mlp.experts.{expert}.{leaf}.weight"
            names.append(name)
            shape = (8, 4) if leaf == "down_proj" else (4, 8)
            tensors[name] = torch.full(shape, expert + 1, dtype=torch.bfloat16)
        if expert == 0:
            for leaf in ("0.mlp.down_proj", "1.mlp.gate", "1.mlp.shared_experts.up_proj", "2.mlp.experts.0.up_proj"):
                tensors[f"model.language_model.layers.{leaf}.weight"] = torch.ones(8, 4, dtype=torch.bfloat16)
        save_file(tensors, str(src / f"{expert}.safetensors"))
    return names


@pytest.mark.parametrize("enabled", [False, True])
def test_routed_export(tmp_path, tools, enabled):
    exporter, verifier = tools
    src, dst = tmp_path / "src", tmp_path / "dst"
    names = _source(src)
    desc = exporter.export(
        src, dst, exporter.DEFAULT_INCLUDE, 16, "dynamic_pertensor", 16, "cpu", include_routed_experts=enabled
    )
    report = verifier.verify(dst)
    assert not report.errors, report.errors
    for key in ("1.mlp.gate", "1.mlp.shared_experts.up_proj", "2.mlp.experts.0.up_proj"):
        assert desc[f"model.language_model.layers.{key}.weight"] == "FLOAT"
    for expert in range(2):
        tensors = load_file(str(dst / f"{expert}.safetensors"))
        for name in names[expert * 3 : expert * 3 + 3]:
            assert desc[name] == ("W8A8_HIF8" if enabled else "FLOAT")
            assert tensors[name].dtype == (torch.uint8 if enabled else torch.bfloat16)
            if enabled:
                scale = tensors[name + "_scale"]
                torch.testing.assert_close(scale, torch.full((tensors[name].shape[0], 1), (expert + 1) / 16))
                assert torch.count_nonzero(tensors[name + "_offset"]) == 0
    if enabled:
        for name in names[-3:]:
            desc[name] = "FLOAT"
        (dst / verifier.DESCRIPTION).write_text(json.dumps(desc))
        assert any("Inconsistent routed" in error for error in verifier.verify(dst).errors)


@pytest.mark.parametrize("missing", [(0, "gate_proj"), (1, "down_proj"), (1, "up_proj")])
def test_incomplete_experts_fail_before_writing(tmp_path, tools, missing):
    exporter, _ = tools
    src, dst = tmp_path / "src", tmp_path / "dst"
    _source(src, missing)
    with pytest.raises(ValueError, match="Missing"):
        exporter.export(src, dst, exporter.DEFAULT_INCLUDE, 16, "cast", 16, "cpu", include_routed_experts=True)
    assert not dst.exists()
