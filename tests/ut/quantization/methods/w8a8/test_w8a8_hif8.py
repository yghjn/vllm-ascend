from unittest.mock import MagicMock, Mock, patch

import torch
import torch_npu

from tests.ut.base import TestBase
from vllm_ascend.device.hardware_profile import WeightFormat
from vllm_ascend.quantization.methods.w8a8.w8a8_hif8 import (
    DEFAULT_HIF8_ACT_QUANT_MODE,
    DEFAULT_HIF8_DST_TYPE_MAX,
    HIF8_ACT_QUANT_MODES,
    AscendW8A8HIF8LinearMethod,
)

MODULE = "vllm_ascend.quantization.methods.w8a8.w8a8_hif8"


def _mock_quant_config(quant_description=None):
    vllm_config = Mock()
    vllm_config.quant_config = Mock()
    vllm_config.quant_config.quant_description = quant_description or {}
    return vllm_config


def _build_method(quant_description=None):
    """Build the scheme with the A5 gate satisfied and a chosen recipe."""
    with (
        patch(f"{MODULE}.require_hif8_weight_format"),
        patch(f"{MODULE}.get_current_vllm_config", return_value=_mock_quant_config(quant_description)),
    ):
        return AscendW8A8HIF8LinearMethod()


class TestHIF8Gate(TestBase):
    """T1: the scheme must refuse to construct off A5."""

    def test_rejects_hardware_without_hif8(self):
        profile = Mock()
        profile.supports_weight_format.return_value = False
        with (
            patch(
                "vllm_ascend.quantization.methods.base.get_current_hardware_profile",
                return_value=profile,
            ),
            self.assertRaises(NotImplementedError) as ctx,
        ):
            AscendW8A8HIF8LinearMethod()
        self.assertIn("950", str(ctx.exception))
        profile.supports_weight_format.assert_called_once_with(WeightFormat.HIF8)

    def test_accepts_hardware_with_hif8(self):
        profile = Mock()
        profile.supports_weight_format.return_value = True
        with (
            patch(
                "vllm_ascend.quantization.methods.base.get_current_hardware_profile",
                return_value=profile,
            ),
            patch(f"{MODULE}.get_current_vllm_config", return_value=_mock_quant_config()),
        ):
            method = AscendW8A8HIF8LinearMethod()
        self.assertEqual(method.act_quant_mode, DEFAULT_HIF8_ACT_QUANT_MODE)


class TestHIF8Options(TestBase):
    """T3: the activation recipe comes from the checkpoint metadata."""

    def test_defaults(self):
        method = _build_method()
        self.assertEqual(method.act_quant_mode, "dynamic_pertensor")
        self.assertEqual(method.dst_type_max, DEFAULT_HIF8_DST_TYPE_MAX)
        self.assertEqual(method.act_quant_type, torch_npu.hifloat8)

    def test_every_supported_mode_is_accepted(self):
        for mode in HIF8_ACT_QUANT_MODES:
            method = _build_method({"hif8_act_quant_mode": mode})
            self.assertEqual(method.act_quant_mode, mode)

    def test_custom_dst_type_max(self):
        method = _build_method({"hif8_dst_type_max": 0})
        self.assertEqual(method.dst_type_max, 0.0)

    def test_illegal_mode_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _build_method({"hif8_act_quant_mode": "per_group"})
        self.assertIn("hif8_act_quant_mode", str(ctx.exception))

    def test_dst_type_max_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            _build_method({"hif8_dst_type_max": 40000})

    def test_dst_type_max_not_a_number_raises(self):
        with self.assertRaises(ValueError):
            _build_method({"hif8_dst_type_max": "wide"})


class TestHIF8Params(TestBase):
    """T2: parameter shapes and dtypes."""

    def setUp(self):
        self.method = _build_method()

    def test_get_weight_is_uint8(self):
        for input_size, output_size in [(64, 128), (256, 512), (1024, 2048)]:
            weight = self.method.get_weight(input_size, output_size, torch.bfloat16)
            self.assertEqual(len(weight), 1)
            # torch has no HiFloat8 dtype; the payload travels as uint8.
            self.assertEqual(weight["weight"].dtype, torch.uint8)
            self.assertEqual(weight["weight"].shape, (output_size, input_size))

    def test_get_perchannel_param(self):
        for dtype in (torch.bfloat16, torch.float16):
            params = self.method.get_perchannel_param(128, dtype)
            self.assertEqual(params["weight_scale"].dtype, torch.float32)
            self.assertEqual(params["weight_scale"].shape, (128, 1))
            self.assertEqual(params["weight_offset"].dtype, dtype)
            self.assertEqual(params["weight_offset"].shape, (128, 1))

    def test_no_pertensor_param(self):
        # Nothing is calibrated offline, so there is no input_scale to load.
        self.assertEqual(self.method.get_pertensor_param(torch.bfloat16), {})

    def test_weight_switch_is_off(self):
        self.assertFalse(self.method.supports_weight_switch)


class TestHIF8Apply(TestBase):
    """T3: the four activation paths reach the kernels with the right args."""

    out_features = 256
    in_features = 128
    num_tokens = 32

    def _layer(self):
        layer = MagicMock()
        layer.weight = torch.zeros(self.in_features, self.out_features, dtype=torch.uint8)
        layer.weight_scale = torch.ones(self.out_features, dtype=torch.float32)
        return layer

    def test_dynamic_pertensor(self):
        method = _build_method({"hif8_act_quant_mode": "dynamic_pertensor", "hif8_dst_type_max": 16})
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        scale = torch.tensor([0.25], dtype=torch.float32)

        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)) as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(self.num_tokens, self.out_features)),
        ):
            method.apply(self._layer(), x)
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        mock_quant.assert_called_once()
        quant_kwargs = mock_quant.call_args.kwargs
        self.assertEqual(quant_kwargs["quant_mode"], "pertensor")
        self.assertEqual(quant_kwargs["dst_type"], torch_npu.hifloat8)
        self.assertEqual(quant_kwargs["dst_type_max"], 16.0)
        # A (1,) per-tensor scale is broadcast over the rows, because
        # npu_quant_matmul indexes pertoken_scale per row.
        self.assertEqual(matmul_kwargs["pertoken_scale"].shape, (self.num_tokens,))
        self.assertTrue(torch.allclose(matmul_kwargs["pertoken_scale"], scale.expand(self.num_tokens)))
        self.assertEqual(matmul_kwargs["x1_dtype"], torch_npu.hifloat8)
        self.assertEqual(matmul_kwargs["x2_dtype"], torch_npu.hifloat8)
        self.assertIsNone(matmul_kwargs["bias"])

    def test_dynamic_pertoken(self):
        method = _build_method({"hif8_act_quant_mode": "dynamic_pertoken"})
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        scale = torch.rand(self.num_tokens, dtype=torch.float32)

        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)) as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(self.num_tokens, self.out_features)),
        ):
            method.apply(self._layer(), x)
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        self.assertEqual(mock_quant.call_args.kwargs["quant_mode"], "pertoken")
        # A per-token scale is already one value per row and is passed through.
        self.assertIs(matmul_kwargs["pertoken_scale"], scale)

    def test_static_pertensor_uses_unit_scale(self):
        method = _build_method({"hif8_act_quant_mode": "static_pertensor"})
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)

        with (
            patch("torch_npu.npu_dtype_cast", return_value=quantized) as mock_cast,
            patch("torch_npu.npu_dynamic_quant") as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(self.num_tokens, self.out_features)),
        ):
            method.apply(self._layer(), x)
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        mock_quant.assert_not_called()
        mock_cast.assert_called_once_with(x, torch_npu.hifloat8)
        self.assertEqual(matmul_kwargs["pertoken_scale"].shape, (self.num_tokens,))
        self.assertTrue(torch.all(matmul_kwargs["pertoken_scale"] == 1.0))

    def test_cast_passes_no_activation_scale(self):
        method = _build_method({"hif8_act_quant_mode": "cast"})
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)

        with (
            patch("torch_npu.npu_dtype_cast", return_value=quantized) as mock_cast,
            patch("torch_npu.npu_dynamic_quant") as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(self.num_tokens, self.out_features)),
        ):
            method.apply(self._layer(), x)
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        mock_quant.assert_not_called()
        mock_cast.assert_called_once_with(x, torch_npu.hifloat8)
        self.assertIsNone(matmul_kwargs["pertoken_scale"])

    def test_bias_is_added_outside_the_matmul(self):
        method = _build_method()
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        scale = torch.tensor([0.5], dtype=torch.float32)
        matmul_out = torch.ones(self.num_tokens, self.out_features)
        bias = torch.full((self.out_features,), 2.0)

        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)),
            patch("torch_npu.npu_quant_matmul", return_value=matmul_out),
        ):
            output = method.apply(self._layer(), x, bias=bias)
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        self.assertIsNone(matmul_kwargs["bias"])
        self.assertTrue(torch.allclose(output, matmul_out + bias))

    def test_three_dim_input_is_flattened_and_restored(self):
        method = _build_method()
        x = torch.randn(2, self.num_tokens, self.in_features)
        rows = 2 * self.num_tokens
        quantized = torch.zeros(rows, self.in_features, dtype=torch.uint8)
        scale = torch.tensor([0.25], dtype=torch.float32)
        layer = self._layer()

        with (
            patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)) as mock_quant,
            patch("torch_npu.npu_quant_matmul", return_value=torch.zeros(rows, self.out_features)),
        ):
            output = method.apply(layer, x)
            matmul_args = torch_npu.npu_quant_matmul.call_args.args
            matmul_kwargs = torch_npu.npu_quant_matmul.call_args.kwargs

        # The kernel only takes 2-D operands here, so the leading dimensions
        # are collapsed for the call and restored on the output.
        self.assertEqual(mock_quant.call_args.args[0].shape, (rows, self.in_features))
        self.assertEqual(matmul_args[0].shape, (rows, self.in_features))
        self.assertIs(matmul_args[1], layer.weight)
        self.assertIs(matmul_args[2], layer.weight_scale)
        self.assertEqual(matmul_kwargs["pertoken_scale"].shape, (rows,))
        self.assertEqual(output.shape, (2, self.num_tokens, self.out_features))

    def test_prepare_input_for_overlap(self):
        method = _build_method()
        x = torch.randn(self.num_tokens, self.in_features)
        quantized = torch.zeros(self.num_tokens, self.in_features, dtype=torch.uint8)
        scale = torch.tensor([0.5], dtype=torch.float32)
        with patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scale)):
            prepared = method.prepare_input_for_overlap(self._layer(), x)
        self.assertIs(prepared.quantized, quantized)
        self.assertIs(prepared.scale, scale)
        self.assertEqual(prepared.output_dtype, x.dtype)

    def test_prepare_input_for_overlap_skips_3d(self):
        method = _build_method()
        self.assertIsNone(
            method.prepare_input_for_overlap(self._layer(), torch.randn(2, self.num_tokens, self.in_features))
        )


class TestHIF8ProcessWeights(TestBase):
    """T2: weights are transposed and left in ND."""

    def test_process_weights_after_loading(self):
        method = _build_method()
        out_features, in_features = 256, 128
        layer = Mock()
        layer.weight = torch.nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.uint8), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(torch.rand(out_features, 1), requires_grad=False)
        layer.weight_offset = torch.nn.Parameter(torch.rand(out_features, 1), requires_grad=False)

        method.process_weights_after_loading(layer)

        # HiFloat8 weights stay ND: the transpose is the only layout change,
        # so the data is still a plain contiguous uint8 tensor afterwards.
        self.assertEqual(layer.weight.data.shape, (in_features, out_features))
        self.assertEqual(layer.weight.data.dtype, torch.uint8)
        self.assertTrue(layer.weight.data.is_contiguous())
        self.assertEqual(layer.weight_scale.data.shape, (out_features,))
        self.assertEqual(layer.weight_scale_fp32.dtype, torch.float32)
        self.assertEqual(layer.weight_offset.data.shape, (out_features,))


class TestHIF8Registration(TestBase):
    """T2: ModelSlim dispatches the W8A8_HIF8 string to this scheme."""

    def test_registered_for_linear(self):
        from vllm_ascend.quantization.methods.registry import get_scheme_class

        self.assertIs(get_scheme_class("W8A8_HIF8", "linear"), AscendW8A8HIF8LinearMethod)

    def test_not_registered_for_other_layer_types(self):
        from vllm_ascend.quantization.methods.registry import get_scheme_class

        # MoE and attention HiFloat8 are out of scope for this change.
        self.assertIsNone(get_scheme_class("W8A8_HIF8", "moe"))
