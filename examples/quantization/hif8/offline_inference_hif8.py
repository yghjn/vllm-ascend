# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve a W8A8_HIF8 checkpoint and compare it against its BF16 source.

Third step of the HiFloat8 flow, after ``export_w8a8_hif8.py`` and
``verify_w8a8_hif8_export.py``. Needs an Ascend 950 (A5): the HiFloat8 matmul
exists nowhere else, and the scheme refuses to build on other hardware rather
than fail ten minutes into weight loading.

``quantization="ascend"`` is the whole configuration -- the recipe in
``quant_model_description.json`` selects the scheme per layer, so nothing here
names HiFloat8.

With ``--baseline`` the same prompts are run against the BF16 source model in a
second engine and the two token streams are reported side by side. That is a
drift check on greedy decoding, not an accuracy benchmark: use the accuracy
suites for numbers.

The activation recipe is a property of the checkpoint, so ``--act-quant-mode``
rewrites that one key in the model directory rather than re-exporting. Weight
quantization is independent of it, which is what makes the ablation cheap.

Usage::

    python offline_inference_hif8.py --model /models/GLM-5.3-Flash-W8A8-HIF8 --tensor-parallel-size 4
    python offline_inference_hif8.py --model ... --act-quant-mode cast
    python offline_inference_hif8.py --model ... --baseline /models/GLM-5.3-Flash
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams

ACT_QUANT_MODES = ("dynamic_pertensor", "dynamic_pertoken", "static_pertensor", "cast")
DESCRIPTION = "quant_model_description.json"

PROMPTS = (
    "The Ascend 950 accelerator is",
    "Explain in one sentence why 8-bit floating point helps inference:",
    "List three prime numbers:",
)


def set_act_quant_mode(model: Path, mode: str) -> None:
    """Rewrite the checkpoint-level activation recipe in place."""
    if mode not in ACT_QUANT_MODES:
        raise SystemExit(f"--act-quant-mode has to be one of {ACT_QUANT_MODES}")
    path = model / DESCRIPTION
    if not path.exists():
        raise SystemExit(f"{path} does not exist; is this a W8A8_HIF8 checkpoint?")
    description = json.loads(path.read_text())
    previous = description.get("hif8_act_quant_mode")
    if previous == mode:
        print(f"hif8_act_quant_mode is already {mode!r}")
        return
    description["hif8_act_quant_mode"] = mode
    path.write_text(json.dumps(description, indent=2, sort_keys=True))
    print(f"rewrote {path}: hif8_act_quant_mode {previous!r} -> {mode!r}")


def generate(model: str, args, quantized: bool) -> list[str]:
    """Run the shared prompts through one engine and return the continuations.

    The engine is dropped before the caller builds another, so the quantized
    and BF16 runs do not have to fit on the cards at the same time.
    """
    engine = LLM(
        model=model,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        **({"quantization": "ascend"} if quantized else {}),
    )
    # Greedy, so the comparison below is meaningful.
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    outputs = engine.generate(list(PROMPTS), params)
    del engine
    return [output.outputs[0].text for output in outputs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="W8A8_HIF8 checkpoint directory")
    parser.add_argument("--baseline", type=Path, default=None, help="BF16 source checkpoint, run for comparison")
    parser.add_argument(
        "--act-quant-mode",
        default=None,
        choices=ACT_QUANT_MODES,
        help="rewrite the checkpoint's activation recipe before serving",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    if args.act_quant_mode is not None:
        set_act_quant_mode(args.model, args.act_quant_mode)

    description = json.loads((args.model / DESCRIPTION).read_text())
    print(
        f"serving {args.model} with mode="
        f"{description.get('hif8_act_quant_mode', 'dynamic_pertensor (default)')}, "
        f"dst_type_max={description.get('hif8_dst_type_max', '16.0 (default)')}\n"
    )
    quantized = generate(str(args.model), args, quantized=True)

    baseline = generate(str(args.baseline), args, quantized=False) if args.baseline else None
    for index, prompt in enumerate(PROMPTS):
        print(f"\n--- prompt: {prompt!r}")
        print(f"  W8A8_HIF8: {quantized[index]!r}")
        if baseline is not None:
            print(f"  BF16     : {baseline[index]!r}")
            print(f"  identical: {quantized[index] == baseline[index]}")
    if baseline is not None:
        matches = sum(quantized[i] == baseline[i] for i in range(len(PROMPTS)))
        print(f"\n{matches}/{len(PROMPTS)} greedy continuations identical to BF16")
        print("A mismatch is expected from quantization; this is a drift check, not an accuracy result.")


if __name__ == "__main__":
    main()
