import argparse

import torch
from torch import Tensor

from . import GPTQConfig, PTQConfig, convert, prepare
from .model import ToyModel
from .observer import FixedScaleObserver, QuantSpec
from .wrapper import QuantLinear


ACTIVATION = QuantSpec(observer=FixedScaleObserver, scale=0.5)
CALIBRATION_VALUES = (0.3, 0.7, 1.0)


def _print_block(index: int, x: Tensor, output: Tensor) -> None:
    print(f"L{index}: {x.item():.3f} -> {output.item():.3f}")


@torch.no_grad()
def show_float() -> None:
    model = ToyModel().eval()
    output = model(torch.tensor([[0.7]]), trace=_print_block)
    print(f"Model output: {output.item():.3f}")


@torch.no_grad()
def show_observer() -> None:
    model = ToyModel().eval()
    block = QuantLinear(model.blocks[0], ACTIVATION).eval()

    for value in CALIBRATION_VALUES:
        output = block(torch.tensor([[value]]))
        print(f"{block.mode.value} L0: {value:.3f} -> {output.item():.3f}")

    observer = block.obs_act_out
    print(
        f"Observed {observer.batches_seen} batches, "
        f"range [{observer.min_value:.3f}, {observer.max_value:.3f}]"
    )
    qparams = block.freeze_qparams()
    print(f"Frozen: scale={qparams.scale}, zero_point={qparams.zero_point}")
    output = block(torch.tensor([[0.7]]))
    print(f"{block.mode.value} L0: 0.700 -> {output.item():.3f}")


@torch.no_grad()
def show_ptq() -> None:
    prepared = prepare(ToyModel().eval(), PTQConfig(activation=ACTIVATION))
    for value in CALIBRATION_VALUES:
        print(f"CALIB input: {value:.3f}")
        prepared(torch.tensor([[value]]), trace=_print_block)

    quantized = convert(prepared)
    print("convert() froze both output observers")
    print("QUANT input: 0.700")
    output = quantized(torch.tensor([[0.7]]), trace=_print_block)
    print(f"Model output: {output.item():.3f}")


@torch.no_grad()
def show_separate() -> None:
    samples = [torch.tensor([[value]]) for value in CALIBRATION_VALUES]
    print("GPTQ weight-only replay")
    gptq = prepare(ToyModel().eval(), GPTQConfig(trace=_print_block))
    for sample in samples:
        gptq(sample)
    weight_model = convert(gptq)
    for index, qparams in weight_model.weight_qparams.items():
        weight = weight_model.blocks[index].weight.item()
        print(
            f"L{index} weight={weight:.3f}, scale={qparams.scale}, "
            f"zero_point={qparams.zero_point}"
        )

    print("PTQ activation calibration with GPTQ weight parameters")
    ptq = prepare(weight_model, PTQConfig(activation=ACTIVATION))
    for sample in samples:
        ptq(sample, trace=_print_block)
    quantized = convert(ptq)

    print("Inference input: 0.700")
    output = quantized(torch.tensor([[0.7]]), trace=_print_block)
    print(f"Model output: {output.item():.3f}")


def main() -> None:
    demos = {
        "float": show_float,
        "observer": show_observer,
        "ptq": show_ptq,
        "separate": show_separate,
    }
    parser = argparse.ArgumentParser(description="Follow a small quantization example.")
    parser.add_argument("demo", choices=demos)
    demos[parser.parse_args().demo]()
