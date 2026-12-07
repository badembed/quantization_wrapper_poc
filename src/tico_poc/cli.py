import argparse

import torch
from torch import Tensor

from .model import ToyModel
from .observer import FixedScaleObserver, QuantSpec
from .wrapper import QuantLinear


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
    activation = QuantSpec(observer=FixedScaleObserver, scale=0.5)
    block = QuantLinear(model.blocks[0], activation).eval()

    for value in (0.3, 0.7, 1.0):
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


def main() -> None:
    demos = {"float": show_float, "observer": show_observer}
    parser = argparse.ArgumentParser(description="Follow a small quantization example.")
    parser.add_argument("demo", choices=demos)
    demos[parser.parse_args().demo]()
