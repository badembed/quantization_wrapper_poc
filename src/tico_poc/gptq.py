from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model import BlockTrace, ToyModel
from .observer import QParams


@dataclass(frozen=True)
class GPTQConfig:
    weight_qparams: QParams = QParams(scale=0.25, zero_point=0)
    trace: BlockTrace | None = None


class GPTQQuantizer:
    """Replay calibration inputs with a fixed-grid stand-in for the GPTQ solver."""

    def __init__(self, config: GPTQConfig) -> None:
        self.config = config
        self.inputs: list[Tensor] = []

    def prepare(self, model: ToyModel) -> ToyModel:
        if not all(isinstance(block, nn.Linear) for block in model.blocks):
            raise TypeError("GPTQ preparation expects plain nn.Linear blocks")
        return deepcopy(model)

    def calibrate(
        self, _model: ToyModel, x: Tensor, _trace: BlockTrace | None
    ) -> None:
        self.inputs.append(x.detach().clone())

    def quantize_weight(
        self, weight: Tensor, inputs: Sequence[Tensor]
    ) -> tuple[Tensor, QParams]:
        if not inputs:
            raise RuntimeError("Collect calibration inputs before quantizing weights")
        # A GPTQ solver would use the inputs to choose the quantized weights.
        qparams = self.config.weight_qparams
        return qparams.fake_quant(weight), qparams

    @torch.no_grad()
    def convert(self, model: ToyModel) -> ToyModel:
        inputs = self.inputs
        weights = []
        for index, block in enumerate(model.blocks):
            weight, qparams = self.quantize_weight(block.weight, inputs)
            weights.append((weight, qparams))
            outputs = []
            for x in inputs:
                output = F.linear(x, weight, block.bias)
                if self.config.trace is not None:
                    self.config.trace(index, x, output)
                outputs.append(output)
            inputs = outputs

        for index, (block, (weight, qparams)) in enumerate(
            zip(model.blocks, weights, strict=True)
        ):
            block.weight.copy_(weight)
            model.weight_qparams[index] = qparams
        self.inputs.clear()
        return model
