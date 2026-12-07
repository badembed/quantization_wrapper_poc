from enum import Enum

import torch.nn.functional as F
from torch import Tensor, nn

from .observer import QParams, QuantSpec


class Mode(Enum):
    CALIB = "CALIB"
    QUANT = "QUANT"


class QuantLinear(nn.Module):
    """Observe or fake-quantize the output of a linear layer."""

    def __init__(
        self,
        module: nn.Linear,
        activation: QuantSpec,
        *,
        weight_qparams: QParams | None = None,
    ) -> None:
        super().__init__()
        self.module = module
        self.obs_act_out = activation.make_observer()
        self.weight_qparams = weight_qparams
        self._mode = Mode.CALIB

    @property
    def mode(self) -> Mode:
        return self._mode

    def freeze_qparams(self) -> QParams:
        qparams = self.obs_act_out.freeze()
        self._mode = Mode.QUANT
        return qparams

    def forward(self, x: Tensor) -> Tensor:
        if self._mode is Mode.CALIB:
            output = self.module(x)
            self.obs_act_out.collect(output)
            return output

        if self.weight_qparams is None:
            output = self.module(x)
        else:
            weight = self.weight_qparams.fake_quant(self.module.weight)
            output = F.linear(x, weight, self.module.bias)
        return self.obs_act_out.fake_quant(output)
