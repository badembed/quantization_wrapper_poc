from enum import Enum

from torch import Tensor, nn

from .observer import QParams, QuantSpec


class Mode(Enum):
    CALIB = "CALIB"
    QUANT = "QUANT"


class QuantLinear(nn.Module):
    """Observe or fake-quantize the output of a linear layer."""

    def __init__(self, module: nn.Linear, activation: QuantSpec) -> None:
        super().__init__()
        self.module = module
        self.obs_act_out = activation.make_observer()
        self._mode = Mode.CALIB

    @property
    def mode(self) -> Mode:
        return self._mode

    def freeze_qparams(self) -> QParams:
        qparams = self.obs_act_out.freeze()
        self._mode = Mode.QUANT
        return qparams

    def forward(self, x: Tensor) -> Tensor:
        output = self.module(x)
        if self._mode is Mode.CALIB:
            self.obs_act_out.collect(output)
            return output
        return self.obs_act_out.fake_quant(output)
