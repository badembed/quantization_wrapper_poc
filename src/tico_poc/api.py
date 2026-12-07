from collections.abc import Callable

from torch import Tensor, nn

from .model import ToyModel
from .ptq import PTQConfig, PTQQuantizer


class PreparedModel(nn.Module):
    """A callable model with the quantizer that prepared it."""

    def __init__(self, model: ToyModel, quantizer: PTQQuantizer) -> None:
        super().__init__()
        self.model = model
        self.quantizer = quantizer
        self.training = model.training

    def forward(
        self,
        x: Tensor,
        *,
        trace: Callable[[int, Tensor, Tensor], None] | None = None,
    ) -> Tensor:
        return self.model(x, trace=trace)


def prepare(model: ToyModel, config: PTQConfig) -> PreparedModel:
    """Prepare a copy of the model for calibration."""
    if not isinstance(config, PTQConfig):
        raise TypeError(f"Unsupported quantization config: {type(config).__name__}")
    quantizer = PTQQuantizer(config)
    return PreparedModel(quantizer.prepare(model), quantizer)


def convert(prepared: PreparedModel) -> ToyModel:
    """Finalize the prepared model with its quantizer."""
    return prepared.quantizer.convert(prepared.model)
