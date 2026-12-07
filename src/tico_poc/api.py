from torch import Tensor, nn

from .gptq import GPTQConfig, GPTQQuantizer
from .model import BlockTrace, ToyModel
from .ptq import PTQConfig, PTQQuantizer


class PreparedModel(nn.Module):
    """A callable model with the quantizer that prepared it."""

    def __init__(
        self, model: ToyModel, quantizer: PTQQuantizer | GPTQQuantizer
    ) -> None:
        super().__init__()
        self.model = model
        self.quantizer: PTQQuantizer | GPTQQuantizer | None = quantizer
        self.training = model.training

    def forward(
        self,
        x: Tensor,
        *,
        trace: BlockTrace | None = None,
    ) -> Tensor | None:
        if self.quantizer is None:
            return self.model(x, trace=trace)
        return self.quantizer.calibrate(self.model, x, trace)


def prepare(model: ToyModel, config: PTQConfig | GPTQConfig) -> PreparedModel:
    """Prepare a copy of the model for calibration."""
    quantizer: PTQQuantizer | GPTQQuantizer
    if isinstance(config, PTQConfig):
        quantizer = PTQQuantizer(config)
    elif isinstance(config, GPTQConfig):
        quantizer = GPTQQuantizer(config)
    else:
        raise TypeError(f"Unsupported quantization config: {type(config).__name__}")
    return PreparedModel(quantizer.prepare(model), quantizer)


def convert(prepared: PreparedModel) -> ToyModel:
    """Finalize the prepared model with its quantizer."""
    if prepared.quantizer is not None:
        prepared.model = prepared.quantizer.convert(prepared.model)
        prepared.quantizer = None
    return prepared.model
