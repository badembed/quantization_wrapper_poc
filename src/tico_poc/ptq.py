from copy import deepcopy
from dataclasses import dataclass

from torch import Tensor, nn

from .model import BlockTrace, ToyModel
from .observer import QuantSpec
from .wrapper import QuantLinear


@dataclass(frozen=True)
class PTQConfig:
    activation: QuantSpec


class PTQQuantizer:
    """Wrap the linear blocks and manage their activation observers."""

    def __init__(self, config: PTQConfig) -> None:
        self.config = config

    def prepare(self, model: ToyModel) -> ToyModel:
        if not all(isinstance(block, nn.Linear) for block in model.blocks):
            raise TypeError("PTQ preparation expects plain nn.Linear blocks")
        model = deepcopy(model)
        model.blocks = nn.ModuleList(
            QuantLinear(
                block,
                self.config.activation,
                weight_qparams=model.weight_qparams.get(index),
            ).train(block.training)
            for index, block in enumerate(model.blocks)
        )
        return model

    def calibrate(
        self, model: ToyModel, x: Tensor, trace: BlockTrace | None
    ) -> Tensor:
        return model(x, trace=trace)

    def convert(self, model: ToyModel) -> ToyModel:
        for index, block in enumerate(model.blocks):
            if block.obs_act_out.batches_seen == 0:
                raise RuntimeError(f"Calibrate L{index} before converting the model")
        for block in model.blocks:
            block.freeze_qparams()
        return model
