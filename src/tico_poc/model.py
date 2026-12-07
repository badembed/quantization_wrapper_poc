from collections.abc import Callable

import torch
from torch import Tensor, nn

from .observer import QParams

type BlockTrace = Callable[[int, Tensor, Tensor], None]


class ToyModel(nn.Module):
    """Two linear blocks with fixed scalar weights."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(1, 1, bias=False) for _ in range(2))
        self.weight_qparams: dict[int, QParams] = {}
        with torch.no_grad():
            for block, weight in zip(self.blocks, (0.9, 1.1), strict=True):
                block.weight.fill_(weight)

    def forward(
        self,
        x: Tensor,
        *,
        trace: BlockTrace | None = None,
    ) -> Tensor:
        for index, block in enumerate(self.blocks):
            output = block(x)
            if trace is not None:
                trace(index, x, output)
            x = output
        return x
