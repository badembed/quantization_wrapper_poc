from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor


@dataclass(frozen=True)
class QParams:
    scale: float
    zero_point: int

    def __post_init__(self) -> None:
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be finite and positive")
        if not -128 <= self.zero_point <= 127:
            raise ValueError("zero_point must fit in INT8")

    def fake_quant(self, x: Tensor) -> Tensor:
        return torch.fake_quantize_per_tensor_affine(
            x, self.scale, self.zero_point, -128, 127
        )


class FixedScaleObserver:
    """Track the observed range and use a fixed INT8 grid for fake quantization."""

    def __init__(self, *, scale: float, zero_point: int) -> None:
        self._configured_params = QParams(scale, zero_point)
        self.qparams: QParams | None = None
        self.min_value = float("inf")
        self.max_value = float("-inf")
        self.batches_seen = 0

    def collect(self, x: Tensor) -> None:
        if self.qparams is not None:
            raise RuntimeError("Cannot collect after freezing the observer")
        minimum, maximum = torch.aminmax(x.detach())
        self.min_value = min(self.min_value, minimum.item())
        self.max_value = max(self.max_value, maximum.item())
        self.batches_seen += 1

    def freeze(self) -> QParams:
        if self.batches_seen == 0:
            raise RuntimeError("Collect at least one batch before freezing the observer")
        self.qparams = self._configured_params
        return self.qparams

    def fake_quant(self, x: Tensor) -> Tensor:
        if self.qparams is None:
            raise RuntimeError("Freeze the observer before fake quantization")
        return self.qparams.fake_quant(x)


@dataclass(frozen=True)
class QuantSpec:
    observer: type[FixedScaleObserver]
    scale: float
    zero_point: int = 0

    def make_observer(self) -> FixedScaleObserver:
        return self.observer(scale=self.scale, zero_point=self.zero_point)
