"""A minimal example of TICO-style quantization."""

from .api import convert, prepare
from .ptq import PTQConfig

__all__ = ["PTQConfig", "convert", "prepare"]
