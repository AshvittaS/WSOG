"""OT-WG: Orbit-Tube mixture with a shared Writer Gauge."""
from .model import OTWG
from .represent import VarifoldFeatures, glyph_to_varifold, pack
from .metrics import evaluate

__all__ = ["OTWG", "VarifoldFeatures", "glyph_to_varifold", "pack", "evaluate"]
