"""
Type definitions, enums, and dataclasses for the US Momentum Terminal.
Ensures strict type-safety across quant engines, loaders, backtesters, and UI layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MarketRegime(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class SignalAlert:
    """Automated market & momentum signal notification."""
    icon: str
    text: str
    color: str
    category: str = "general"


@dataclass(frozen=True)
class RegimeData:
    """The benchmark against its 200-day EMA (``dma_200``)."""
    status: MarketRegime
    current_price: float
    dma_200: float
    distance_pct: float


