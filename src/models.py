"""Immutable domain models and strict financial invariants for the LOB and agents."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Optional

DEFAULT_TICK_SIZE: float = 0.01


def price_to_ticks(price: float, tick_size: float = DEFAULT_TICK_SIZE) -> int:
    """Convert a floating-point price into an exact integer tick index."""
    if not math.isfinite(price) or not math.isfinite(tick_size) or tick_size <= 0.0:
        raise ValueError(f"Invalid price={price} or tick_size={tick_size}")
    return int(round(price / tick_size))


def ticks_to_price(ticks: int, tick_size: float = DEFAULT_TICK_SIZE) -> float:
    """Convert an integer tick index back to a clean rounded float price."""
    if not math.isfinite(tick_size) or tick_size <= 0.0:
        raise ValueError(f"Invalid tick_size={tick_size}")
    return round(ticks * tick_size, 8)


def round_to_tick(price: float, tick_size: float = DEFAULT_TICK_SIZE) -> float:
    """Round a finite price to the nearest valid tick increment."""
    return ticks_to_price(price_to_ticks(price, tick_size), tick_size)


class Side(IntEnum):
    """Order or trade aggressor side."""

    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> Side:
        """Return the opposite market side."""
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(IntEnum):
    """Supported execution order types."""

    LIMIT = 0
    MARKET = 1
    IOC = 2


class Regime(str, Enum):
    """Simulated market microstructure regimes."""

    NORMAL = "NORMAL"
    FLASH_CRASH = "FLASH_CRASH"
    HIGH_TOXICITY = "HIGH_TOXICITY"


@dataclass(frozen=True, slots=True)
class Order:
    """Immutable order submitted to the Limit Order Book."""

    order_id: int
    agent_id: str
    side: Side
    order_type: OrderType
    price: float
    qty: int
    timestamp_us: int
    post_only: bool = False

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("agent_id must be non-empty")
        if self.qty <= 0:
            raise ValueError(f"Order qty must be positive, got {self.qty}")
        if self.timestamp_us < 0:
            raise ValueError(f"timestamp_us must be non-negative, got {self.timestamp_us}")
        if not math.isfinite(self.price):
            raise ValueError(f"Order price must be finite, got {self.price}")
        if self.order_type is OrderType.MARKET:
            if self.price < 0.0:
                raise ValueError(f"Market order protective price must be >= 0, got {self.price}")
            if self.post_only:
                raise ValueError("post_only is only valid for LIMIT orders")
        else:
            if self.price <= 0.0:
                raise ValueError(f"Limit/IOC order price must be > 0, got {self.price}")
            if self.order_type is OrderType.IOC and self.post_only:
                raise ValueError("post_only is only valid for LIMIT orders")


@dataclass(frozen=True, slots=True)
class Trade:
    """Immutable execution record produced by the Limit Order Book."""

    trade_id: int
    price: float
    qty: int
    aggressor_side: Side
    maker_order_id: int
    taker_order_id: int
    maker_agent_id: str
    taker_agent_id: str
    timestamp_us: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.price) or self.price <= 0.0:
            raise ValueError(f"Trade price must be finite and > 0, got {self.price}")
        if self.qty <= 0:
            raise ValueError(f"Trade qty must be > 0, got {self.qty}")
        if self.timestamp_us < 0:
            raise ValueError(f"timestamp_us must be >= 0, got {self.timestamp_us}")


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Immutable L1/L2 snapshot of the Limit Order Book at a given microsecond."""

    timestamp_us: int
    best_bid: float
    best_ask: float
    bid_size: int
    ask_size: int
    mid_price: float
    microprice: float
    spread: float
    bid_depth_5: int
    ask_depth_5: int
    last_trade_price: float
    last_trade_qty: int
    last_trade_side: Optional[Side]
    top_bids: tuple[tuple[float, int], ...] = ()
    top_asks: tuple[tuple[float, int], ...] = ()

    def __post_init__(self) -> None:
        if self.timestamp_us < 0:
            raise ValueError(f"timestamp_us must be >= 0, got {self.timestamp_us}")
        for name, val in (
            ("best_bid", self.best_bid),
            ("best_ask", self.best_ask),
            ("mid_price", self.mid_price),
            ("microprice", self.microprice),
            ("spread", self.spread),
            ("last_trade_price", self.last_trade_price),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if self.bid_size < 0 or self.ask_size < 0:
            raise ValueError("Sizes must be non-negative")
        if self.bid_size > 0 and self.ask_size > 0:
            if self.best_bid >= self.best_ask:
                raise ValueError(
                    f"Crossed/locked snapshot invariant violated: "
                    f"best_bid={self.best_bid} >= best_ask={self.best_ask}"
                )
            if self.spread <= 0.0:
                raise ValueError(f"Spread must be > 0, got {self.spread}")


@dataclass(frozen=True, slots=True)
class Quote:
    """Immutable two-sided quote emitted by a market-making agent.

    Hard invariants:
    - All numeric values are finite (no NaN/Inf).
    - ``0 < bid_price < ask_price`` always holds (never crossed or locked).
    - Pulling one side or triggering the kill-switch sets ``bid_qty == 0`` and/or
      ``ask_qty == 0`` while preserving ``bid_price < ask_price``.
    """

    timestamp_us: int
    bid_price: float
    ask_price: float
    bid_qty: int
    ask_qty: int
    reservation_price: float
    half_spread: float
    skew: float
    toxicity_score: float
    regime_halted: bool = False
    pull_reason: str = ""

    def __post_init__(self) -> None:
        if self.timestamp_us < 0:
            raise ValueError(f"timestamp_us must be >= 0, got {self.timestamp_us}")
        for name, val in (
            ("bid_price", self.bid_price),
            ("ask_price", self.ask_price),
            ("reservation_price", self.reservation_price),
            ("half_spread", self.half_spread),
            ("skew", self.skew),
            ("toxicity_score", self.toxicity_score),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if self.bid_price <= 0.0 or self.ask_price <= 0.0:
            raise ValueError(
                f"Quote prices must be > 0, got bid={self.bid_price}, ask={self.ask_price}"
            )
        if self.bid_price >= self.ask_price:
            raise ValueError(
                f"Quote crossed/locked invariant violated: "
                f"bid_price={self.bid_price} >= ask_price={self.ask_price}"
            )
        if self.bid_qty < 0 or self.ask_qty < 0:
            raise ValueError(
                f"Quote quantities must be >= 0, got bid_qty={self.bid_qty}, ask_qty={self.ask_qty}"
            )
        if self.half_spread <= 0.0:
            raise ValueError(f"half_spread must be > 0, got {self.half_spread}")
        if not (0.0 <= self.toxicity_score <= 1.0):
            raise ValueError(
                f"toxicity_score must be in [0, 1], got {self.toxicity_score}"
            )

    @property
    def spread(self) -> float:
        """Quoted spread in price units."""
        return round(self.ask_price - self.bid_price, 8)

    @property
    def bid_active(self) -> bool:
        """Whether the bid side has positive resting size."""
        return self.bid_qty > 0

    @property
    def ask_active(self) -> bool:
        """Whether the ask side has positive resting size."""
        return self.ask_qty > 0


@dataclass(frozen=True, slots=True)
class AgentState:
    """Immutable mark-to-market accounting and risk state for a market participant."""

    agent_id: str
    cash: float
    inventory: int
    initial_capital: float
    peak_equity: float
    equity: float
    drawdown: float
    realized_pnl: float
    unrealized_pnl: float
    avg_entry_price: float
    total_volume: int
    fill_count: int
    quote_count: int
    quoted_qty: int
    kill_switch_triggered: bool = False

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("agent_id must be non-empty")
        for name, val in (
            ("cash", self.cash),
            ("initial_capital", self.initial_capital),
            ("peak_equity", self.peak_equity),
            ("equity", self.equity),
            ("drawdown", self.drawdown),
            ("realized_pnl", self.realized_pnl),
            ("unrealized_pnl", self.unrealized_pnl),
            ("avg_entry_price", self.avg_entry_price),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if self.initial_capital <= 0.0:
            raise ValueError(f"initial_capital must be > 0, got {self.initial_capital}")
        if self.drawdown < 0.0:
            raise ValueError(f"drawdown must be >= 0, got {self.drawdown}")
        if (
            self.total_volume < 0
            or self.fill_count < 0
            or self.quote_count < 0
            or self.quoted_qty < 0
        ):
            raise ValueError("Count and volume fields must be non-negative")

    @property
    def total_pnl(self) -> float:
        """Total mark-to-market PnL (realized + unrealized)."""
        return self.realized_pnl + self.unrealized_pnl

    @property
    def drawdown_pct(self) -> float:
        """Drawdown expressed as a fraction of initial capital."""
        return self.drawdown / self.initial_capital
