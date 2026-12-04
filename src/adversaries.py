"""Adversarial counterparty agents and fixed-spread Naive Market Maker baseline."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.agent import AgentLedger
from src.lob import LimitOrderBook
from src.models import (
    DEFAULT_TICK_SIZE,
    BookSnapshot,
    Order,
    OrderType,
    Quote,
    Side,
    price_to_ticks,
    round_to_tick,
    ticks_to_price,
)


@dataclass(frozen=True, slots=True)
class NaiveMMConfig:
    """Configuration for the fixed-spread baseline market maker."""

    agent_id: str = "naive_mm"
    initial_capital: float = 10_000.0
    max_inventory: int = 40
    fixed_half_spread: float = 0.03
    base_quote_qty: int = 5
    linear_skew_per_lot: float = 0.001
    tick_size: float = DEFAULT_TICK_SIZE


class NaiveMarketMaker:
    """Fixed-spread baseline market maker without toxicity or volatility adaptation."""

    def __init__(self, config: NaiveMMConfig | None = None) -> None:
        self.config = config or NaiveMMConfig()
        self.ledger = AgentLedger(
            agent_id=self.config.agent_id,
            initial_capital=self.config.initial_capital,
        )

    @property
    def agent_id(self) -> str:
        """Unique identifier in the LOB."""
        return self.config.agent_id

    def reset(self, initial_mid: float = 100.0) -> None:
        """Reset ledger state."""
        self.ledger.reset(mark_price=initial_mid)

    def compute_quote(self, snapshot: BookSnapshot) -> Quote:
        """Compute static fixed-spread quotes around mid-price with basic inventory cap."""
        tick = self.config.tick_size
        q = self.ledger.inventory
        q_max = self.config.max_inventory
        skew = -q * self.config.linear_skew_per_lot
        r = snapshot.mid_price + skew

        bid_t = max(1, price_to_ticks(r - self.config.fixed_half_spread, tick))
        ask_t = max(bid_t + 2, price_to_ticks(r + self.config.fixed_half_spread, tick))

        if snapshot.ask_size > 0:
            bbo_ask_t = price_to_ticks(snapshot.best_ask, tick)
            if bid_t >= bbo_ask_t:
                bid_t = max(1, bbo_ask_t - 1)
        if snapshot.bid_size > 0:
            bbo_bid_t = price_to_ticks(snapshot.best_bid, tick)
            if ask_t <= bbo_bid_t:
                ask_t = bbo_bid_t + 1
        if ask_t <= bid_t:
            ask_t = bid_t + 2

        bid_p = ticks_to_price(bid_t, tick)
        ask_p = ticks_to_price(ask_t, tick)
        bid_qty = min(self.config.base_quote_qty, max(0, q_max - q))
        ask_qty = min(self.config.base_quote_qty, max(0, q_max + q))

        return Quote(
            timestamp_us=snapshot.timestamp_us,
            bid_price=bid_p,
            ask_price=ask_p,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            reservation_price=r,
            half_spread=0.5 * (ask_p - bid_p),
            skew=skew,
            toxicity_score=0.0,
            regime_halted=False,
        )

    def submit_quote(self, lob: LimitOrderBook, quote: Quote) -> None:
        """Replace resting quotes on the LOB."""
        lob.cancel_agent_orders(self.agent_id)
        posted_qty = 0
        if quote.bid_qty > 0:
            lob.submit_order(
                Order(
                    order_id=lob.next_order_id(),
                    agent_id=self.agent_id,
                    side=Side.BUY,
                    order_type=OrderType.LIMIT,
                    price=quote.bid_price,
                    qty=quote.bid_qty,
                    timestamp_us=quote.timestamp_us,
                    post_only=True,
                )
            )
            posted_qty += quote.bid_qty
        if quote.ask_qty > 0:
            lob.submit_order(
                Order(
                    order_id=lob.next_order_id(),
                    agent_id=self.agent_id,
                    side=Side.SELL,
                    order_type=OrderType.LIMIT,
                    price=quote.ask_price,
                    qty=quote.ask_qty,
                    timestamp_us=quote.timestamp_us,
                    post_only=True,
                )
            )
            posted_qty += quote.ask_qty
        if posted_qty > 0:
            self.ledger.quote_count += 1
            self.ledger.quoted_qty += posted_qty


class NoiseTraderAgent:
    """Uninformed Poisson trader generating balanced market and passive limit flow."""

    def __init__(
        self,
        agent_id: str = "noise_trader",
        arrival_rate: float = 2.4,
        aggressive_prob: float = 0.65,
        tick_size: float = DEFAULT_TICK_SIZE,
    ) -> None:
        self.agent_id = agent_id
        self.arrival_rate = arrival_rate
        self.aggressive_prob = aggressive_prob
        self.tick_size = tick_size
        self.ledger = AgentLedger(agent_id=agent_id, initial_capital=100_000.0)

    def reset(self, initial_mid: float = 100.0) -> None:
        """Reset ledger."""
        self.ledger.reset(mark_price=initial_mid)

    def act(
        self,
        lob: LimitOrderBook,
        snapshot: BookSnapshot,
        rng: np.random.Generator,
        timestamp_us: int,
    ) -> list:
        """Emit Poisson-distributed uninformed orders."""
        n_orders = int(rng.poisson(self.arrival_rate))
        trades = []
        for _ in range(n_orders):
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            qty = int(rng.integers(1, 5))
            if rng.random() < self.aggressive_prob:
                collar = (
                    round_to_tick(snapshot.mid_price + 1.0, self.tick_size)
                    if side is Side.BUY
                    else max(self.tick_size, round_to_tick(snapshot.mid_price - 1.0, self.tick_size))
                )
                order = Order(
                    order_id=lob.next_order_id(),
                    agent_id=self.agent_id,
                    side=side,
                    order_type=OrderType.IOC,
                    price=collar,
                    qty=qty,
                    timestamp_us=timestamp_us,
                )
            else:
                offset_ticks = int(rng.integers(1, 5))
                if side is Side.BUY:
                    px = max(
                        self.tick_size,
                        round_to_tick(snapshot.mid_price - offset_ticks * self.tick_size, self.tick_size),
                    )
                else:
                    px = round_to_tick(snapshot.mid_price + offset_ticks * self.tick_size, self.tick_size)
                order = Order(
                    order_id=lob.next_order_id(),
                    agent_id=self.agent_id,
                    side=side,
                    order_type=OrderType.LIMIT,
                    price=px,
                    qty=qty,
                    timestamp_us=timestamp_us,
                )
            trades.extend(lob.submit_order(order))
        return trades


class InformedTraderAgent:
    """Toxic flow trader observing noisy short-horizon fundamental jumps."""

    def __init__(
        self,
        agent_id: str = "informed_trader",
        edge_threshold: float = 0.035,
        participation_prob: float = 0.85,
        min_qty: int = 4,
        max_qty: int = 12,
        tick_size: float = DEFAULT_TICK_SIZE,
    ) -> None:
        self.agent_id = agent_id
        self.edge_threshold = edge_threshold
        self.participation_prob = participation_prob
        self.min_qty = min_qty
        self.max_qty = max_qty
        self.tick_size = tick_size
        self.ledger = AgentLedger(agent_id=agent_id, initial_capital=100_000.0)

    def reset(self, initial_mid: float = 100.0) -> None:
        """Reset ledger."""
        self.ledger.reset(mark_price=initial_mid)

    def act(
        self,
        lob: LimitOrderBook,
        snapshot: BookSnapshot,
        future_fundamental: float,
        rng: np.random.Generator,
        timestamp_us: int,
    ) -> list:
        """Trade aggressively against stale quotes when private edge exceeds threshold."""
        if rng.random() > self.participation_prob:
            return []

        noisy_signal = (future_fundamental - snapshot.mid_price) + float(rng.normal(0.0, 0.008))
        if abs(noisy_signal) <= self.edge_threshold:
            return []

        side = Side.BUY if noisy_signal > 0.0 else Side.SELL
        urgency = min(3.0, abs(noisy_signal) / max(self.edge_threshold, 1e-6))
        qty = int(min(self.max_qty, max(self.min_qty, round(self.min_qty * urgency))))

        # Limit IOC to fair fundamental + tiny slippage so informed trader captures edge.
        if side is Side.BUY:
            limit_px = max(
                self.tick_size,
                round_to_tick(future_fundamental - 0.005, self.tick_size),
            )
            if snapshot.ask_size > 0 and limit_px < snapshot.best_ask:
                return []
        else:
            limit_px = max(
                self.tick_size,
                round_to_tick(future_fundamental + 0.005, self.tick_size),
            )
            if snapshot.bid_size > 0 and limit_px > snapshot.best_bid:
                return []

        order = Order(
            order_id=lob.next_order_id(),
            agent_id=self.agent_id,
            side=side,
            order_type=OrderType.IOC,
            price=limit_px,
            qty=qty,
            timestamp_us=timestamp_us,
        )
        return lob.submit_order(order)


class PredatorySpooferAgent:
    """Adversarial agent combining deceptive spoof layering with aggressive quote sniping."""

    def __init__(
        self,
        agent_id: str = "predatory_spoofer",
        spoof_prob: float = 0.25,
        spoof_qty: int = 30,
        spoof_ttl_ticks: int = 2,
        snipe_threshold: float = 0.06,
        tick_size: float = DEFAULT_TICK_SIZE,
    ) -> None:
        self.agent_id = agent_id
        self.spoof_prob = spoof_prob
        self.spoof_qty = spoof_qty
        self.spoof_ttl_ticks = spoof_ttl_ticks
        self.snipe_threshold = snipe_threshold
        self.tick_size = tick_size
        self.ledger = AgentLedger(agent_id=agent_id, initial_capital=100_000.0)
        self._active_spoofs: list[tuple[int, Side, int]] = []

    def reset(self, initial_mid: float = 100.0) -> None:
        """Reset ledger and active spoof tracking."""
        self._active_spoofs.clear()
        self.ledger.reset(mark_price=initial_mid)

    def act(
        self,
        lob: LimitOrderBook,
        snapshot: BookSnapshot,
        fundamental: float,
        step_idx: int,
        rng: np.random.Generator,
        timestamp_us: int,
    ) -> list:
        """Layer deceptive spoof quotes, cancel before fill, and snipe stale quotes."""
        trades = []

        # 1. Cancel expired spoof orders and optionally fire an opposite-side sniper sweep.
        remaining_spoofs: list[tuple[int, Side, int]] = []
        for oid, spoof_side, expiry_step in self._active_spoofs:
            if step_idx >= expiry_step:
                cancelled = lob.cancel_order(oid)
                if cancelled > 0 and rng.random() < 0.70:
                    snipe_side = spoof_side.opposite
                    snipe_px = (
                        round_to_tick(snapshot.mid_price + 0.50, self.tick_size)
                        if snipe_side is Side.BUY
                        else max(self.tick_size, round_to_tick(snapshot.mid_price - 0.50, self.tick_size))
                    )
                    trades.extend(
                        lob.submit_order(
                            Order(
                                order_id=lob.next_order_id(),
                                agent_id=self.agent_id,
                                side=snipe_side,
                                order_type=OrderType.IOC,
                                price=snipe_px,
                                qty=int(rng.integers(4, 10)),
                                timestamp_us=timestamp_us,
                            )
                        )
                    )
            else:
                remaining_spoofs.append((oid, spoof_side, expiry_step))
        self._active_spoofs = remaining_spoofs

        # 2. Opportunistic latency snipe when mid lags fundamental sharply.
        mispricing = fundamental - snapshot.mid_price
        if math.isfinite(mispricing) and abs(mispricing) >= self.snipe_threshold:
            snipe_side = Side.BUY if mispricing > 0.0 else Side.SELL
            px = (
                round_to_tick(fundamental, self.tick_size)
                if snipe_side is Side.BUY
                else max(self.tick_size, round_to_tick(fundamental, self.tick_size))
            )
            trades.extend(
                lob.submit_order(
                    Order(
                        order_id=lob.next_order_id(),
                        agent_id=self.agent_id,
                        side=snipe_side,
                        order_type=OrderType.IOC,
                        price=px,
                        qty=int(rng.integers(5, 11)),
                        timestamp_us=timestamp_us,
                    )
                )
            )

        # 3. Plant deceptive passive spoof layer 2-3 ticks off the BBO.
        if not self._active_spoofs and rng.random() < self.spoof_prob:
            spoof_side = Side.BUY if rng.random() < 0.5 else Side.SELL
            offset = int(rng.integers(2, 4)) * self.tick_size
            if spoof_side is Side.BUY:
                px = max(self.tick_size, round_to_tick(snapshot.best_bid - offset, self.tick_size))
                if snapshot.ask_size > 0 and px >= snapshot.best_ask:
                    px = max(self.tick_size, round_to_tick(snapshot.best_ask - self.tick_size, self.tick_size))
            else:
                px = round_to_tick(snapshot.best_ask + offset, self.tick_size)
                if snapshot.bid_size > 0 and px <= snapshot.best_bid:
                    px = round_to_tick(snapshot.best_bid + self.tick_size, self.tick_size)

            oid = lob.next_order_id()
            lob.submit_order(
                Order(
                    order_id=oid,
                    agent_id=self.agent_id,
                    side=spoof_side,
                    order_type=OrderType.LIMIT,
                    price=px,
                    qty=self.spoof_qty,
                    timestamp_us=timestamp_us,
                    post_only=True,
                )
            )
            self._active_spoofs.append((oid, spoof_side, step_idx + self.spoof_ttl_ticks))

        return trades
