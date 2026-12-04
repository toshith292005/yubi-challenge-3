"""Adaptive Avellaneda-Stoikov market-making agent with toxicity defense and hard guardrails."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.lob import LimitOrderBook
from src.models import (
    DEFAULT_TICK_SIZE,
    AgentState,
    BookSnapshot,
    Order,
    OrderType,
    Quote,
    Side,
    price_to_ticks,
    ticks_to_price,
)
from src.toxicity import ToxicityMetrics


class AgentLedger:
    """Shared deterministic average-cost accounting and drawdown tracker."""

    def __init__(self, agent_id: str, initial_capital: float = 10_000.0) -> None:
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        if initial_capital <= 0.0 or not math.isfinite(initial_capital):
            raise ValueError(f"initial_capital must be finite and > 0, got {initial_capital}")
        self.agent_id: str = agent_id
        self.initial_capital: float = initial_capital
        self.cash: float = 0.0
        self.inventory: int = 0
        self.realized_pnl: float = 0.0
        self.avg_entry_price: float = 0.0
        self.peak_equity: float = initial_capital
        self.total_volume: int = 0
        self.fill_count: int = 0
        self.quote_count: int = 0
        self.quoted_qty: int = 0
        self.kill_switch_triggered: bool = False
        self._last_mark_price: float = 100.0

    def reset(self, mark_price: float = 100.0) -> None:
        """Reset all accounting state to initial capital."""
        self.cash = 0.0
        self.inventory = 0
        self.realized_pnl = 0.0
        self.avg_entry_price = 0.0
        self.peak_equity = self.initial_capital
        self.total_volume = 0
        self.fill_count = 0
        self.quote_count = 0
        self.quoted_qty = 0
        self.kill_switch_triggered = False
        self._last_mark_price = mark_price

    def apply_fill(self, side: Side, price: float, qty: int) -> None:
        """Update cash, inventory, average cost, and realized PnL from an execution."""
        if qty <= 0:
            raise ValueError(f"Fill qty must be > 0, got {qty}")
        if price <= 0.0 or not math.isfinite(price):
            raise ValueError(f"Fill price must be finite and > 0, got {price}")

        signed_qty = int(side) * qty
        self.cash -= signed_qty * price
        self.total_volume += qty
        self.fill_count += 1

        old_inv = self.inventory
        new_inv = old_inv + signed_qty

        if old_inv == 0 or (old_inv > 0 and signed_qty > 0) or (old_inv < 0 and signed_qty < 0):
            total_abs = abs(old_inv) + qty
            self.avg_entry_price = (
                abs(old_inv) * self.avg_entry_price + qty * price
            ) / total_abs
        else:
            closed_qty = min(abs(old_inv), qty)
            if old_inv > 0:
                self.realized_pnl += closed_qty * (price - self.avg_entry_price)
            else:
                self.realized_pnl += closed_qty * (self.avg_entry_price - price)

            if new_inv == 0:
                self.avg_entry_price = 0.0
            elif (old_inv > 0 and new_inv < 0) or (old_inv < 0 and new_inv > 0):
                self.avg_entry_price = price

        self.inventory = new_inv
        self._last_mark_price = price

    def mark_to_market(self, mark_price: float) -> AgentState:
        """Compute immutable mark-to-market state and update peak equity/drawdown."""
        safe_mark = (
            mark_price
            if math.isfinite(mark_price) and mark_price > 0.0
            else self._last_mark_price
        )
        self._last_mark_price = safe_mark

        unrealized = (
            self.inventory * (safe_mark - self.avg_entry_price)
            if self.inventory != 0
            else 0.0
        )
        equity = self.initial_capital + self.realized_pnl + unrealized
        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = max(0.0, self.peak_equity - equity)

        return AgentState(
            agent_id=self.agent_id,
            cash=self.cash,
            inventory=self.inventory,
            initial_capital=self.initial_capital,
            peak_equity=self.peak_equity,
            equity=equity,
            drawdown=drawdown,
            realized_pnl=self.realized_pnl,
            unrealized_pnl=unrealized,
            avg_entry_price=self.avg_entry_price,
            total_volume=self.total_volume,
            fill_count=self.fill_count,
            quote_count=self.quote_count,
            quoted_qty=self.quoted_qty,
            kill_switch_triggered=self.kill_switch_triggered,
        )


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Hyperparameters and hard risk limits for the Adaptive Market Maker."""

    agent_id: str = "adaptive_mm"
    initial_capital: float = 10_000.0
    max_inventory: int = 40
    max_drawdown: float = 300.0
    gamma: float = 0.22
    kappa: float = 75.0
    horizon_ticks: float = 60.0
    total_session_ticks: int = 3_000
    tick_size: float = DEFAULT_TICK_SIZE
    min_spread_ticks: int = 2
    max_spread_ticks: int = 80
    base_quote_qty: int = 5
    nonlinear_skew_alpha: float = 3.0
    nonlinear_skew_beta: float = 1.5
    microprice_alpha: float = 0.55
    toxicity_spread_mult: float = 8.0
    toxicity_widen_threshold: float = 0.22
    toxicity_pull_threshold: float = 0.42
    toxic_dir_threshold: float = 0.16
    post_only: bool = True


class AdaptiveMarketMaker:
    """Avellaneda-Stoikov market maker with non-linear skew, toxicity defense, and risk invariants."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        if self.config.max_inventory <= 0:
            raise ValueError("max_inventory must be > 0")
        if self.config.max_drawdown <= 0.0:
            raise ValueError("max_drawdown must be > 0")
        if self.config.min_spread_ticks < 1:
            raise ValueError("min_spread_ticks must be >= 1")
        if self.config.gamma <= 0.0 or self.config.kappa <= 0.0:
            raise ValueError("gamma and kappa must be > 0")

        self.ledger = AgentLedger(
            agent_id=self.config.agent_id,
            initial_capital=self.config.initial_capital,
        )
        self._last_valid_mid: float = 100.0

    @property
    def agent_id(self) -> str:
        """Unique identifier for this agent in the LOB."""
        return self.config.agent_id

    def reset(self, initial_mid: float = 100.0) -> None:
        """Reset ledger and reference price for a new episode."""
        self._last_valid_mid = initial_mid
        self.ledger.reset(mark_price=initial_mid)

    def _safe_halted_quote(
        self,
        timestamp_us: int,
        mid: float,
        toxicity_score: float,
        reason: str,
    ) -> Quote:
        tick = self.config.tick_size
        min_sp = self.config.min_spread_ticks
        safe_mid = mid if math.isfinite(mid) and mid > 2.0 * tick else self._last_valid_mid
        bid_t = max(1, price_to_ticks(safe_mid, tick) - max(1, min_sp // 2))
        ask_t = max(bid_t + min_sp, bid_t + 1)
        bid_p = ticks_to_price(bid_t, tick)
        ask_p = ticks_to_price(ask_t, tick)
        half_sp = max(0.5 * tick, 0.5 * (ask_p - bid_p))
        return Quote(
            timestamp_us=max(0, timestamp_us),
            bid_price=bid_p,
            ask_price=ask_p,
            bid_qty=0,
            ask_qty=0,
            reservation_price=safe_mid,
            half_spread=half_sp,
            skew=0.0,
            toxicity_score=min(1.0, max(0.0, toxicity_score if math.isfinite(toxicity_score) else 0.0)),
            regime_halted=True,
            pull_reason=reason,
        )

    def compute_quote(
        self,
        snapshot: BookSnapshot,
        metrics: ToxicityMetrics,
        step_idx: int,
    ) -> Quote:
        """Compute optimal Avellaneda-Stoikov quotes adjusted for non-linear inventory and toxicity."""
        tick = self.config.tick_size
        q_max = self.config.max_inventory
        min_sp_t = self.config.min_spread_ticks

        snapshot_valid = (
            math.isfinite(snapshot.mid_price)
            and snapshot.mid_price > 0.0
            and math.isfinite(snapshot.best_bid)
            and math.isfinite(snapshot.best_ask)
            and snapshot.best_bid > 0.0
            and snapshot.best_ask > snapshot.best_bid
        )
        mid = snapshot.mid_price if snapshot_valid else self._last_valid_mid
        self._last_valid_mid = mid

        state = self.ledger.mark_to_market(mid)
        tox_score = (
            min(1.0, max(0.0, metrics.toxicity_score))
            if math.isfinite(metrics.toxicity_score)
            else 1.0
        )

        # Hard Invariant 1: Max Drawdown Kill-Switch (latching).
        if self.ledger.kill_switch_triggered or state.drawdown >= self.config.max_drawdown:
            self.ledger.kill_switch_triggered = True
            return self._safe_halted_quote(snapshot.timestamp_us, mid, tox_score, "KILL_SWITCH")

        if not snapshot_valid:
            return self._safe_halted_quote(snapshot.timestamp_us, mid, tox_score, "INVALID_BOOK")

        sigma_tick = (
            metrics.sigma_tick
            if math.isfinite(metrics.sigma_tick) and metrics.sigma_tick > 0.0
            else tick * 1.5
        )
        vpin = metrics.vpin if math.isfinite(metrics.vpin) else 0.0
        micro_diff = metrics.microprice_diff if math.isfinite(metrics.microprice_diff) else 0.0
        toxic_dir = metrics.toxic_direction if math.isfinite(metrics.toxic_direction) else 0.0

        # 1. Horizon volatility & remaining time (T - t) in normalized session coordinates.
        sigma_h = sigma_tick * math.sqrt(self.config.horizon_ticks)
        sigma2 = sigma_h * sigma_h
        tau = max(
            0.25,
            1.0 - 0.75 * min(1.0, max(0, step_idx) / max(1, self.config.total_session_ticks)),
        )

        # 2. Fair-value anchor with VPIN-confirmed microprice adjustment (spoof-resistant).
        vpin_conf = 0.40 + 0.60 * min(1.0, max(0.0, vpin) / 0.35)
        s_adj = mid + self.config.microprice_alpha * micro_diff * vpin_conf

        # 3. Non-linear inventory skewing as |q| -> Q_max.
        q = self.ledger.inventory
        u = max(-1.0, min(1.0, q / q_max))
        u2 = u * u
        u_cap = min(abs(u), 0.96)
        nl_mult = (
            1.0
            + self.config.nonlinear_skew_alpha * u2
            + self.config.nonlinear_skew_beta * (u2 * u2) / (1.0 - u_cap * u_cap)
        )
        q_eff = q * nl_mult

        # Reservation price r(s, q, t) = s - q_eff * gamma * sigma^2 * (T - t)
        inv_skew = -q_eff * self.config.gamma * sigma2 * tau
        # Shift fair value cautiously with confirmed directional flow, bounded against over-chasing.
        flow_skew = toxic_dir * tox_score * (1.2 * sigma_tick)
        reservation = s_adj + inv_skew + flow_skew
        total_skew = reservation - mid

        # 4. Optimal Avellaneda-Stoikov spread + toxic-flow expansion.
        as_spread = self.config.gamma * sigma2 * tau + (
            2.0 / self.config.gamma
        ) * math.log(1.0 + self.config.gamma / self.config.kappa)
        tox_excess = max(0.0, tox_score - 0.16)
        vol_ratio_excess = max(0.0, metrics.vol_ratio - 1.25)
        tox_mult = (
            1.0
            + 2.2 * tox_excess
            + self.config.toxicity_spread_mult * (tox_excess * tox_excess)
            + 2.2 * max(0.0, vpin - 0.38)
            + 0.75 * vol_ratio_excess
        )
        total_spread = max(min_sp_t * tick, as_spread * tox_mult)
        total_spread = min(total_spread, self.config.max_spread_ticks * tick)
        base_half = 0.5 * total_spread

        bid_half = base_half
        ask_half = base_half

        # Asymmetric widening away from informed order flow (protect the toxic side).
        if tox_score >= self.config.toxicity_widen_threshold:
            if toxic_dir > self.config.toxic_dir_threshold:
                ask_half *= 1.0 + 2.8 * tox_score
                if q <= 0:
                    bid_half *= 1.0 + 0.5 * tox_score
            elif toxic_dir < -self.config.toxic_dir_threshold:
                bid_half *= 1.0 + 2.8 * tox_score
                if q >= 0:
                    ask_half *= 1.0 + 0.5 * tox_score

        # Inventory-urgency tightening on the unwinding side (mean-reversion pressure).
        if abs(u) > 0.50:
            if q > 0:
                ask_half *= max(0.55, 1.0 - 0.45 * u2)
                bid_half *= 1.0 + 0.85 * u2
            elif q < 0:
                bid_half *= max(0.55, 1.0 - 0.45 * u2)
                ask_half *= 1.0 + 0.85 * u2

        # 5. Tick discretization, passive non-crossing clamp, and hard spread floor.
        raw_bid = reservation - bid_half
        raw_ask = reservation + ask_half
        bid_t = max(1, int(math.floor(raw_bid / tick)))
        ask_t = max(bid_t + min_sp_t, int(math.ceil(raw_ask / tick)))

        if self.config.post_only:
            if snapshot.ask_size > 0:
                bbo_ask_t = price_to_ticks(snapshot.best_ask, tick)
                if bid_t >= bbo_ask_t:
                    bid_t = max(1, bbo_ask_t - 1)
            if snapshot.bid_size > 0:
                bbo_bid_t = price_to_ticks(snapshot.best_bid, tick)
                if ask_t <= bbo_bid_t:
                    ask_t = bbo_bid_t + 1

        # Guarantee bid < ask and (ask - bid) >= min_spread_ticks unconditionally.
        if ask_t - bid_t < min_sp_t:
            if q >= 0:
                bid_t = max(1, ask_t - min_sp_t)
                ask_t = max(ask_t, bid_t + min_sp_t)
            else:
                ask_t = bid_t + min_sp_t

        bid_p = ticks_to_price(bid_t, tick)
        ask_p = ticks_to_price(ask_t, tick)

        # 6. Dynamic sizing, hard position cap |q| <= Q_max, and one-sided pulling.
        tox_size_scale = max(0.20, 1.0 - 0.75 * tox_score)
        long_room = max(0, q_max - q)
        short_room = max(0, q_max + q)

        bid_qty = (
            min(
                long_room,
                max(
                    1,
                    int(
                        round(
                            self.config.base_quote_qty
                            * tox_size_scale
                            * (long_room / q_max)
                        )
                    ),
                ),
            )
            if long_room > 0
            else 0
        )
        ask_qty = (
            min(
                short_room,
                max(
                    1,
                    int(
                        round(
                            self.config.base_quote_qty
                            * tox_size_scale
                            * (short_room / q_max)
                        )
                    ),
                ),
            )
            if short_room > 0
            else 0
        )

        pull_reason = ""
        if tox_score >= self.config.toxicity_pull_threshold:
            if toxic_dir >= self.config.toxic_dir_threshold and q <= int(0.5 * q_max):
                ask_qty = 0
                pull_reason = "PULL_ASK_TOXIC_BUY"
            elif toxic_dir <= -self.config.toxic_dir_threshold and q >= -int(0.5 * q_max):
                bid_qty = 0
                pull_reason = "PULL_BID_TOXIC_SELL"

        return Quote(
            timestamp_us=max(0, snapshot.timestamp_us),
            bid_price=bid_p,
            ask_price=ask_p,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            reservation_price=reservation,
            half_spread=max(0.5 * tick, 0.5 * (ask_p - bid_p)),
            skew=total_skew,
            toxicity_score=tox_score,
            regime_halted=False,
            pull_reason=pull_reason,
        )

    def submit_quote(self, lob: LimitOrderBook, quote: Quote) -> None:
        """Cancel stale agent orders and post validated active quote sides to the LOB."""
        lob.cancel_agent_orders(self.agent_id)
        if quote.regime_halted or self.ledger.kill_switch_triggered:
            return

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
                    post_only=self.config.post_only,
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
                    post_only=self.config.post_only,
                )
            )
            posted_qty += quote.ask_qty

        if posted_qty > 0:
            self.ledger.quote_count += 1
            self.ledger.quoted_qty += posted_qty
