"""Deterministic price-time priority Limit Order Book (LOB) matching engine."""

from __future__ import annotations

import bisect
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

from src.models import (
    DEFAULT_TICK_SIZE,
    BookSnapshot,
    Order,
    OrderType,
    Side,
    Trade,
    price_to_ticks,
    ticks_to_price,
)


@dataclass(slots=True)
class _BookEntry:
    """Mutable resting order entry inside a price level FIFO queue."""

    order: Order
    price_ticks: int
    remaining_qty: int
    sequence: int
    cancelled: bool = False


@dataclass(slots=True)
class _PriceLevel:
    """FIFO queue and O(1) aggregate quantity for a single price tick."""

    price_ticks: int
    orders: deque[_BookEntry] = field(default_factory=deque)
    total_qty: int = 0


class LimitOrderBook:
    """Deterministic single-instrument Limit Order Book with price-time priority.

    Design invariants maintained after every mutation:
    - Non-crossed book: if bids and asks both exist, ``best_bid_ticks < best_ask_ticks``.
    - Price-time priority: best price matches first; ties broken strictly by monotonic
      submission sequence.
    - Volume conservation: ``total_submitted_qty == 2 * total_matched_qty +
      total_cancelled_qty + total_rejected_qty + resting_qty``.
    - No empty price levels remain in active level indices.
    """

    def __init__(
        self,
        tick_size: float = DEFAULT_TICK_SIZE,
        prevent_self_trade: bool = True,
        initial_reference_price: float = 100.0,
    ) -> None:
        if tick_size <= 0.0:
            raise ValueError(f"tick_size must be > 0, got {tick_size}")
        if initial_reference_price <= 0.0:
            raise ValueError(
                f"initial_reference_price must be > 0, got {initial_reference_price}"
            )
        self.tick_size: float = tick_size
        self.prevent_self_trade: bool = prevent_self_trade
        self._reference_price: float = initial_reference_price

        # Sorted ascending: best bid is _bid_ticks[-1]
        self._bid_ticks: list[int] = []
        # Negated ticks sorted ascending: best ask is -_neg_ask_ticks[-1]
        self._neg_ask_ticks: list[int] = []

        self._bid_levels: dict[int, _PriceLevel] = {}
        self._ask_levels: dict[int, _PriceLevel] = {}
        self._orders: dict[int, _BookEntry] = {}
        self._agent_orders: dict[str, set[int]] = defaultdict(set)

        self._next_seq: int = 1
        self._next_trade_id: int = 1
        self._next_order_id: int = 1

        # Exact volume conservation counters
        self.total_submitted_qty: int = 0
        self.total_matched_qty: int = 0
        self.total_cancelled_qty: int = 0
        self.total_rejected_qty: int = 0
        self._resting_qty: int = 0

        # Tape state
        self.last_trade_price: float = initial_reference_price
        self.last_trade_qty: int = 0
        self.last_trade_side: Optional[Side] = None

    def next_order_id(self) -> int:
        """Allocate a strictly monotonic unique order ID."""
        oid = self._next_order_id
        self._next_order_id += 1
        return oid

    @property
    def resting_qty(self) -> int:
        """Total active resting quantity across both sides of the book."""
        return self._resting_qty

    @property
    def best_bid_ticks(self) -> Optional[int]:
        """Highest active bid price in ticks, or None if bid side is empty."""
        return self._bid_ticks[-1] if self._bid_ticks else None

    @property
    def best_ask_ticks(self) -> Optional[int]:
        """Lowest active ask price in ticks, or None if ask side is empty."""
        return -self._neg_ask_ticks[-1] if self._neg_ask_ticks else None

    @property
    def best_bid(self) -> Optional[float]:
        """Highest active bid price, or None if bid side is empty."""
        t = self.best_bid_ticks
        return ticks_to_price(t, self.tick_size) if t is not None else None

    @property
    def best_ask(self) -> Optional[float]:
        """Lowest active ask price, or None if ask side is empty."""
        t = self.best_ask_ticks
        return ticks_to_price(t, self.tick_size) if t is not None else None

    def active_order_count(self) -> int:
        """Number of currently resting orders in the book."""
        return len(self._orders)

    def agent_order_ids(self, agent_id: str) -> tuple[int, ...]:
        """Return currently resting order IDs for a given agent."""
        return tuple(self._agent_orders.get(agent_id, ()))

    def assert_invariants(self) -> None:
        """Verify structural, non-crossing, and volume-conservation invariants."""
        bid_t = self.best_bid_ticks
        ask_t = self.best_ask_ticks
        if bid_t is not None and ask_t is not None and bid_t >= ask_t:
            raise AssertionError(
                f"Crossed/locked book detected: best_bid_ticks={bid_t} >= best_ask_ticks={ask_t}"
            )
        recomputed_resting = 0
        for t, lvl in self._bid_levels.items():
            assert lvl.total_qty > 0, f"Empty bid level {t} left in index"
            recomputed_resting += lvl.total_qty
        for t, lvl in self._ask_levels.items():
            assert lvl.total_qty > 0, f"Empty ask level {t} left in index"
            recomputed_resting += lvl.total_qty
        assert recomputed_resting == self._resting_qty, (
            f"Resting qty mismatch: {recomputed_resting} != {self._resting_qty}"
        )
        lhs = self.total_submitted_qty
        rhs = (
            2 * self.total_matched_qty
            + self.total_cancelled_qty
            + self.total_rejected_qty
            + self._resting_qty
        )
        assert lhs == rhs, f"Volume conservation violated: {lhs} != {rhs}"

    def submit_order(self, order: Order) -> list[Trade]:
        """Submit an order to the book, executing deterministic price-time matching."""
        if order.order_id in self._orders:
            raise ValueError(f"Duplicate active order_id={order.order_id}")

        self.total_submitted_qty += order.qty
        if order.order_id >= self._next_order_id:
            self._next_order_id = order.order_id + 1

        if order.order_type is OrderType.MARKET:
            limit_ticks: Optional[int] = (
                price_to_ticks(order.price, self.tick_size) if order.price > 0.0 else None
            )
        else:
            limit_ticks = price_to_ticks(order.price, self.tick_size)
            if limit_ticks <= 0:
                self.total_rejected_qty += order.qty
                return []

        # Post-only protection: reject limit orders that would immediately cross the spread.
        if order.post_only:
            if order.side is Side.BUY:
                opp_best = self.best_ask_ticks
                if opp_best is not None and limit_ticks is not None and limit_ticks >= opp_best:
                    self.total_rejected_qty += order.qty
                    return []
            else:
                opp_best = self.best_bid_ticks
                if opp_best is not None and limit_ticks is not None and limit_ticks <= opp_best:
                    self.total_rejected_qty += order.qty
                    return []

        trades: list[Trade] = []
        remaining = order.qty

        if order.side is Side.BUY:
            remaining = self._match_buy(order, limit_ticks, remaining, trades)
        else:
            remaining = self._match_sell(order, limit_ticks, remaining, trades)

        if remaining > 0:
            if order.order_type is OrderType.LIMIT:
                assert limit_ticks is not None
                self._add_resting_order(order, limit_ticks, remaining)
            else:
                self.total_rejected_qty += remaining

        return trades

    def _match_buy(
        self,
        order: Order,
        limit_ticks: Optional[int],
        remaining: int,
        trades: list[Trade],
    ) -> int:
        """Match an incoming BUY order against resting asks."""
        while remaining > 0 and self._neg_ask_ticks:
            best_ask_t = -self._neg_ask_ticks[-1]
            if limit_ticks is not None and limit_ticks < best_ask_t:
                break

            level = self._ask_levels[best_ask_t]
            while remaining > 0 and level.orders:
                head = level.orders[0]
                if head.cancelled or head.remaining_qty <= 0:
                    level.orders.popleft()
                    continue

                if self.prevent_self_trade and head.order.agent_id == order.agent_id:
                    # Cancel resting self-order to prevent wash trades.
                    self._cancel_head_entry(level, head, Side.SELL)
                    continue

                fill_qty = min(remaining, head.remaining_qty)
                fill_price = ticks_to_price(best_ask_t, self.tick_size)
                trades.append(
                    self._record_trade(
                        fill_price=fill_price,
                        fill_qty=fill_qty,
                        aggressor_side=Side.BUY,
                        maker_entry=head,
                        taker_order=order,
                    )
                )
                remaining -= fill_qty
                head.remaining_qty -= fill_qty
                level.total_qty -= fill_qty
                self._resting_qty -= fill_qty
                self.total_matched_qty += fill_qty

                if head.remaining_qty == 0:
                    level.orders.popleft()
                    self._remove_order_index(head.order)

            self._cleanup_level_if_empty(Side.SELL, best_ask_t, level)

        return remaining

    def _match_sell(
        self,
        order: Order,
        limit_ticks: Optional[int],
        remaining: int,
        trades: list[Trade],
    ) -> int:
        """Match an incoming SELL order against resting bids."""
        while remaining > 0 and self._bid_ticks:
            best_bid_t = self._bid_ticks[-1]
            if limit_ticks is not None and limit_ticks > best_bid_t:
                break

            level = self._bid_levels[best_bid_t]
            while remaining > 0 and level.orders:
                head = level.orders[0]
                if head.cancelled or head.remaining_qty <= 0:
                    level.orders.popleft()
                    continue

                if self.prevent_self_trade and head.order.agent_id == order.agent_id:
                    self._cancel_head_entry(level, head, Side.BUY)
                    continue

                fill_qty = min(remaining, head.remaining_qty)
                fill_price = ticks_to_price(best_bid_t, self.tick_size)
                trades.append(
                    self._record_trade(
                        fill_price=fill_price,
                        fill_qty=fill_qty,
                        aggressor_side=Side.SELL,
                        maker_entry=head,
                        taker_order=order,
                    )
                )
                remaining -= fill_qty
                head.remaining_qty -= fill_qty
                level.total_qty -= fill_qty
                self._resting_qty -= fill_qty
                self.total_matched_qty += fill_qty

                if head.remaining_qty == 0:
                    level.orders.popleft()
                    self._remove_order_index(head.order)

            self._cleanup_level_if_empty(Side.BUY, best_bid_t, level)

        return remaining

    def _record_trade(
        self,
        fill_price: float,
        fill_qty: int,
        aggressor_side: Side,
        maker_entry: _BookEntry,
        taker_order: Order,
    ) -> Trade:
        trade_id = self._next_trade_id
        self._next_trade_id += 1
        self.last_trade_price = fill_price
        self.last_trade_qty = fill_qty
        self.last_trade_side = aggressor_side
        self._reference_price = fill_price
        return Trade(
            trade_id=trade_id,
            price=fill_price,
            qty=fill_qty,
            aggressor_side=aggressor_side,
            maker_order_id=maker_entry.order.order_id,
            taker_order_id=taker_order.order_id,
            maker_agent_id=maker_entry.order.agent_id,
            taker_agent_id=taker_order.agent_id,
            timestamp_us=taker_order.timestamp_us,
        )

    def _add_resting_order(self, order: Order, price_ticks: int, remaining_qty: int) -> None:
        seq = self._next_seq
        self._next_seq += 1
        entry = _BookEntry(
            order=order,
            price_ticks=price_ticks,
            remaining_qty=remaining_qty,
            sequence=seq,
        )
        if order.side is Side.BUY:
            level = self._bid_levels.get(price_ticks)
            if level is None:
                level = _PriceLevel(price_ticks=price_ticks)
                self._bid_levels[price_ticks] = level
                bisect.insort(self._bid_ticks, price_ticks)
        else:
            level = self._ask_levels.get(price_ticks)
            if level is None:
                level = _PriceLevel(price_ticks=price_ticks)
                self._ask_levels[price_ticks] = level
                bisect.insort(self._neg_ask_ticks, -price_ticks)

        level.orders.append(entry)
        level.total_qty += remaining_qty
        self._resting_qty += remaining_qty
        self._orders[order.order_id] = entry
        self._agent_orders[order.agent_id].add(order.order_id)

    def _cancel_head_entry(self, level: _PriceLevel, head: _BookEntry, side: Side) -> None:
        del side
        qty = head.remaining_qty
        head.cancelled = True
        head.remaining_qty = 0
        level.orders.popleft()
        level.total_qty -= qty
        self._resting_qty -= qty
        self.total_cancelled_qty += qty
        self._remove_order_index(head.order)

    def _remove_order_index(self, order: Order) -> None:
        self._orders.pop(order.order_id, None)
        agent_set = self._agent_orders.get(order.agent_id)
        if agent_set is not None:
            agent_set.discard(order.order_id)
            if not agent_set:
                self._agent_orders.pop(order.agent_id, None)

    def _cleanup_level_if_empty(
        self, side: Side, price_ticks: int, level: _PriceLevel
    ) -> None:
        while level.orders and (level.orders[0].cancelled or level.orders[0].remaining_qty <= 0):
            level.orders.popleft()
        if level.total_qty > 0:
            return
        level.orders.clear()
        if side is Side.BUY:
            self._bid_levels.pop(price_ticks, None)
            idx = bisect.bisect_left(self._bid_ticks, price_ticks)
            if idx < len(self._bid_ticks) and self._bid_ticks[idx] == price_ticks:
                self._bid_ticks.pop(idx)
        else:
            self._ask_levels.pop(price_ticks, None)
            neg_t = -price_ticks
            idx = bisect.bisect_left(self._neg_ask_ticks, neg_t)
            if idx < len(self._neg_ask_ticks) and self._neg_ask_ticks[idx] == neg_t:
                self._neg_ask_ticks.pop(idx)

    def cancel_order(self, order_id: int) -> int:
        """Cancel an active resting order by ID. Returns cancelled quantity (0 if absent)."""
        entry = self._orders.pop(order_id, None)
        if entry is None:
            return 0
        qty = entry.remaining_qty
        entry.cancelled = True
        entry.remaining_qty = 0
        self._remove_order_index(entry.order)

        levels = self._bid_levels if entry.order.side is Side.BUY else self._ask_levels
        level = levels[entry.price_ticks]
        level.total_qty -= qty
        self._resting_qty -= qty
        self.total_cancelled_qty += qty
        self._cleanup_level_if_empty(entry.order.side, entry.price_ticks, level)
        return qty

    def cancel_agent_orders(self, agent_id: str, side: Optional[Side] = None) -> int:
        """Cancel all resting orders belonging to an agent (optionally filtered by side)."""
        order_ids = list(self._agent_orders.get(agent_id, ()))
        cancelled_total = 0
        for oid in order_ids:
            entry = self._orders.get(oid)
            if entry is None:
                continue
            if side is not None and entry.order.side is not side:
                continue
            cancelled_total += self.cancel_order(oid)
        return cancelled_total

    def clear_stale_outside(self, min_ticks: int, max_ticks: int, agent_id: str) -> int:
        """Cancel resting orders for an agent outside [min_ticks, max_ticks]."""
        order_ids = list(self._agent_orders.get(agent_id, ()))
        cancelled_total = 0
        for oid in order_ids:
            entry = self._orders.get(oid)
            if entry is None:
                continue
            if entry.price_ticks < min_ticks or entry.price_ticks > max_ticks:
                cancelled_total += self.cancel_order(oid)
        return cancelled_total

    def snapshot(self, timestamp_us: int) -> BookSnapshot:
        """Produce an immutable L1/L2 BookSnapshot with microprice calculation."""
        bid_ticks_top5 = self._bid_ticks[-5:][::-1]
        ask_ticks_top5 = [-t for t in self._neg_ask_ticks[-5:][::-1]]

        top_bids = tuple(
            (ticks_to_price(t, self.tick_size), self._bid_levels[t].total_qty)
            for t in bid_ticks_top5
        )
        top_asks = tuple(
            (ticks_to_price(t, self.tick_size), self._ask_levels[t].total_qty)
            for t in ask_ticks_top5
        )

        bid_depth_5 = sum(sz for _, sz in top_bids)
        ask_depth_5 = sum(sz for _, sz in top_asks)

        if top_bids and top_asks:
            best_bid, bid_size = top_bids[0]
            best_ask, ask_size = top_asks[0]
            mid_price = 0.5 * (best_bid + best_ask)
            total_bbo = bid_size + ask_size
            microprice = (
                (best_bid * ask_size + best_ask * bid_size) / total_bbo
                if total_bbo > 0
                else mid_price
            )
            spread = round(best_ask - best_bid, 8)
            self._reference_price = mid_price
        elif top_bids:
            best_bid, bid_size = top_bids[0]
            best_ask = round(best_bid + self.tick_size, 8)
            ask_size = 0
            mid_price = 0.5 * (best_bid + best_ask)
            microprice = best_bid + 0.75 * self.tick_size
            spread = self.tick_size
            self._reference_price = mid_price
        elif top_asks:
            best_ask, ask_size = top_asks[0]
            best_bid = max(self.tick_size, round(best_ask - self.tick_size, 8))
            bid_size = 0
            mid_price = 0.5 * (best_bid + best_ask)
            microprice = max(self.tick_size, best_ask - 0.75 * self.tick_size)
            spread = round(best_ask - best_bid, 8)
            self._reference_price = mid_price
        else:
            ref = max(2.0 * self.tick_size, self._reference_price)
            best_bid = round(ref - self.tick_size, 8)
            best_ask = round(ref + self.tick_size, 8)
            bid_size = 0
            ask_size = 0
            mid_price = 0.5 * (best_bid + best_ask)
            microprice = mid_price
            spread = round(best_ask - best_bid, 8)

        return BookSnapshot(
            timestamp_us=timestamp_us,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_size=bid_size,
            ask_size=ask_size,
            mid_price=mid_price,
            microprice=microprice,
            spread=spread,
            bid_depth_5=bid_depth_5,
            ask_depth_5=ask_depth_5,
            last_trade_price=self.last_trade_price,
            last_trade_qty=self.last_trade_qty,
            last_trade_side=self.last_trade_side,
            top_bids=top_bids,
            top_asks=top_asks,
        )
