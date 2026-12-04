"""Unit and structural invariant tests for the LimitOrderBook matching engine."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.lob import LimitOrderBook
from src.models import Order, OrderType, Quote, Side


def _limit(
    lob: LimitOrderBook,
    agent_id: str,
    side: Side,
    price: float,
    qty: int,
    ts: int = 1,
    *,
    post_only: bool = False,
) -> Order:
    return Order(
        order_id=lob.next_order_id(),
        agent_id=agent_id,
        side=side,
        order_type=OrderType.LIMIT,
        price=price,
        qty=qty,
        timestamp_us=ts,
        post_only=post_only,
    )


def test_price_time_priority_fifo() -> None:
    """Best price fills first; ties at same price fill strictly in FIFO submission order."""
    lob = LimitOrderBook()
    # Resting asks at 100.05 (two makers) and better price 100.02.
    o1 = _limit(lob, "maker_1", Side.SELL, 100.05, 5, ts=10)
    o2 = _limit(lob, "maker_2", Side.SELL, 100.05, 5, ts=20)
    o3 = _limit(lob, "maker_3", Side.SELL, 100.02, 4, ts=30)
    for o in (o1, o2, o3):
        assert lob.submit_order(o) == []

    # Aggressive buy of 11 lots must fill o3 (4 @ 100.02), then o1 (5 @ 100.05), then o2 (2 @ 100.05).
    taker = Order(
        order_id=lob.next_order_id(),
        agent_id="taker",
        side=Side.BUY,
        order_type=OrderType.IOC,
        price=100.10,
        qty=11,
        timestamp_us=40,
    )
    trades = lob.submit_order(taker)
    assert [(t.maker_agent_id, t.price, t.qty) for t in trades] == [
        ("maker_3", 100.02, 4),
        ("maker_1", 100.05, 5),
        ("maker_2", 100.05, 2),
    ]
    assert lob.best_ask == 100.05
    assert lob.resting_qty == 3
    lob.assert_invariants()


def test_post_only_rejection_and_self_trade_prevention() -> None:
    """Post-only orders crossing BBO reject cleanly; same-agent crosses cancel resting."""
    lob = LimitOrderBook(prevent_self_trade=True)
    lob.submit_order(_limit(lob, "m1", Side.SELL, 100.02, 5, ts=1))
    # Post-only buy at 100.02 crosses best ask -> must reject with zero trades.
    rejected = _limit(lob, "m2", Side.BUY, 100.02, 5, ts=2, post_only=True)
    assert lob.submit_order(rejected) == []
    assert lob.total_rejected_qty == 5

    # Same agent crossing its own resting ask cancels resting order instead of wash-trading.
    crossing_self = Order(
        order_id=lob.next_order_id(),
        agent_id="m1",
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        price=100.02,
        qty=4,
        timestamp_us=3,
    )
    assert lob.submit_order(crossing_self) == []
    assert lob.total_matched_qty == 0
    assert lob.total_cancelled_qty == 5
    assert lob.best_bid == 100.02
    assert lob.best_ask is None
    lob.assert_invariants()


def test_snapshot_microprice_and_empty_level_pruning() -> None:
    """Microprice weights opposite BBO size, and cancelled levels are immediately pruned."""
    lob = LimitOrderBook()
    b1 = _limit(lob, "a1", Side.BUY, 99.98, 10, ts=1)
    b2 = _limit(lob, "a2", Side.BUY, 99.99, 30, ts=2)
    a1 = _limit(lob, "a3", Side.SELL, 100.01, 10, ts=3)
    for o in (b1, b2, a1):
        lob.submit_order(o)

    snap = lob.snapshot(10)
    assert snap.best_bid == 99.99
    assert snap.best_ask == 100.01
    assert snap.mid_price == pytest.approx(100.00)
    expected_micro = (99.99 * 10 + 100.01 * 30) / 40
    assert snap.microprice == pytest.approx(expected_micro)

    # Cancel best bid -> must cleanly revert to 99.98 with size 10.
    assert lob.cancel_order(b2.order_id) == 30
    snap2 = lob.snapshot(20)
    assert snap2.best_bid == 99.98
    assert snap2.bid_size == 10
    lob.assert_invariants()


def test_randomized_volume_conservation_and_non_crossing() -> None:
    """Randomized sequence of LIMIT, IOC, MARKET, and CANCEL preserves volume conservation."""
    rng = np.random.default_rng(777)
    lob = LimitOrderBook()
    active_ids: list[int] = []

    for step in range(1, 1_500):
        action = rng.random()
        agent = f"ag_{int(rng.integers(0, 6))}"
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        if action < 0.55:
            px = round(100.0 + float(rng.integers(-15, 16)) * 0.01, 2)
            oid = lob.next_order_id()
            lob.submit_order(
                Order(
                    order_id=oid,
                    agent_id=agent,
                    side=side,
                    order_type=OrderType.LIMIT,
                    price=px,
                    qty=int(rng.integers(1, 12)),
                    timestamp_us=step,
                    post_only=bool(rng.random() < 0.2),
                )
            )
            active_ids.append(oid)
        elif action < 0.80:
            otype = OrderType.IOC if rng.random() < 0.7 else OrderType.MARKET
            px = (
                round(100.0 + float(rng.integers(-10, 11)) * 0.01, 2)
                if otype is OrderType.IOC
                else 0.0
            )
            lob.submit_order(
                Order(
                    order_id=lob.next_order_id(),
                    agent_id=agent,
                    side=side,
                    order_type=otype,
                    price=px,
                    qty=int(rng.integers(1, 10)),
                    timestamp_us=step,
                )
            )
        elif active_ids:
            idx = int(rng.integers(0, len(active_ids)))
            lob.cancel_order(active_ids.pop(idx))

        lob.assert_invariants()


def test_dataclass_validation_rejects_invalid_inputs() -> None:
    """Models strictly reject NaN prices, zero/negative quantities, and crossed quotes."""
    with pytest.raises(ValueError):
        Order(1, "a", Side.BUY, OrderType.LIMIT, float("nan"), 5, 0)
    with pytest.raises(ValueError):
        Order(1, "a", Side.BUY, OrderType.LIMIT, 100.0, 0, 0)
    with pytest.raises(ValueError):
        Quote(0, 100.02, 100.01, 1, 1, 100.0, 0.01, 0.0, 0.1)
    with pytest.raises(ValueError):
        Quote(0, 100.00, 100.00, 1, 1, 100.0, 0.01, 0.0, 0.1)
    assert math.isfinite(LimitOrderBook().snapshot(0).mid_price)
