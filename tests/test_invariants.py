"""Property-based Hypothesis and invariant tests for quotes, risk caps, and JIT parity."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.agent import AdaptiveMarketMaker, AgentConfig, AgentLedger
from src.lob import LimitOrderBook
from src.models import BookSnapshot, Order, OrderType, Side, Trade
from src.toxicity import ToxicityConfig, ToxicityEstimator, ToxicityMetrics


@settings(max_examples=200, deadline=None)
@given(
    best_bid=st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    spread=st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False),
    bid_sz=st.integers(min_value=1, max_value=500),
    ask_sz=st.integers(min_value=1, max_value=500),
    inventory=st.integers(min_value=-40, max_value=40),
    sigma_tick=st.floats(min_value=0.005, max_value=2.0, allow_nan=False, allow_infinity=False),
    vpin=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    tox=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    tox_dir=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    step_idx=st.integers(min_value=0, max_value=5000),
)
def test_quote_invariants_under_arbitrary_states(
    best_bid: float,
    spread: float,
    bid_sz: int,
    ask_sz: int,
    inventory: int,
    sigma_tick: float,
    vpin: float,
    tox: float,
    tox_dir: float,
    step_idx: int,
) -> None:
    """Quotes must satisfy bid < ask, finite math, and |q + fill| <= Q_max everywhere."""
    best_bid_r = round(best_bid, 2)
    best_ask_r = round(best_bid_r + max(0.01, round(spread, 2)), 2)
    mid = 0.5 * (best_bid_r + best_ask_r)
    micro = (best_bid_r * ask_sz + best_ask_r * bid_sz) / (bid_sz + ask_sz)

    snap = BookSnapshot(
        timestamp_us=step_idx * 1000,
        best_bid=best_bid_r,
        best_ask=best_ask_r,
        bid_size=bid_sz,
        ask_size=ask_sz,
        mid_price=mid,
        microprice=micro,
        spread=round(best_ask_r - best_bid_r, 8),
        bid_depth_5=bid_sz,
        ask_depth_5=ask_sz,
        last_trade_price=mid,
        last_trade_qty=1,
        last_trade_side=Side.BUY,
    )
    metrics = ToxicityMetrics(
        sigma_tick=sigma_tick,
        sigma_fast=sigma_tick,
        sigma_slow=max(0.01, sigma_tick * 0.8),
        vol_ratio=1.25,
        ofi_raw=0.0,
        ofi_normalized=tox_dir,
        vpin=vpin,
        signed_vpin=tox_dir,
        microprice_divergence=max(-1.0, min(1.0, (micro - mid) / max(0.01, 0.5 * snap.spread))),
        microprice_diff=micro - mid,
        toxicity_score=tox,
        toxic_direction=tox_dir,
    )
    cfg = AgentConfig(max_inventory=40, min_spread_ticks=2)
    agent = AdaptiveMarketMaker(cfg)
    agent.ledger.inventory = inventory
    agent.ledger._last_mark_price = mid

    q = agent.compute_quote(snap, metrics, step_idx)

    # Hard invariants
    assert math.isfinite(q.bid_price) and math.isfinite(q.ask_price)
    assert math.isfinite(q.reservation_price) and math.isfinite(q.half_spread)
    assert 0.0 < q.bid_price < q.ask_price
    assert round(q.ask_price - q.bid_price, 8) >= cfg.min_spread_ticks * cfg.tick_size - 1e-9
    assert q.bid_qty >= 0 and q.ask_qty >= 0
    assert abs(inventory + q.bid_qty) <= cfg.max_inventory
    assert abs(inventory - q.ask_qty) <= cfg.max_inventory


@settings(max_examples=100, deadline=None)
@given(
    actions=st.lists(
        st.tuples(
            st.sampled_from([Side.BUY, Side.SELL]),
            st.floats(min_value=50.0, max_value=150.0, allow_nan=False, allow_infinity=False),
            st.integers(min_value=1, max_value=25),
        ),
        min_size=1,
        max_size=60,
    ),
    mark_price=st.floats(min_value=50.0, max_value=150.0, allow_nan=False, allow_infinity=False),
)
def test_ledger_accounting_identity(
    actions: list[tuple[Side, float, int]],
    mark_price: float,
) -> None:
    """Realized + unrealized PnL must always equal cash + inventory * mark_price."""
    ledger = AgentLedger("test_agent", initial_capital=10_000.0)
    for side, px, qty in actions:
        ledger.apply_fill(side, round(px, 2), qty)
    state = ledger.mark_to_market(round(mark_price, 2))
    cash_pnl = state.cash + state.inventory * round(mark_price, 2)
    assert state.total_pnl == pytest.approx(cash_pnl, abs=1e-6)
    assert state.drawdown >= 0.0


def test_nan_and_corrupt_metrics_fail_safe() -> None:
    """Non-finite estimator inputs and NaN toxicity metrics never propagate NaNs or crash."""
    est = ToxicityEstimator(ToxicityConfig())
    est.warmup()
    valid_snap = BookSnapshot(
        timestamp_us=1000,
        best_bid=99.99,
        best_ask=100.01,
        bid_size=10,
        ask_size=10,
        mid_price=100.00,
        microprice=100.00,
        spread=0.02,
        bid_depth_5=10,
        ask_depth_5=10,
        last_trade_price=100.00,
        last_trade_qty=1,
        last_trade_side=Side.BUY,
    )
    est.update(valid_snap, [])

    bad_metrics = ToxicityMetrics(
        sigma_tick=float("nan"),
        sigma_fast=float("inf"),
        sigma_slow=float("nan"),
        vol_ratio=float("nan"),
        ofi_raw=float("nan"),
        ofi_normalized=float("nan"),
        vpin=float("nan"),
        signed_vpin=float("nan"),
        microprice_divergence=float("nan"),
        microprice_diff=float("nan"),
        toxicity_score=float("nan"),
        toxic_direction=float("nan"),
    )
    agent = AdaptiveMarketMaker(AgentConfig())
    q = agent.compute_quote(valid_snap, bad_metrics, step_idx=10)
    assert math.isfinite(q.bid_price) and math.isfinite(q.ask_price)
    assert q.bid_price < q.ask_price


def test_nonlinear_inventory_skew_monotonic_and_passive() -> None:
    """Higher long inventory must monotonically push quotes lower without crossing BBO."""
    snap = BookSnapshot(
        timestamp_us=10_000,
        best_bid=99.98,
        best_ask=100.02,
        bid_size=15,
        ask_size=15,
        mid_price=100.00,
        microprice=100.00,
        spread=0.04,
        bid_depth_5=30,
        ask_depth_5=30,
        last_trade_price=100.00,
        last_trade_qty=1,
        last_trade_side=Side.BUY,
    )
    metrics = ToxicityMetrics(
        sigma_tick=0.04,
        sigma_fast=0.04,
        sigma_slow=0.04,
        vol_ratio=1.0,
        ofi_raw=0.0,
        ofi_normalized=0.0,
        vpin=0.1,
        signed_vpin=0.0,
        microprice_divergence=0.0,
        microprice_diff=0.0,
        toxicity_score=0.05,
        toxic_direction=0.0,
    )
    cfg = AgentConfig(max_inventory=40)
    reservations: list[float] = []
    for inv in (0, 15, 35, 40):
        agent = AdaptiveMarketMaker(cfg)
        agent.ledger.inventory = inv
        q = agent.compute_quote(snap, metrics, step_idx=100)
        reservations.append(q.reservation_price)
        assert q.bid_price < snap.best_ask
        assert q.ask_price > snap.best_bid
        if inv == 40:
            assert q.bid_qty == 0  # Hard cap prevents buying at Q_max

    assert reservations[0] > reservations[1] > reservations[2] > reservations[3]
    # Non-linear marginal penalty grows faster near Q_max than near zero.
    slope_low = (reservations[0] - reservations[1]) / 15.0
    slope_high = (reservations[2] - reservations[3]) / 5.0
    assert slope_high > slope_low


def test_max_drawdown_kill_switch_latches_and_cancels_orders() -> None:
    """Breaching max_drawdown trips latching kill-switch and purges resting quotes."""
    lob = LimitOrderBook()
    cfg = AgentConfig(initial_capital=10_000.0, max_drawdown=100.0, max_inventory=40)
    agent = AdaptiveMarketMaker(cfg)

    snap_calm = BookSnapshot(
        timestamp_us=1000,
        best_bid=99.98,
        best_ask=100.02,
        bid_size=10,
        ask_size=10,
        mid_price=100.00,
        microprice=100.00,
        spread=0.04,
        bid_depth_5=10,
        ask_depth_5=10,
        last_trade_price=100.00,
        last_trade_qty=1,
        last_trade_side=Side.BUY,
    )
    calm_metrics = ToxicityMetrics(0.02, 0.02, 0.02, 1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.05, 0.0)
    q1 = agent.compute_quote(snap_calm, calm_metrics, 1)
    agent.submit_quote(lob, q1)
    assert len(lob.agent_order_ids(agent.agent_id)) == 2

    # Acquire 20 long lots at $100, then crash mark to $93 (-$140 > $100 max_drawdown).
    agent.ledger.apply_fill(Side.BUY, 100.0, 20)
    snap_crash = BookSnapshot(
        timestamp_us=2000,
        best_bid=92.98,
        best_ask=93.02,
        bid_size=10,
        ask_size=10,
        mid_price=93.00,
        microprice=93.00,
        spread=0.04,
        bid_depth_5=10,
        ask_depth_5=10,
        last_trade_price=93.00,
        last_trade_qty=1,
        last_trade_side=Side.SELL,
    )
    q2 = agent.compute_quote(snap_crash, calm_metrics, 2)
    agent.submit_quote(lob, q2)
    assert agent.ledger.kill_switch_triggered is True
    assert q2.regime_halted is True
    assert q2.bid_qty == 0 and q2.ask_qty == 0
    assert lob.agent_order_ids(agent.agent_id) == ()

    # Even after price recovers, latching kill-switch stays halted.
    q3 = agent.compute_quote(snap_calm, calm_metrics, 3)
    assert q3.regime_halted is True
    assert q3.bid_qty == 0 and q3.ask_qty == 0


def test_numba_jit_matches_pure_python_exactly() -> None:
    """Compiled Numba kernel must match pure-Python reference numerically across ticks."""
    cfg = ToxicityConfig()
    est_jit = ToxicityEstimator(cfg)
    est_py = ToxicityEstimator(cfg)
    est_jit.warmup()

    for t in range(120):
        bid = round(100.0 - 0.02 + 0.01 * math.sin(t / 7.0), 2)
        ask = round(bid + 0.04, 2)
        bsz = 10 + (t % 9)
        asz = 12 + ((t * 3) % 7)
        snap = BookSnapshot(
            timestamp_us=t * 1000,
            best_bid=bid,
            best_ask=ask,
            bid_size=bsz,
            ask_size=asz,
            mid_price=0.5 * (bid + ask),
            microprice=(bid * asz + ask * bsz) / (bsz + asz),
            spread=round(ask - bid, 8),
            bid_depth_5=bsz,
            ask_depth_5=asz,
            last_trade_price=bid,
            last_trade_qty=3,
            last_trade_side=Side.BUY if t % 3 != 0 else Side.SELL,
        )
        tr = [
            Trade(
                trade_id=t + 1,
                price=ask if t % 3 != 0 else bid,
                qty=4 + (t % 5),
                aggressor_side=Side.BUY if t % 3 != 0 else Side.SELL,
                maker_order_id=1,
                taker_order_id=2,
                maker_agent_id="m",
                taker_agent_id="t",
                timestamp_us=t * 1000,
            )
        ]
        m_jit = est_jit.update(snap, tr, use_jit=True)
        m_py = est_py.update(snap, tr, use_jit=False)
        assert m_jit.sigma_tick == pytest.approx(m_py.sigma_tick, rel=1e-12, abs=1e-12)
        assert m_jit.ofi_normalized == pytest.approx(m_py.ofi_normalized, rel=1e-12, abs=1e-12)
        assert m_jit.vpin == pytest.approx(m_py.vpin, rel=1e-12, abs=1e-12)
        assert m_jit.toxicity_score == pytest.approx(m_py.toxicity_score, rel=1e-12, abs=1e-12)
        assert m_jit.toxic_direction == pytest.approx(m_py.toxic_direction, rel=1e-12, abs=1e-12)
