"""Out-of-sample adversarial, flash-crash, and toxic-flow resilience tests."""

from __future__ import annotations

import numpy as np

from src.adversaries import PredatorySpooferAgent
from src.agent import AdaptiveMarketMaker, AgentConfig
from src.lob import LimitOrderBook
from src.metrics import aggregate_metrics
from src.models import Order, OrderType, Regime, Side
from src.simulator import MarketTournamentSimulator, SimulationConfig
from src.toxicity import ToxicityConfig, ToxicityEstimator


def test_out_of_sample_normal_regime_generalization() -> None:
    """On unseen seeds in NORMAL flow, Adaptive MM is profitable and beats Naive MM."""
    oos_seeds = (101, 202, 303)
    a_list = []
    n_list = []
    for seed in oos_seeds:
        res = MarketTournamentSimulator(
            SimulationConfig(regime=Regime.NORMAL, n_ticks=2_000, seed=seed)
        ).run(warmup_jit=True)
        assert res.invariant_violations == 0
        assert res.adaptive_metrics.max_inv_utilization <= 1.0
        a_list.append(res.adaptive_metrics)
        n_list.append(res.naive_metrics)

    a_agg = aggregate_metrics(a_list)
    n_agg = aggregate_metrics(n_list)
    assert a_agg.total_pnl > 0.0
    assert a_agg.sharpe_ratio > n_agg.sharpe_ratio
    assert a_agg.max_drawdown <= n_agg.max_drawdown + 5.0


def test_out_of_sample_flash_crash_survival() -> None:
    """In unseen FLASH_CRASH regimes, Adaptive MM slashes drawdown and outperforms Naive MM."""
    oos_seeds = (505, 606)
    a_list = []
    n_list = []
    for seed in oos_seeds:
        res = MarketTournamentSimulator(
            SimulationConfig(regime=Regime.FLASH_CRASH, n_ticks=2_000, seed=seed)
        ).run(warmup_jit=True)
        assert res.invariant_violations == 0
        assert res.adaptive_metrics.max_inv_utilization <= 1.0
        assert res.one_sided_pulls > 0
        a_list.append(res.adaptive_metrics)
        n_list.append(res.naive_metrics)

    a_agg = aggregate_metrics(a_list)
    n_agg = aggregate_metrics(n_list)
    assert a_agg.total_pnl > n_agg.total_pnl
    assert a_agg.max_drawdown < 0.25 * n_agg.max_drawdown
    assert a_agg.avg_markout_5t > n_agg.avg_markout_5t


def test_out_of_sample_high_toxicity_resilience() -> None:
    """In unseen HIGH_TOXICITY regimes, Adaptive MM defends against informed/spoofing flow."""
    oos_seeds = (707, 808)
    a_list = []
    n_list = []
    for seed in oos_seeds:
        res = MarketTournamentSimulator(
            SimulationConfig(regime=Regime.HIGH_TOXICITY, n_ticks=2_000, seed=seed)
        ).run(warmup_jit=True)
        assert res.invariant_violations == 0
        assert res.adaptive_metrics.max_inv_utilization <= 1.0
        assert res.one_sided_pulls > 0
        a_list.append(res.adaptive_metrics)
        n_list.append(res.naive_metrics)

    a_agg = aggregate_metrics(a_list)
    n_agg = aggregate_metrics(n_list)
    assert a_agg.total_pnl > n_agg.total_pnl
    assert a_agg.max_drawdown < 0.35 * n_agg.max_drawdown
    assert a_agg.avg_markout_5t > n_agg.avg_markout_5t


def test_predatory_spoofer_does_not_breach_inventory_or_crash_agent() -> None:
    """Direct stress test against high-frequency spoofing layers and snipe bursts."""
    rng = np.random.default_rng(909)
    lob = LimitOrderBook()
    est = ToxicityEstimator(ToxicityConfig())
    est.warmup()
    agent = AdaptiveMarketMaker(AgentConfig(max_inventory=25, max_drawdown=250.0))
    spoofer = PredatorySpooferAgent(spoof_prob=0.80, spoof_qty=40, spoof_ttl_ticks=1)

    fundamental = 100.0
    last_trades = []
    for t in range(400):
        ts = t * 1000
        fundamental += float(rng.normal(0.0, 0.04))
        lob.cancel_agent_orders("bg")
        lob.submit_order(
            Order(lob.next_order_id(), "bg", Side.BUY, OrderType.LIMIT, round(fundamental - 0.06, 2), 20, ts)
        )
        lob.submit_order(
            Order(lob.next_order_id(), "bg", Side.SELL, OrderType.LIMIT, round(fundamental + 0.06, 2), 20, ts)
        )
        snap = lob.snapshot(ts)
        metrics = est.update(snap, last_trades)
        quote = agent.compute_quote(snap, metrics, t)
        assert quote.bid_price < quote.ask_price
        agent.submit_quote(lob, quote)

        trades = spoofer.act(lob, lob.snapshot(ts), fundamental, t, rng, ts)
        for tr in trades:
            if tr.maker_agent_id == agent.agent_id:
                agent.ledger.apply_fill(tr.aggressor_side.opposite, tr.price, tr.qty)
            elif tr.taker_agent_id == agent.agent_id:
                agent.ledger.apply_fill(tr.aggressor_side, tr.price, tr.qty)
        last_trades = trades
        assert abs(agent.ledger.inventory) <= 25
        lob.assert_invariants()


def test_catastrophic_crash_triggers_kill_switch_cleanly() -> None:
    """Severe crash with tight drawdown budget triggers kill-switch and cancels all quotes."""
    sim = MarketTournamentSimulator(
        SimulationConfig(
            regime=Regime.FLASH_CRASH,
            n_ticks=1_500,
            seed=99,
            max_drawdown=15.0,
        )
    )
    res = sim.run(warmup_jit=True)
    assert res.invariant_violations == 0
    assert res.adaptive_metrics.kill_switch_triggered is True
    assert res.adaptive_metrics.max_inv_utilization <= 1.0
