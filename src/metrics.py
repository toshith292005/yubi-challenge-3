"""Quantitative performance, risk-adjusted return, markout, and latency metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.models import Side


@dataclass(frozen=True, slots=True)
class FillRecord:
    """Recorded fill for post-trade adverse-selection markout analysis."""

    tick_idx: int
    side: Side
    price: float
    qty: int


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    """Comprehensive performance, risk, inventory, and latency summary."""

    agent_id: str
    total_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    return_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_pct: float
    calmar_ratio: float
    mean_inv_utilization: float
    max_inv_utilization: float
    fill_ratio: float
    fill_count: int
    total_volume: int
    avg_markout_5t: float
    kill_switch_triggered: bool
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float
    throughput_ticks_per_sec: float


def compute_agent_metrics(
    *,
    agent_id: str,
    equity_curve: Sequence[float],
    inventory_curve: Sequence[int],
    mid_curve: Sequence[float],
    fills: Sequence[FillRecord],
    latencies_ns: Sequence[int],
    initial_capital: float,
    max_inventory: int,
    realized_pnl: float,
    unrealized_pnl: float,
    quoted_qty: int,
    total_volume: int,
    fill_count: int,
    kill_switch_triggered: bool,
    markout_horizon: int = 5,
) -> AgentMetrics:
    """Compute vectorized Sharpe, Sortino, Drawdown, Inventory Utilization, and Markouts."""
    eq = np.asarray(equity_curve, dtype=np.float64)
    inv = np.asarray(inventory_curve, dtype=np.float64)
    mids = np.asarray(mid_curve, dtype=np.float64)
    n_ticks = max(1, len(eq))

    total_pnl = realized_pnl + unrealized_pnl
    return_pct = (total_pnl / initial_capital) * 100.0

    # Tick-level equity PnL changes normalized by initial capital (Session Sharpe/Sortino).
    if len(eq) >= 2:
        step_returns = np.diff(eq) / initial_capital
        mean_r = float(np.mean(step_returns))
        std_r = float(np.std(step_returns, ddof=1))
        scale = math.sqrt(len(step_returns))
        sharpe = (mean_r / std_r) * scale if std_r > 1e-12 else 0.0

        downside = np.minimum(step_returns, 0.0)
        down_dev = float(math.sqrt(np.mean(downside * downside)))
        if down_dev > 1e-12:
            sortino = (mean_r / down_dev) * scale
        elif mean_r > 0.0:
            sortino = sharpe * 2.0
        else:
            sortino = 0.0

        running_peak = np.maximum.accumulate(eq)
        drawdowns = np.maximum(0.0, running_peak - eq)
        max_dd = float(np.max(drawdowns))
    else:
        sharpe = 0.0
        sortino = 0.0
        max_dd = 0.0

    max_dd_pct = (max_dd / initial_capital) * 100.0
    calmar = return_pct / max(max_dd_pct, 1e-6) if max_dd_pct > 1e-6 else return_pct

    if len(inv) > 0 and max_inventory > 0:
        util = np.abs(inv) / float(max_inventory)
        mean_inv_util = float(np.mean(util))
        max_inv_util = float(np.max(util))
    else:
        mean_inv_util = 0.0
        max_inv_util = 0.0

    fill_ratio = float(total_volume) / float(max(1, quoted_qty))

    # Volume-weighted 5-tick post-fill adverse-selection markout.
    markout_num = 0.0
    markout_den = 0
    max_mid_idx = len(mids) - 1
    if max_mid_idx >= 0 and fills:
        for f in fills:
            target_idx = min(max_mid_idx, f.tick_idx + markout_horizon)
            if target_idx > f.tick_idx:
                pnl_per_unit = float(f.side) * (float(mids[target_idx]) - f.price)
                markout_num += pnl_per_unit * f.qty
                markout_den += f.qty
    avg_markout = markout_num / markout_den if markout_den > 0 else 0.0

    if latencies_ns:
        lat_us = np.asarray(latencies_ns, dtype=np.float64) / 1_000.0
        p50 = float(np.percentile(lat_us, 50))
        p95 = float(np.percentile(lat_us, 95))
        p99 = float(np.percentile(lat_us, 99))
        mean_s = float(np.mean(lat_us)) / 1_000_000.0
        throughput = (1.0 / mean_s) if mean_s > 0.0 else 0.0
    else:
        p50 = p95 = p99 = throughput = 0.0

    return AgentMetrics(
        agent_id=agent_id,
        total_pnl=total_pnl,
        realized_pnl=realized_pnl,
        unrealized_pnl=unrealized_pnl,
        return_pct=return_pct,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        calmar_ratio=calmar,
        mean_inv_utilization=mean_inv_util,
        max_inv_utilization=max_inv_util,
        fill_ratio=fill_ratio,
        fill_count=fill_count,
        total_volume=total_volume,
        avg_markout_5t=avg_markout,
        kill_switch_triggered=kill_switch_triggered,
        p50_latency_us=p50,
        p95_latency_us=p95,
        p99_latency_us=p99,
        throughput_ticks_per_sec=throughput,
    )


def aggregate_metrics(items: Sequence[AgentMetrics]) -> AgentMetrics:
    """Average AgentMetrics across multiple evaluation seeds."""
    if not items:
        raise ValueError("Cannot aggregate empty metrics sequence")
    n = float(len(items))
    return AgentMetrics(
        agent_id=items[0].agent_id,
        total_pnl=sum(m.total_pnl for m in items) / n,
        realized_pnl=sum(m.realized_pnl for m in items) / n,
        unrealized_pnl=sum(m.unrealized_pnl for m in items) / n,
        return_pct=sum(m.return_pct for m in items) / n,
        sharpe_ratio=sum(m.sharpe_ratio for m in items) / n,
        sortino_ratio=sum(m.sortino_ratio for m in items) / n,
        max_drawdown=sum(m.max_drawdown for m in items) / n,
        max_drawdown_pct=sum(m.max_drawdown_pct for m in items) / n,
        calmar_ratio=sum(m.calmar_ratio for m in items) / n,
        mean_inv_utilization=sum(m.mean_inv_utilization for m in items) / n,
        max_inv_utilization=max(m.max_inv_utilization for m in items),
        fill_ratio=sum(m.fill_ratio for m in items) / n,
        fill_count=int(round(sum(m.fill_count for m in items) / n)),
        total_volume=int(round(sum(m.total_volume for m in items) / n)),
        avg_markout_5t=sum(m.avg_markout_5t for m in items) / n,
        kill_switch_triggered=any(m.kill_switch_triggered for m in items),
        p50_latency_us=sum(m.p50_latency_us for m in items) / n,
        p95_latency_us=sum(m.p95_latency_us for m in items) / n,
        p99_latency_us=sum(m.p99_latency_us for m in items) / n,
        throughput_ticks_per_sec=sum(m.throughput_ticks_per_sec for m in items) / n,
    )
