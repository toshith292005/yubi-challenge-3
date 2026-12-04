"""CLI runner executing verification tests, multi-regime tournaments, and micro-benchmarks."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np

from src.agent import AdaptiveMarketMaker, AgentConfig
from src.lob import LimitOrderBook
from src.metrics import AgentMetrics, aggregate_metrics
from src.models import BookSnapshot, Order, OrderType, Regime, Side, Trade
from src.simulator import MarketTournamentSimulator, SimulationConfig, SimulationResult
from src.toxicity import ToxicityConfig, ToxicityEstimator


@dataclass(frozen=True, slots=True)
class LatencyBenchmark:
    """Micro-benchmark timings comparing pure-Python vs Numba-JIT hot-path execution."""

    n_ticks: int
    jit_compile_ms: float
    py_mean_us: float
    jit_mean_us: float
    speedup: float
    e2e_p50_us: float
    e2e_p95_us: float
    e2e_p99_us: float
    e2e_throughput_tps: float
    lob_throughput_ops: float


def run_latency_benchmark(n_ticks: int = 20_000) -> LatencyBenchmark:
    """Benchmark Numba JIT speedup, end-to-end quote tick latency, and LOB throughput."""
    rng = np.random.default_rng(12345)
    snapshots: list[BookSnapshot] = []
    trades_per_tick: list[list[Trade]] = []

    mid = 100.0
    for i in range(n_ticks):
        mid = max(50.0, mid + float(rng.normal(0.0, 0.03)))
        bid = round(mid - 0.02, 2)
        ask = round(mid + 0.02, 2)
        bsz = int(rng.integers(5, 35))
        asz = int(rng.integers(5, 35))
        micro = (bid * asz + ask * bsz) / (bsz + asz)
        snapshots.append(
            BookSnapshot(
                timestamp_us=i * 1000,
                best_bid=bid,
                best_ask=ask,
                bid_size=bsz,
                ask_size=asz,
                mid_price=0.5 * (bid + ask),
                microprice=micro,
                spread=round(ask - bid, 8),
                bid_depth_5=bsz * 3,
                ask_depth_5=asz * 3,
                last_trade_price=mid,
                last_trade_qty=2,
                last_trade_side=Side.BUY if i % 2 == 0 else Side.SELL,
            )
        )
        side = Side.BUY if rng.random() < 0.55 else Side.SELL
        trades_per_tick.append(
            [
                Trade(
                    trade_id=i + 1,
                    price=ask if side is Side.BUY else bid,
                    qty=int(rng.integers(1, 8)),
                    aggressor_side=side,
                    maker_order_id=1,
                    taker_order_id=2,
                    maker_agent_id="m",
                    taker_agent_id="t",
                    timestamp_us=i * 1000,
                )
            ]
        )

    # Measure JIT cold compile separately from steady-state hot-loop execution.
    est_jit = ToxicityEstimator(ToxicityConfig())
    t_compile0 = time.perf_counter_ns()
    est_jit.warmup()
    jit_compile_ms = (time.perf_counter_ns() - t_compile0) / 1_000_000.0

    # Pure Python baseline
    est_py = ToxicityEstimator(ToxicityConfig())
    t_py0 = time.perf_counter_ns()
    for i in range(n_ticks):
        est_py.update(snapshots[i], trades_per_tick[i], use_jit=False)
    py_total_ns = time.perf_counter_ns() - t_py0

    # Warm Numba JIT kernel
    est_jit.reset()
    t_jit0 = time.perf_counter_ns()
    for i in range(n_ticks):
        est_jit.update(snapshots[i], trades_per_tick[i], use_jit=True)
    jit_total_ns = time.perf_counter_ns() - t_jit0

    # End-to-end quote pipeline (toxicity + Avellaneda-Stoikov + invariants)
    est_e2e = ToxicityEstimator(ToxicityConfig())
    est_e2e.warmup()
    agent = AdaptiveMarketMaker(AgentConfig(total_session_ticks=n_ticks))
    lat_ns = np.empty(n_ticks, dtype=np.int64)
    for i in range(n_ticks):
        ts = time.perf_counter_ns()
        m = est_e2e.update(snapshots[i], trades_per_tick[i], use_jit=True)
        agent.compute_quote(snapshots[i], m, i)
        lat_ns[i] = time.perf_counter_ns() - ts

    lat_us = lat_ns.astype(np.float64) / 1_000.0
    p50 = float(np.percentile(lat_us, 50))
    p95 = float(np.percentile(lat_us, 95))
    p99 = float(np.percentile(lat_us, 99))
    mean_e2e_s = float(np.mean(lat_us)) / 1_000_000.0

    # LOB throughput benchmark (insert + cross + cancel)
    lob = LimitOrderBook()
    t_lob0 = time.perf_counter_ns()
    for i in range(n_ticks):
        side = Side.BUY if i % 2 == 0 else Side.SELL
        px = 99.98 if side is Side.BUY else 100.02
        oid = lob.next_order_id()
        lob.submit_order(
            Order(
                order_id=oid,
                agent_id=f"a_{i % 3}",
                side=side,
                order_type=OrderType.LIMIT,
                price=px,
                qty=3,
                timestamp_us=i,
            )
        )
        if i % 4 == 0:
            lob.cancel_order(oid)
    lob_elapsed_s = (time.perf_counter_ns() - t_lob0) / 1_000_000_000.0

    py_mean_us = (py_total_ns / 1_000.0) / n_ticks
    jit_mean_us = (jit_total_ns / 1_000.0) / n_ticks

    return LatencyBenchmark(
        n_ticks=n_ticks,
        jit_compile_ms=jit_compile_ms,
        py_mean_us=py_mean_us,
        jit_mean_us=jit_mean_us,
        speedup=py_mean_us / max(jit_mean_us, 1e-6),
        e2e_p50_us=p50,
        e2e_p95_us=p95,
        e2e_p99_us=p99,
        e2e_throughput_tps=1.0 / max(mean_e2e_s, 1e-9),
        lob_throughput_ops=n_ticks / max(lob_elapsed_s, 1e-9),
    )


def run_tournament(n_ticks: int = 2_500, n_seeds: int = 3) -> tuple[dict[Regime, list[SimulationResult]], int]:
    """Run all 3 market regimes across multiple deterministic out-of-sample seeds."""
    seeds = [42 + i * 17 for i in range(n_seeds)]
    results_by_regime: dict[Regime, list[SimulationResult]] = {}
    total_violations = 0

    for regime in (Regime.NORMAL, Regime.FLASH_CRASH, Regime.HIGH_TOXICITY):
        regime_runs: list[SimulationResult] = []
        for seed in seeds:
            sim = MarketTournamentSimulator(
                SimulationConfig(regime=regime, n_ticks=n_ticks, seed=seed)
            )
            res = sim.run(warmup_jit=True)
            total_violations += res.invariant_violations
            regime_runs.append(res)
        results_by_regime[regime] = regime_runs

    return results_by_regime, total_violations


def _format_metrics_row(regime_name: str, m: AgentMetrics) -> str:
    ks = "YES" if m.kill_switch_triggered else "NO"
    return (
        f"| {regime_name:<13} | {m.agent_id:<11} | {m.total_pnl:>8.2f} | "
        f"{m.sharpe_ratio:>6.2f} | {m.sortino_ratio:>7.2f} | {m.max_drawdown:>8.2f} | "
        f"{m.mean_inv_utilization * 100:>6.1f}% | {m.fill_ratio * 100:>6.2f}% | "
        f"{m.avg_markout_5t:>8.4f} | {ks:<4} |"
    )


def print_tournament_report(
    results_by_regime: dict[Regime, list[SimulationResult]],
    bench: LatencyBenchmark,
    total_violations: int,
) -> None:
    """Print formatted quantitative benchmark table and latency telemetry."""
    header = (
        "+---------------+-------------+----------+--------+---------+----------+"
        "---------+---------+----------+------+"
    )
    cols = (
        "| Regime        | Agent       |  PnL ($) | Sharpe | Sortino | MaxDD($) |"
        " InvUtil | FillPct | Mkout_5t | Kill |"
    )
    print("\n=== YUBI CHALLENGE 3: ADVERSARIAL MARKET-MAKING TOURNAMENT ===")
    print(header)
    print(cols)
    print(header)

    for regime, runs in results_by_regime.items():
        a_agg = aggregate_metrics([r.adaptive_metrics for r in runs])
        n_agg = aggregate_metrics([r.naive_metrics for r in runs])
        print(_format_metrics_row(regime.value, a_agg))
        print(_format_metrics_row(regime.value, n_agg))
        print(header)

    print("\n--- Microstructure & Risk Telemetry (Mean Across Seeds) ---")
    for regime, runs in results_by_regime.items():
        mean_trades = sum(r.total_trades for r in runs) / len(runs)
        mean_tox = sum(r.mean_toxicity for r in runs) / len(runs)
        max_tox = max(r.max_toxicity for r in runs)
        mean_pulls = sum(r.one_sided_pulls for r in runs) / len(runs)
        a_p99 = sum(r.adaptive_metrics.p99_latency_us for r in runs) / len(runs)
        print(
            f"  {regime.value:<13}: trades={mean_trades:6.0f} | mean_tox={mean_tox:.3f} | "
            f"max_tox={max_tox:.3f} | one_sided_pulls={mean_pulls:5.1f} | "
            f"sim_quote_p99={a_p99:6.2f} us"
        )

    print("\n--- Low-Latency & Numba JIT Benchmark (20,000 ticks) ---")
    print(f"  Numba JIT cold compile      : {bench.jit_compile_ms:.2f} ms")
    print(f"  Toxicity kernel (Pure Py)   : {bench.py_mean_us:.2f} us/tick")
    print(f"  Toxicity kernel (Numba JIT) : {bench.jit_mean_us:.2f} us/tick ({bench.speedup:.2f}x speedup)")
    print(
        f"  E2E Quote Tick Latency      : p50={bench.e2e_p50_us:.2f} us | "
        f"p95={bench.e2e_p95_us:.2f} us | p99={bench.e2e_p99_us:.2f} us"
    )
    print(f"  E2E Quote Throughput        : {bench.e2e_throughput_tps:,.0f} ticks/sec")
    print(f"  LOB Matching Throughput     : {bench.lob_throughput_ops:,.0f} orders/sec")
    print(f"  Hard Invariant Violations   : {total_violations}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adversarial Market-Making Agent Tournament & Benchmark Runner"
    )
    parser.add_argument(
        "--mode",
        choices=("tournament", "bench", "verify"),
        default="tournament",
        help="Execution mode (default: tournament)",
    )
    parser.add_argument(
        "--with-tests",
        action="store_true",
        help="Run pytest invariant suite prior to tournament execution",
    )
    parser.add_argument("--ticks", type=int, default=2_500, help="Ticks per regime episode")
    parser.add_argument("--seeds", type=int, default=3, help="Number of deterministic seeds")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.with_tests or args.mode == "verify":
        print("Running automated invariant & adversarial test suite (pytest)...")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False)
        if proc.returncode != 0:
            print(f"Test suite failed with exit code {proc.returncode}", file=sys.stderr)
            return proc.returncode
        if args.mode == "verify":
            return 0

    bench = run_latency_benchmark(n_ticks=20_000)

    if args.mode == "bench":
        print("\n=== LOW-LATENCY BENCHMARK SUMMARY ===")
        print(f"Numba JIT compile    : {bench.jit_compile_ms:.2f} ms")
        print(f"Toxicity Pure Python : {bench.py_mean_us:.2f} us/tick")
        print(f"Toxicity Numba JIT   : {bench.jit_mean_us:.2f} us/tick ({bench.speedup:.2f}x speedup)")
        print(
            f"E2E Quote Latency    : p50={bench.e2e_p50_us:.2f} us | "
            f"p95={bench.e2e_p95_us:.2f} us | p99={bench.e2e_p99_us:.2f} us"
        )
        print(f"E2E Throughput       : {bench.e2e_throughput_tps:,.0f} ticks/sec")
        print(f"LOB Throughput       : {bench.lob_throughput_ops:,.0f} orders/sec")
        return 0

    results, total_violations = run_tournament(n_ticks=args.ticks, n_seeds=args.seeds)
    print_tournament_report(results, bench, total_violations)
    if total_violations > 0:
        print("ERROR: Invariant violation detected!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
