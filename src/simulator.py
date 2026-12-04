"""Multi-regime adversarial market-making tournament simulator."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.adversaries import (
    InformedTraderAgent,
    NaiveMarketMaker,
    NaiveMMConfig,
    NoiseTraderAgent,
    PredatorySpooferAgent,
)
from src.agent import AdaptiveMarketMaker, AgentConfig, AgentLedger
from src.lob import LimitOrderBook
from src.metrics import AgentMetrics, FillRecord, compute_agent_metrics
from src.models import (
    DEFAULT_TICK_SIZE,
    Order,
    OrderType,
    Quote,
    Regime,
    Side,
    Trade,
    round_to_tick,
)
from src.toxicity import ToxicityConfig, ToxicityEstimator, ToxicityMetrics


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Parameters governing a single deterministic tournament episode."""

    regime: Regime = Regime.NORMAL
    n_ticks: int = 2_500
    seed: int = 42
    initial_price: float = 100.0
    tick_size: float = DEFAULT_TICK_SIZE
    tick_interval_us: int = 1_000
    initial_capital: float = 10_000.0
    max_inventory: int = 40
    max_drawdown: float = 300.0
    lookahead_ticks: int = 4
    noise_rate: float = 2.4
    informed_participation: float = 0.85
    spoof_prob: float = 0.22


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Complete episode results and invariant audit telemetry."""

    regime: Regime
    seed: int
    n_ticks: int
    adaptive_metrics: AgentMetrics
    naive_metrics: AgentMetrics
    total_trades: int
    mean_toxicity: float
    max_toxicity: float
    one_sided_pulls: int
    invariant_violations: int


def generate_fundamental_path(
    regime: Regime,
    n_ticks: int,
    initial_price: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a synthetic latent fundamental price trajectory for the given regime."""
    path = np.empty(n_ticks + 10, dtype=np.float64)
    path[0] = initial_price
    anchor = initial_price

    if regime is Regime.NORMAL:
        theta = 0.004
        sigma = 0.025
        jump_prob = 0.004
        jump_sigma = 0.12
        for t in range(1, len(path)):
            prev = path[t - 1]
            drift = theta * (anchor - prev)
            shock = float(rng.normal(0.0, sigma))
            jump = float(rng.normal(0.0, jump_sigma)) if rng.random() < jump_prob else 0.0
            path[t] = max(20.0, prev + drift + shock + jump)

    elif regime is Regime.FLASH_CRASH:
        crash_start = int(0.28 * n_ticks)
        crash_end = int(0.44 * n_ticks)
        recovery_end = int(0.65 * n_ticks)
        crash_len = max(1, crash_end - crash_start)
        per_tick_crash = -9.5 / crash_len

        for t in range(1, len(path)):
            prev = path[t - 1]
            if t < crash_start:
                shock = float(rng.normal(0.0, 0.025))
            elif t < crash_end:
                shock = per_tick_crash + float(rng.normal(-0.01, 0.11))
            elif t < recovery_end:
                # Volatile dead-cat bounce / aftershock phase
                bounce = 0.018 if (t - crash_end) < crash_len else 0.0
                shock = bounce + float(rng.normal(0.0, 0.085))
            else:
                shock = 0.002 * (initial_price * 0.94 - prev) + float(rng.normal(0.0, 0.045))
            path[t] = max(20.0, prev + shock)

    else:  # Regime.HIGH_TOXICITY
        sigma = 0.035
        jump_prob = 0.055
        for t in range(1, len(path)):
            prev = path[t - 1]
            drift = 0.003 * (anchor - prev)
            shock = float(rng.normal(0.0, sigma))
            jump = 0.0
            if rng.random() < jump_prob:
                direction = 1.0 if rng.random() < 0.5 else -1.0
                jump = direction * float(rng.uniform(0.14, 0.34))
            path[t] = max(20.0, prev + drift + shock + jump)

    return path


class MarketTournamentSimulator:
    """Head-to-head adversarial LOB simulator comparing Adaptive vs Naive Market Makers."""

    def __init__(
        self,
        sim_config: SimulationConfig | None = None,
        agent_config: AgentConfig | None = None,
        toxicity_config: ToxicityConfig | None = None,
    ) -> None:
        self.sim_config = sim_config or SimulationConfig()
        self.agent_config = agent_config or AgentConfig(
            initial_capital=self.sim_config.initial_capital,
            max_inventory=self.sim_config.max_inventory,
            max_drawdown=self.sim_config.max_drawdown,
            total_session_ticks=self.sim_config.n_ticks,
            tick_size=self.sim_config.tick_size,
        )
        self.toxicity_config = toxicity_config or ToxicityConfig(
            tick_size=self.sim_config.tick_size
        )

    def _refresh_background_liquidity(
        self,
        lob: LimitOrderBook,
        bg_id: str,
        fundamental: float,
        timestamp_us: int,
    ) -> None:
        """Maintain passive far-touch depth so price discovery continues if MMs pull quotes."""
        tick = self.sim_config.tick_size
        lob.cancel_agent_orders(bg_id)
        offsets = (4, 7, 11, 16)
        sizes = (6, 10, 14, 20)
        for off, sz in zip(offsets, sizes):
            bid_px = max(tick, round_to_tick(fundamental - off * tick, tick))
            ask_px = round_to_tick(fundamental + off * tick, tick)
            # Keep background depth strictly passive relative to current opposite BBO.
            if lob.best_ask is not None and bid_px >= lob.best_ask:
                bid_px = max(tick, round_to_tick(lob.best_ask - tick, tick))
            if lob.best_bid is not None and ask_px <= lob.best_bid:
                ask_px = round_to_tick(lob.best_bid + tick, tick)
            if bid_px < ask_px:
                lob.submit_order(
                    Order(
                        order_id=lob.next_order_id(),
                        agent_id=bg_id,
                        side=Side.BUY,
                        order_type=OrderType.LIMIT,
                        price=bid_px,
                        qty=sz,
                        timestamp_us=timestamp_us,
                        post_only=True,
                    )
                )
                lob.submit_order(
                    Order(
                        order_id=lob.next_order_id(),
                        agent_id=bg_id,
                        side=Side.SELL,
                        order_type=OrderType.LIMIT,
                        price=ask_px,
                        qty=sz,
                        timestamp_us=timestamp_us,
                        post_only=True,
                    )
                )

    def run(self, *, warmup_jit: bool = True) -> SimulationResult:
        """Execute a deterministic multi-agent tournament episode."""
        cfg = self.sim_config
        rng = np.random.default_rng(cfg.seed)
        fundamentals = generate_fundamental_path(
            cfg.regime, cfg.n_ticks, cfg.initial_price, rng
        )

        lob = LimitOrderBook(
            tick_size=cfg.tick_size,
            prevent_self_trade=True,
            initial_reference_price=cfg.initial_price,
        )
        estimator = ToxicityEstimator(self.toxicity_config)
        if warmup_jit:
            estimator.warmup()

        adaptive_mm = AdaptiveMarketMaker(self.agent_config)
        adaptive_mm.reset(cfg.initial_price)

        naive_mm = NaiveMarketMaker(
            NaiveMMConfig(
                agent_id="naive_mm",
                initial_capital=cfg.initial_capital,
                max_inventory=cfg.max_inventory,
                fixed_half_spread=0.03,
                base_quote_qty=self.agent_config.base_quote_qty,
                tick_size=cfg.tick_size,
            )
        )
        naive_mm.reset(cfg.initial_price)

        regime_noise_rate = cfg.noise_rate
        regime_informed_prob = cfg.informed_participation
        regime_spoof_prob = cfg.spoof_prob
        informed_thresh = 0.035

        if cfg.regime is Regime.FLASH_CRASH:
            regime_noise_rate = 2.2
            regime_informed_prob = 0.92
            regime_spoof_prob = 0.30
            informed_thresh = 0.030
        elif cfg.regime is Regime.HIGH_TOXICITY:
            regime_noise_rate = 2.0
            regime_informed_prob = 0.96
            regime_spoof_prob = 0.42
            informed_thresh = 0.025

        noise_agent = NoiseTraderAgent(
            arrival_rate=regime_noise_rate, tick_size=cfg.tick_size
        )
        informed_agent = InformedTraderAgent(
            edge_threshold=informed_thresh,
            participation_prob=regime_informed_prob,
            tick_size=cfg.tick_size,
        )
        spoofer_agent = PredatorySpooferAgent(
            spoof_prob=regime_spoof_prob,
            tick_size=cfg.tick_size,
        )
        bg_ledger = AgentLedger("bg_liquidity", initial_capital=1_000_000.0)

        ledgers: dict[str, AgentLedger] = {
            adaptive_mm.agent_id: adaptive_mm.ledger,
            naive_mm.agent_id: naive_mm.ledger,
            noise_agent.agent_id: noise_agent.ledger,
            informed_agent.agent_id: informed_agent.ledger,
            spoofer_agent.agent_id: spoofer_agent.ledger,
            bg_ledger.agent_id: bg_ledger,
        }

        self._refresh_background_liquidity(lob, bg_ledger.agent_id, fundamentals[0], 0)

        adaptive_eq: list[float] = []
        adaptive_inv: list[int] = []
        adaptive_fills: list[FillRecord] = []
        adaptive_latencies_ns: list[int] = []

        naive_eq: list[float] = []
        naive_inv: list[int] = []
        naive_fills: list[FillRecord] = []

        mid_curve: list[float] = []
        last_tick_trades: list[Trade] = []
        last_end_mid = cfg.initial_price
        total_trades = 0
        tox_sum = 0.0
        max_tox = 0.0
        one_sided_pulls = 0
        invariant_violations = 0

        for t in range(cfg.n_ticks):
            ts_us = t * cfg.tick_interval_us
            fundamental = float(fundamentals[t])
            future_fundamental = float(fundamentals[min(len(fundamentals) - 1, t + cfg.lookahead_ticks)])

            self._refresh_background_liquidity(lob, bg_ledger.agent_id, fundamental, ts_us)
            snap = lob.snapshot(ts_us)
            mid_curve.append(snap.mid_price)

            # Timed hot-path: estimator update + Avellaneda-Stoikov quote generation.
            t0 = time.perf_counter_ns()
            metrics: ToxicityMetrics = estimator.update(snap, last_tick_trades, use_jit=True)
            a_quote: Quote = adaptive_mm.compute_quote(snap, metrics, t)
            t1 = time.perf_counter_ns()
            adaptive_latencies_ns.append(t1 - t0)

            tox_sum += metrics.toxicity_score
            if metrics.toxicity_score > max_tox:
                max_tox = metrics.toxicity_score
            if a_quote.pull_reason.startswith("PULL_"):
                one_sided_pulls += 1

            # Hard runtime invariant checks on emitted quote.
            if (
                a_quote.bid_price >= a_quote.ask_price
                or abs(adaptive_mm.ledger.inventory) > cfg.max_inventory
            ):
                invariant_violations += 1

            n_quote = naive_mm.compute_quote(snap)

            # Alternate quote submission order each tick so queue priority is fair.
            if t % 2 == 0:
                adaptive_mm.submit_quote(lob, a_quote)
                naive_mm.submit_quote(lob, n_quote)
            else:
                naive_mm.submit_quote(lob, n_quote)
                adaptive_mm.submit_quote(lob, a_quote)

            # Re-snapshot after MM quotes before adversarial order flow arrives.
            post_quote_snap = lob.snapshot(ts_us)
            tick_trades: list[Trade] = []
            tick_trades.extend(noise_agent.act(lob, post_quote_snap, rng, ts_us))
            tick_trades.extend(
                informed_agent.act(lob, post_quote_snap, future_fundamental, rng, ts_us)
            )
            tick_trades.extend(
                spoofer_agent.act(lob, post_quote_snap, fundamental, t, rng, ts_us)
            )

            # Settle every trade deterministically into agent ledgers.
            for tr in tick_trades:
                maker_side = tr.aggressor_side.opposite
                ledgers[tr.maker_agent_id].apply_fill(maker_side, tr.price, tr.qty)
                ledgers[tr.taker_agent_id].apply_fill(tr.aggressor_side, tr.price, tr.qty)
                if tr.maker_agent_id == adaptive_mm.agent_id:
                    adaptive_fills.append(FillRecord(t, maker_side, tr.price, tr.qty))
                elif tr.maker_agent_id == naive_mm.agent_id:
                    naive_fills.append(FillRecord(t, maker_side, tr.price, tr.qty))

            last_tick_trades = tick_trades
            total_trades += len(tick_trades)

            end_snap = lob.snapshot(ts_us)
            last_end_mid = end_snap.mid_price
            a_state = adaptive_mm.ledger.mark_to_market(end_snap.mid_price)
            n_state = naive_mm.ledger.mark_to_market(end_snap.mid_price)

            # Immediate post-trade kill-switch cleanup so zero resting risk persists.
            if a_state.drawdown >= cfg.max_drawdown and not adaptive_mm.ledger.kill_switch_triggered:
                adaptive_mm.ledger.kill_switch_triggered = True
                lob.cancel_agent_orders(adaptive_mm.agent_id)

            if abs(a_state.inventory) > cfg.max_inventory:
                invariant_violations += 1

            adaptive_eq.append(a_state.equity)
            adaptive_inv.append(a_state.inventory)
            naive_eq.append(n_state.equity)
            naive_inv.append(n_state.inventory)

        a_final = adaptive_mm.ledger.mark_to_market(last_end_mid)
        n_final = naive_mm.ledger.mark_to_market(last_end_mid)

        lob.assert_invariants()

        adaptive_metrics = compute_agent_metrics(
            agent_id=adaptive_mm.agent_id,
            equity_curve=adaptive_eq,
            inventory_curve=adaptive_inv,
            mid_curve=mid_curve,
            fills=adaptive_fills,
            latencies_ns=adaptive_latencies_ns,
            initial_capital=cfg.initial_capital,
            max_inventory=cfg.max_inventory,
            realized_pnl=a_final.realized_pnl,
            unrealized_pnl=a_final.unrealized_pnl,
            quoted_qty=a_final.quoted_qty,
            total_volume=a_final.total_volume,
            fill_count=a_final.fill_count,
            kill_switch_triggered=a_final.kill_switch_triggered,
        )
        naive_metrics = compute_agent_metrics(
            agent_id=naive_mm.agent_id,
            equity_curve=naive_eq,
            inventory_curve=naive_inv,
            mid_curve=mid_curve,
            fills=naive_fills,
            latencies_ns=[],
            initial_capital=cfg.initial_capital,
            max_inventory=cfg.max_inventory,
            realized_pnl=n_final.realized_pnl,
            unrealized_pnl=n_final.unrealized_pnl,
            quoted_qty=n_final.quoted_qty,
            total_volume=n_final.total_volume,
            fill_count=n_final.fill_count,
            kill_switch_triggered=n_final.kill_switch_triggered,
        )

        return SimulationResult(
            regime=cfg.regime,
            seed=cfg.seed,
            n_ticks=cfg.n_ticks,
            adaptive_metrics=adaptive_metrics,
            naive_metrics=naive_metrics,
            total_trades=total_trades,
            mean_toxicity=tox_sum / max(1, cfg.n_ticks),
            max_toxicity=max_tox,
            one_sided_pulls=one_sided_pulls,
            invariant_violations=invariant_violations,
        )
