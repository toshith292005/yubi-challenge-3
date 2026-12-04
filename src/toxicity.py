"""Low-latency Numba-JIT microstructure estimators and toxic-flow detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numba as nb
import numpy as np

from src.models import BookSnapshot, Side, Trade


@dataclass(frozen=True, slots=True)
class ToxicityConfig:
    """Calibration parameters for rolling microstructure and toxicity estimators."""

    vol_window: int = 45
    ewma_alpha_fast: float = 0.30
    ewma_alpha_slow: float = 0.04
    ewma_alpha_ofi: float = 0.40
    vpin_bucket_volume: int = 28
    vpin_num_buckets: int = 12
    min_sigma_tick: float = 0.015
    max_sigma_tick: float = 2.00
    tick_size: float = 0.01


@dataclass(frozen=True, slots=True)
class ToxicityMetrics:
    """Immutable snapshot of real-time volatility, OFI, VPIN, and toxicity estimates."""

    sigma_tick: float
    sigma_fast: float
    sigma_slow: float
    vol_ratio: float
    ofi_raw: float
    ofi_normalized: float
    vpin: float
    signed_vpin: float
    microprice_divergence: float
    microprice_diff: float
    toxicity_score: float
    toxic_direction: float


@nb.njit(cache=True)
def _toxicity_step_kernel(
    best_bid: float,
    best_ask: float,
    bid_size: float,
    ask_size: float,
    mid_price: float,
    microprice: float,
    buy_vol_tick: float,
    sell_vol_tick: float,
    scalars: np.ndarray,
    dp_ring: np.ndarray,
    bucket_buys: np.ndarray,
    bucket_sells: np.ndarray,
    params: np.ndarray,
    out: np.ndarray,
) -> None:
    """Pure array-based Numba kernel updating volatility, OFI, VPIN, and toxicity.

    ``scalars`` layout:
      [0] tick_count
      [1] prev_mid
      [2] prev_bid
      [3] prev_bid_size
      [4] prev_ask
      [5] prev_ask_size
      [6] ewma_var_fast
      [7] ewma_var_slow
      [8] ewma_ofi
      [9] ewma_depth
      [10] dp_idx
      [11] dp_filled
      [12] dp_sum
      [13] dp_sq_sum
      [14] b_idx
      [15] b_filled
      [16] cur_buy_vol
      [17] cur_sell_vol
    """
    alpha_fast = params[0]
    alpha_slow = params[1]
    alpha_ofi = params[2]
    bucket_vol = params[3]
    min_sigma = params[4]
    max_sigma = params[5]
    tick_size = params[6]
    vol_window = dp_ring.shape[0]
    n_buckets = bucket_buys.shape[0]

    # Guard against corrupt non-finite inputs without poisoning rolling buffers.
    if (
        not math.isfinite(best_bid)
        or not math.isfinite(best_ask)
        or not math.isfinite(mid_price)
        or not math.isfinite(microprice)
        or best_bid <= 0.0
        or best_ask <= best_bid
        or mid_price <= 0.0
    ):
        out[0] = min_sigma
        out[1] = min_sigma
        out[2] = min_sigma
        out[3] = 1.0
        out[4] = 0.0
        out[5] = 0.0
        out[6] = 0.0
        out[7] = 0.0
        out[8] = 0.0
        out[9] = 0.0
        out[10] = 0.0
        out[11] = 0.0
        return

    safe_bid_sz = max(0.0, bid_size) if math.isfinite(bid_size) else 0.0
    safe_ask_sz = max(0.0, ask_size) if math.isfinite(ask_size) else 0.0
    safe_buy_v = max(0.0, buy_vol_tick) if math.isfinite(buy_vol_tick) else 0.0
    safe_sell_v = max(0.0, sell_vol_tick) if math.isfinite(sell_vol_tick) else 0.0

    tick_count = int(scalars[0])
    min_var = min_sigma * min_sigma

    # 1. Rolling + EWMA Price Volatility
    if tick_count == 0:
        scalars[1] = mid_price
        scalars[2] = best_bid
        scalars[3] = safe_bid_sz
        scalars[4] = best_ask
        scalars[5] = safe_ask_sz
        scalars[6] = min_var
        scalars[7] = min_var
        scalars[9] = max(1.0, safe_bid_sz + safe_ask_sz)
        ofi_raw = 0.0
        sigma_fast = min_sigma
        sigma_slow = min_sigma
        sigma_tick = min_sigma
    else:
        dp = mid_price - scalars[1]
        max_dp = max_sigma * 5.0
        if dp > max_dp:
            dp = max_dp
        elif dp < -max_dp:
            dp = -max_dp
        scalars[1] = mid_price

        dp_idx = int(scalars[10])
        dp_filled = int(scalars[11])
        if dp_filled == vol_window:
            old_dp = dp_ring[dp_idx]
            scalars[12] -= old_dp
            scalars[13] -= old_dp * old_dp
        else:
            dp_filled += 1
            scalars[11] = float(dp_filled)

        dp_ring[dp_idx] = dp
        scalars[12] += dp
        scalars[13] += dp * dp
        scalars[10] = float((dp_idx + 1) % vol_window)

        if dp_filled > 1:
            mean_dp = scalars[12] / dp_filled
            roll_var = max(0.0, (scalars[13] / dp_filled) - mean_dp * mean_dp)
        else:
            roll_var = min_var

        ewma_fast = (1.0 - alpha_fast) * scalars[6] + alpha_fast * (dp * dp)
        ewma_slow = (1.0 - alpha_slow) * scalars[7] + alpha_slow * (dp * dp)
        scalars[6] = ewma_fast
        scalars[7] = ewma_slow

        sigma_fast = math.sqrt(max(ewma_fast, min_var))
        sigma_slow = math.sqrt(max(ewma_slow, min_var))
        sigma_roll = math.sqrt(max(roll_var, min_var))
        sigma_tick = min(max_sigma, max(sigma_fast, sigma_roll))

        # 2. Cont-Kukanov-Stoikov Order Flow Imbalance (OFI)
        prev_bid = scalars[2]
        prev_bid_sz = scalars[3]
        prev_ask = scalars[4]
        prev_ask_sz = scalars[5]

        if best_bid > prev_bid:
            e_b = safe_bid_sz
        elif best_bid == prev_bid:
            e_b = safe_bid_sz - prev_bid_sz
        else:
            e_b = -prev_bid_sz

        if best_ask < prev_ask:
            e_a = safe_ask_sz
        elif best_ask == prev_ask:
            e_a = safe_ask_sz - prev_ask_sz
        else:
            e_a = -prev_ask_sz

        ofi_raw = e_b - e_a
        scalars[2] = best_bid
        scalars[3] = safe_bid_sz
        scalars[4] = best_ask
        scalars[5] = safe_ask_sz

    scalars[0] = float(tick_count + 1)
    scalars[8] = (1.0 - alpha_ofi) * scalars[8] + alpha_ofi * ofi_raw
    scalars[9] = (1.0 - alpha_slow) * scalars[9] + alpha_slow * max(
        1.0, safe_bid_sz + safe_ask_sz
    )

    ofi_norm = math.tanh(scalars[8] / max(0.5 * scalars[9], 1.0))

    # 3. VPIN Equal-Volume Bucket Accumulator
    rem_buy = safe_buy_v
    rem_sell = safe_sell_v
    cur_buy = scalars[16]
    cur_sell = scalars[17]
    b_idx = int(scalars[14])
    b_filled = int(scalars[15])

    while (rem_buy + rem_sell) > 1e-12:
        cur_total = cur_buy + cur_sell
        space = bucket_vol - cur_total
        tick_rem = rem_buy + rem_sell
        if tick_rem >= space:
            frac = space / tick_rem
            add_b = rem_buy * frac
            add_s = rem_sell * frac
            cur_buy += add_b
            cur_sell += add_s
            rem_buy -= add_b
            rem_sell -= add_s

            bucket_buys[b_idx] = cur_buy
            bucket_sells[b_idx] = cur_sell
            b_idx = (b_idx + 1) % n_buckets
            if b_filled < n_buckets:
                b_filled += 1
            cur_buy = 0.0
            cur_sell = 0.0
        else:
            cur_buy += rem_buy
            cur_sell += rem_sell
            rem_buy = 0.0
            rem_sell = 0.0

    scalars[14] = float(b_idx)
    scalars[15] = float(b_filled)
    scalars[16] = cur_buy
    scalars[17] = cur_sell

    abs_imb_sum = 0.0
    signed_imb_sum = 0.0
    vol_sum = 0.0
    for i in range(b_filled):
        diff = bucket_buys[i] - bucket_sells[i]
        b_tot = bucket_buys[i] + bucket_sells[i]
        abs_imb_sum += abs(diff)
        signed_imb_sum += diff
        vol_sum += b_tot

    cur_tot = cur_buy + cur_sell
    if cur_tot >= 0.25 * bucket_vol or (b_filled == 0 and cur_tot > 0.0):
        cur_diff = cur_buy - cur_sell
        abs_imb_sum += abs(cur_diff)
        signed_imb_sum += cur_diff
        vol_sum += cur_tot

    if vol_sum > 0.0:
        vpin = min(1.0, max(0.0, abs_imb_sum / vol_sum))
        signed_vpin = min(1.0, max(-1.0, signed_imb_sum / vol_sum))
    else:
        vpin = 0.0
        signed_vpin = 0.0

    # 4. Microprice Divergence
    half_sp = max(0.5 * (best_ask - best_bid), tick_size)
    micro_diff = microprice - mid_price
    micro_div = micro_diff / half_sp
    if micro_div > 1.0:
        micro_div = 1.0
    elif micro_div < -1.0:
        micro_div = -1.0

    # 5. Composite Toxic-Flow Score & Directional Confidence
    vol_ratio = sigma_fast / max(sigma_slow, min_sigma)
    vpin_excess = max(0.0, min(1.0, (vpin - 0.36) / 0.54))
    vol_surge = max(0.0, min(1.0, (vol_ratio - 1.35) / 1.65))
    ofi_mag = max(0.0, min(1.0, (abs(ofi_norm) - 0.25) / 0.75))
    micro_mag = max(0.0, min(1.0, (abs(micro_div) - 0.25) / 0.75))

    toxicity_score = (
        0.44 * vpin_excess + 0.26 * ofi_mag + 0.20 * vol_surge + 0.10 * micro_mag
    )
    if toxicity_score > 1.0:
        toxicity_score = 1.0
    elif toxicity_score < 0.0:
        toxicity_score = 0.0

    # Weight instantaneous OFI + recent VPIN so direction flips rapidly on reversals.
    toxic_dir = 0.52 * ofi_norm + 0.33 * signed_vpin + 0.15 * micro_div
    if toxic_dir > 1.0:
        toxic_dir = 1.0
    elif toxic_dir < -1.0:
        toxic_dir = -1.0

    out[0] = sigma_tick
    out[1] = sigma_fast
    out[2] = sigma_slow
    out[3] = vol_ratio
    out[4] = ofi_raw
    out[5] = ofi_norm
    out[6] = vpin
    out[7] = signed_vpin
    out[8] = micro_div
    out[9] = micro_diff
    out[10] = toxicity_score
    out[11] = toxic_dir


class ToxicityEstimator:
    """Stateful real-time microstructure & toxic-flow detector backed by Numba JIT."""

    def __init__(self, config: ToxicityConfig | None = None) -> None:
        self.config = config or ToxicityConfig()
        self._scalars = np.zeros(18, dtype=np.float64)
        self._dp_ring = np.zeros(self.config.vol_window, dtype=np.float64)
        self._bucket_buys = np.zeros(self.config.vpin_num_buckets, dtype=np.float64)
        self._bucket_sells = np.zeros(self.config.vpin_num_buckets, dtype=np.float64)
        self._params = np.array(
            [
                self.config.ewma_alpha_fast,
                self.config.ewma_alpha_slow,
                self.config.ewma_alpha_ofi,
                float(self.config.vpin_bucket_volume),
                self.config.min_sigma_tick,
                self.config.max_sigma_tick,
                self.config.tick_size,
            ],
            dtype=np.float64,
        )
        self._out = np.zeros(12, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        """Clear all rolling estimator buffers."""
        self._scalars.fill(0.0)
        self._dp_ring.fill(0.0)
        self._bucket_buys.fill(0.0)
        self._bucket_sells.fill(0.0)
        self._out.fill(0.0)

    def warmup(self) -> None:
        """Trigger ahead-of-time Numba JIT compilation before hot-loop timing."""
        tmp_scalars = np.zeros(18, dtype=np.float64)
        tmp_dp = np.zeros(self.config.vol_window, dtype=np.float64)
        tmp_bb = np.zeros(self.config.vpin_num_buckets, dtype=np.float64)
        tmp_bs = np.zeros(self.config.vpin_num_buckets, dtype=np.float64)
        tmp_out = np.zeros(12, dtype=np.float64)
        _toxicity_step_kernel(
            99.99,
            100.01,
            10.0,
            10.0,
            100.00,
            100.00,
            5.0,
            5.0,
            tmp_scalars,
            tmp_dp,
            tmp_bb,
            tmp_bs,
            self._params,
            tmp_out,
        )

    def update(
        self,
        snapshot: BookSnapshot,
        trades: Iterable[Trade] = (),
        *,
        use_jit: bool = True,
    ) -> ToxicityMetrics:
        """Update rolling estimators for the current tick and return immutable metrics."""
        buy_vol = 0.0
        sell_vol = 0.0
        for trade in trades:
            if trade.aggressor_side is Side.BUY:
                buy_vol += float(trade.qty)
            else:
                sell_vol += float(trade.qty)

        kernel = _toxicity_step_kernel if use_jit else _toxicity_step_kernel.py_func
        kernel(
            float(snapshot.best_bid),
            float(snapshot.best_ask),
            float(snapshot.bid_size),
            float(snapshot.ask_size),
            float(snapshot.mid_price),
            float(snapshot.microprice),
            buy_vol,
            sell_vol,
            self._scalars,
            self._dp_ring,
            self._bucket_buys,
            self._bucket_sells,
            self._params,
            self._out,
        )
        o = self._out
        return ToxicityMetrics(
            sigma_tick=float(o[0]),
            sigma_fast=float(o[1]),
            sigma_slow=float(o[2]),
            vol_ratio=float(o[3]),
            ofi_raw=float(o[4]),
            ofi_normalized=float(o[5]),
            vpin=float(o[6]),
            signed_vpin=float(o[7]),
            microprice_divergence=float(o[8]),
            microprice_diff=float(o[9]),
            toxicity_score=float(o[10]),
            toxic_direction=float(o[11]),
        )
