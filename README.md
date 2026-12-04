# Yubi Challenge 3 — Adversarial Market-Making Agent

Production-grade, deterministic automated market-making engine built around an **Adaptive Avellaneda-Stoikov** quoting strategy, **Numba-JIT** microstructure toxicity estimators (rolling volatility, Cont-Kukanov-Stoikov OFI, VPIN, microprice divergence), strict pre-trade risk invariants, and a multi-regime **Limit Order Book (LOB)** tournament arena.

---

## Architecture Overview

```text
  +-------------------------------------------------------------------------+
  |               Multi-Regime Market Tournament Simulator                  |
  |             (NORMAL  |  FLASH_CRASH  |  HIGH_TOXICITY)                  |
  +-----------------------------------+-------------------------------------+
                                      |
          +---------------------------+---------------------------+
          v                                                       v
+-------------------+                                   +-------------------+
|  Adversaries      |   Orders (LIMIT / IOC / MARKET)   | Limit Order Book  |
| - Noise (Poisson) | --------------------------------> | (Price-Time FIFO, |
| - Informed/Toxic  |                                   |  Integer Ticks,   |
| - Predatory Spoof | <-------------------------------- |  STP & Post-Only) |
| - Naive MM (Base) |      Trades & L1/L2 Snapshots     +---------+---------+
+-------------------+                                             |
                                      Snapshots + Public Tape     |
                                      v                           |
                     +--------------------------------+           |
                     | ToxicityEstimator (Numba @njit)|           |
                     | - Rolling & EWMA Volatility    |           |
                     | - Order Flow Imbalance (OFI)   |           |
                     | - VPIN Volume-Bucket Toxicity  |           |
                     | - Microprice Divergence        |           |
                     +----------------+---------------+           |
                                      |                           |
                                      v                           |
                     +--------------------------------+           |
                     | AdaptiveMarketMaker            |           |
                     | - A-S Reservation & Spread     |           |
                     | - Non-Linear Inventory Skew    |           |
                     | - Asymmetric Widen / Side Pull |           |
                     | - |q|<=Q_max, bid<ask, KillSw  |-----------+
                     +--------------------------------+
```

---

## Tournament Tick Flow

1. **Fundamental & Book Refresh:** The simulator advances the latent fundamental path ($F_t$, unseen by market makers) and refreshes passive deep-book background liquidity.
2. **Causal Observation:** Public `BookSnapshot` and prior-tick `Trade` records feed into `ToxicityEstimator.update(...)` (Numba JIT machine code).
3. **Adaptive Quoting & Invariants:** `AdaptiveMarketMaker` computes reservation price $r(s,q,t)$, optimal A-S spread with toxic expansion, non-linear inventory skew, and hard guards (`bid < ask`, `|q| <= Q_max`, drawdown kill-switch).
4. **Fair Head-to-Head Execution:** `AdaptiveMarketMaker` and `NaiveMarketMaker` alternate quote placement order (`t % 2`) before Noise, Informed, and Predatory Spoofer agents submit aggressive/layering orders.
5. **Deterministic Settlement & Audit:** Every trade settles via exact average-cost `AgentLedger` accounting; post-trade kill-switch cleanup and LOB structural invariants (`assert_invariants()`) run continuously.

---

## One-Command Execution

### Docker (Pinned `python:3.12.8-slim`)
```bash
docker build -t yubi-mm-agent . && docker run --rm yubi-mm-agent
```

### Local (`Makefile` / Python)
```bash
make run      # Runs pytest invariant suite + 3-regime tournament + Numba latency benchmark
make test     # Runs pytest + Hypothesis property-based & adversarial test suites
make bench    # Runs 20,000-tick Numba vs Pure-Python latency & LOB throughput benchmark
```

Or directly via Python:
```bash
python -m src.main --with-tests
```

---

## Verified Docker Container Results (`python:3.12.8-slim`)

Measured inside `yubi-mm-agent` (`docker build` cold: `41.96s`; `docker run` end-to-end: `14.27s`; `16/16` pytest tests passed; 3 regimes × 3 seeds `42, 59, 76`, `2,500` ticks/episode, `$10,000` capital, `Q_max = 40`, `max_drawdown = $300`):

| Regime | Agent | PnL ($) | Sharpe | Sortino | MaxDD ($) | InvUtil | FillPct | 5-Tick Markout |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NORMAL` | **adaptive_mm** | **+21.00** | **+4.78** | **+6.30** | **3.42** | 7.8% | 27.90% | **+0.0049** |
| `NORMAL` | `naive_mm` | -14.29 | -1.71 | -1.98 | 21.80 | 16.4% | 20.20% | -0.0025 |
| `FLASH_CRASH` | **adaptive_mm** | **-26.09** | **-4.02** | **-4.74** | **35.69** | 5.6% | 21.43% | **-0.0025** |
| `FLASH_CRASH` | `naive_mm` | -594.39 | -10.63 | -11.25 | 598.12 | 29.8% | 31.99% | -0.0326 |
| `HIGH_TOXICITY` | **adaptive_mm** | **-44.86** | **-6.70** | **-7.30** | **45.96** | 4.2% | 17.67% | **-0.0119** |
| `HIGH_TOXICITY` | `naive_mm` | -334.12 | -9.92 | -10.31 | 335.36 | 24.3% | 35.36% | -0.0371 |

- **Numba Toxicity Kernel Speedup:** `27.18 us/tick` (Pure Python) -> `3.95 us/tick` (Numba JIT, **6.89x speedup**; `112.84 ms` cached JIT compile).
- **End-to-End Quote Tick Latency (20k ticks):** `p50 = 16.40 us`, `p95 = 28.40 us`, `p99 = 59.90 us` (**53,965 ticks/sec**).
- **LOB Matching Throughput:** **214,759 orders/sec**, **0** invariant violations.

---

## Repository Structure

```text
yubi-challenge-3/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── lob.py
│   ├── toxicity.py
│   ├── agent.py
│   ├── adversaries.py
│   ├── simulator.py
│   ├── metrics.py
│   └── main.py
└── tests/
    ├── test_lob.py
    ├── test_invariants.py
    └── test_adversarial.py
```
