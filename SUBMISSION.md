**Submission Header:** Problem 3 - Adversarial Market-Making Agent
**Candidate Name:** Venkat Sai Toshith Aleti
**Institution & Roll Identifier:** VIT-AP University | 23BCE8216
**GitHub Repository Link:** https://github.com/toshith292005/yubi-challenge-3
**Target Commit Hash:** Frozen at HEAD (see submission form)

## 1. Problem Definition
Automated market makers capture bid-ask spread by supplying continuous two-sided liquidity, but suffer adverse selection when informed traders pick off stale quotes ahead of fundamental jumps and spoofers distort order-book signals. We engineer a causal, sub-30us (p95) quoting agent inside a deterministic price-time Limit Order Book (LOB) that adapts spreads, applies non-linear inventory skew, detects toxic flow in real time, and enforces hard risk invariants across adversarial regimes.

## 2. Solution Approach with Use Case
A single command (`docker build -t yubi-mm-agent . && docker run --rm yubi-mm-agent` or `make run`) executes: (1) `pytest` + `hypothesis` invariant verification, (2) a 20,000-tick Numba vs. Pure-Python latency micro-benchmark, and (3) a multi-regime tournament pitting `AdaptiveMarketMaker` head-to-head against a fixed-spread `NaiveMarketMaker` across Noise, Informed, and Predatory Spoofer agents.

**Key Trade-Off:** Rather than deep reinforcement learning (prone to regime overfitting and unpredictable latency), we pair Avellaneda-Stoikov stochastic control with deterministic microstructure detectors—preserving analytical explainability for live defense and sub-30us p95 quote latency.

## 3. User Interface Design
The CLI (`src/main.py`) outputs a structured scorecard per regime (`NORMAL`, `FLASH_CRASH`, `HIGH_TOXICITY`) reporting PnL, Session Sharpe, Sortino, Max Drawdown, Inventory Utilization, Fill Ratio, 5-Tick Markout, and Kill-Switch status, plus microstructure telemetry and microsecond latency percentiles.

## 4. System Architecture & Technical Approach
* **Quoting Formulation:** From VPIN-confirmed microprice anchor $s_{\text{adj}}$, non-linear effective inventory $q_{\text{eff}} = q(1 + \alpha u^2 + \beta u^4/(1 - u_{\text{cap}}^2))$ ($u = q/Q_{\max}$), and horizon variance $\sigma^2 = (\sigma_{\text{tick}}\sqrt{H})^2$, we compute reservation price $r = s_{\text{adj}} - q_{\text{eff}}\gamma\sigma^2\tau$ and spread $\Delta = [\gamma\sigma^2\tau + \frac{2}{\gamma}\ln(1+\frac{\gamma}{\kappa})]\cdot\text{tox\_mult}$. Elevated toxicity widens the exposed side asymmetrically and pulls it (`qty=0`) past threshold `0.42`.
* **Data Structures & Runtime:** `LimitOrderBook` (`src/lob.py`) uses integer `int64` tick keys, `deque` FIFO queues with $O(1)$ lazy cancellation, and ascending/negated tick arrays (`_bid_ticks[-1]`, `-_neg_ask_ticks[-1]`) for $O(1)$ BBO reads. `ToxicityEstimator` (`src/toxicity.py`) packs rolling volatility, Cont-Kukanov-Stoikov OFI, 12-bucket VPIN, and microprice divergence into flat `float64` NumPy ring buffers compiled with `@nb.njit(cache=True)`.

## 5. Invariants, Concurrency & Edge Conditions
Hard invariants enforced by `Quote.__post_init__`, `LimitOrderBook.assert_invariants()`, and pre-trade guards:
1. **Non-Crossing:** `0 < bid_price < ask_price`, `ask - bid >= 2*tick_size`, and `post_only=True`.
2. **Inventory Cap:** Cancelling prior quotes before posting `bid_qty <= Q_max - q` and `ask_qty <= Q_max + q` algebraically enforces $|q| \le Q_{\max}$ even under simultaneous fills.
3. **Conservation & STP:** `submitted == 2*matched + cancelled + rejected + resting`; self-crosses cancel resting orders.
4. **Kill-Switch & NaN Safety:** Equity drawdown $\ge \$300$ permanently halts quoting and purges resting orders; `NaN`/`Inf` inputs fail safe cleanly.

Verified by `tests/test_lob.py`, 200-example Hypothesis fuzzing (`tests/test_invariants.py`), and out-of-sample adversarial suites (`tests/test_adversarial.py`).

## 6. Empirical Benchmarks & Performance Metrics
**Container Environment:** Docker `python:3.12.8-slim`, `numpy==2.5.5`, `numba==0.68.1`, `pytest==9.2.0`, `hypothesis==6.170.28`. Cold image build: `41.96s`; full container run (`16/16` tests + benchmark + tournament): `14.27s` (`56.23s` total, well under 3 minutes). Tournament: 3 seeds (`42, 59, 76`), `2,500` ticks/regime, `$10,000` capital, `Q_max=40`, `max_drawdown=$300`. Session Sharpe/Sortino scale tick returns by $\sqrt{N}$.

* **NORMAL:** Adaptive `+$21.00` (`Sharpe +4.78`, `Sortino +6.30`, `MaxDD $3.42`, `Mkout +0.0049`) vs. Naive `-$14.29` (`Sharpe -1.71`, `MaxDD $21.80`, `Mkout -0.0025`).
* **FLASH_CRASH (-9.5%):** Adaptive `-$26.09`, `MaxDD $35.69` (**94.0% DD reduction**) vs. Naive `-$594.39`, `MaxDD $598.12`.
* **HIGH_TOXICITY:** Adaptive `-$44.86`, `MaxDD $45.96` (**86.3% DD reduction**), `526.3` pulls vs. Naive `-$334.12`, `MaxDD $335.36`.
* **Container Latency (20k ticks):** Numba kernel `3.95 us/tick` vs. Pure Python `27.18 us/tick` (**6.89x speedup**; `112.84 ms` cached compile); E2E quote `p50=16.40 us`, `p95=28.40 us`, `p99=59.90 us` (`53,965 ticks/sec`); LOB `214,759 orders/sec`; `0` violations.

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Offs:** `int64` tick quantization trades sub-cent fractional pricing for exact hashing and volume conservation. Fixed circular NumPy ring buffers trade runtime window resizing for zero-allocation determinism.
* **10x Scale Bottlenecks & Remediation:** At ~2M+ orders/sec, CPython `Order`/`Trade` allocations and `bisect.insort` limit throughput. Remediation: migrate matching to a Cython/Rust slab allocator with a direct price-indexed ring array (`O(1)` tick-offset lookup).

## 8. AI Assistance Audit Log
**Tools Used:** Antigravity Agentic AI (`Gemini 4 Hydrogen`) for modular scaffolding, Numba kernel structuring, and Hypothesis tests.

**Diagnosed Bug & Fix:** Initial AI-generated VPIN sizing (`40x20 = 800` lots vs. ~7 lots/tick market flow) caused ~115 ticks of lag in `signed_vpin`, pulling the wrong side (`ask` instead of `bid`) during `HIGH_TOXICITY` jump reversals. Furthermore, an AI-suggested bilateral halt at `toxicity >= 0.62` worsened `FLASH_CRASH` PnL (`-$30.27` vs. `-$26.09`) by forfeiting safe-side spread capture. We recalibrated VPIN to `28x12` lots, shifted directional weight to fast EWMA OFI (`0.52`), and restricted pulling strictly to the toxic side.
