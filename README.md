# OptionLab

**An ML-assisted quantitative options strategy discovery, pricing, and risk-analytics platform for Indian index derivatives (NIFTY & BANKNIFTY).**

OptionLab formulates options strategy selection as an exact statistical decision problem rather than a heuristic rulebook. It forecasts future realized volatility out-of-sample using a purged walk-forward ML and econometric suite, extracts market-implied parameters directly from NSE UDiFF option chains, integrates exact multi-leg expiry payoff distributions without Monte Carlo sampling noise, and deducts full post-Budget 2026 Indian statutory transaction costs before ranking or sizing any trade.

---

## System Architecture

```text
NSE UDiFF F&O Bhavcopy ZIPs
        │
        ▼  [Checksum Validation, Nominal vs. Actual Expiry Alignment, Liquidity Hygiene]
Cleaned EOD Option Chains (NIFTY & BANKNIFTY)
        │
        ├──► Pricing & IV Surface Engine (Black-Scholes, Black-76, Greeks, Bisection/Newton IV)
        │           │
        │           ▼  [Put-Call Parity Implied Forward + Expiry ATM IV + Skew/Term Features]
        └──► Purged Walk-Forward Volatility Suite
                    │  • HAR-RV-IV (Ridge)        • HistGradientBoosting
                    │  • XGBoost (QLIKE Loss)     • GJR-GARCH(1,1) Student-t (MLE)
                    │  • Random Forest            • Ensembles (HAR+HGB, HAR+GARCH+XGB)
                    ▼
        Strategy Synthesis & Exact Payoff Integration Engine
                    │  • Additive-Variance Horizon Blending & Skew-Preserving Vol Scaling
                    │  • Exact Truncated Lognormal E[PnL] & POP
                    │  • 24-Node Piecewise Gauss-Legendre Quadrature for Std[PnL]
                    │  • Itemized NSE Statutory Costs & 25 bps Slippage
                    ▼
        Streamlit Strategy Studio  |  CLI Recommender  |  OOS Validator  |  Genetic Discovery
```

---

## Quantitative Methodology & Mathematical Foundations

### 1. Expiry-Specific Implied Forward & Black-76 IV Inversion
Cash index spot prices and listed options diverge due to funding carry and dividend expectations. Rather than assuming a synthetic dividend yield, OptionLab extracts the market-implied forward $F_T$ per expiry directly from the three nearest liquid ATM call/put pairs via **put-call parity**:

$$F_T = \operatorname{median}_{i \in \text{ATM}_3}\Big(K_i + e^{rT}(C_i - P_i)\Big)$$

Using $F_T$, the engine inverts the European **Black-76 ATM straddle** price via Brent's root-finding algorithm (`scipy.optimize.brentq`) to recover the exact expiry-specific ATM implied volatility $\sigma_{\text{IV}}(T)$. For chain-wide analytics (`src/optionlab/pricing/`), OptionLab also implements independent Black-Scholes pricing, analytical Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$), bracketed bisection IV, and Vega-guarded Newton-Raphson IV with no-arbitrage price bound checks.

### 2. Additive-Variance Horizon Blending
The ML ensemble forecasts annualized volatility over a fixed $h = 5$ trading-day ($\approx 7$ calendar-day) horizon ($\sigma_{\text{ML}}$), while tradable weekly and monthly expiries span $T \in [3, 21]$ calendar days. Reusing a 5-day forecast unchanged on a 19-day expiry misstates total variance. Under independent variance increments, OptionLab blends total variance additively over $[0, T]$:

$$\sigma_{\text{eff}}(T) = \sqrt{w \cdot \sigma_{\text{ML}}^2 + (1 - w) \cdot \sigma_{\text{IV}}(T)^2}, \qquad w = \min\!\left(1,\, \frac{h}{T}\right)$$

Longer-dated expiries smoothly revert toward the market's own term-structure implied volatility for the unforecasted tail $(T - h)$.

### 3. Skew-Preserving Volatility Scaling
Equity index options exhibit persistent negative **volatility skew** (OTM puts trade at higher implied volatility than ATM options due to crash/gap risk). Evaluating an OTM put spread using a flat ATM forecast would falsely treat normal market skew as free alpha. OptionLab preserves local smile curvature by scaling each structure's observed mean leg implied volatility $\overline{\sigma}_{\text{legs}}$ by the ML-to-ATM ratio:

$$\sigma_{\text{eval}} = \overline{\sigma}_{\text{legs}} \cdot \frac{\sigma_{\text{eff}}(T)}{\sigma_{\text{IV}}(T)}$$

Expected edge is therefore attributable strictly to the volatility forecast relative to ATM IV, never to flat-vol skew distortion.

### 4. Exact Multi-Leg Payoff Distribution Integration
Instead of noisy Monte Carlo simulation, OptionLab partitions $(0, \infty)$ at the sorted leg strikes $K_1 < K_2 < \dots < K_m$ into $m + 1$ intervals $[L_j, U_j]$. On every interval, any multi-leg option payoff net of entry costs is strictly linear in terminal price $S_T$:

$$\Pi(S_T) = a_j + b_j S_T, \qquad S_T = F_T \exp\!\left(-\frac{1}{2}\sigma_{\text{eval}}^2 T + \sigma_{\text{eval}}\sqrt{T}\,Z\right), \quad Z \sim \mathcal{N}(0, 1)$$

* **Exact Expected P&L ($\mathbb{E}[\Pi]$) & Cost-Adjusted POP:** Computed in closed form via truncated lognormal zero-th and first moments ($M_{0,j} = \Phi(z_{U_j}) - \Phi(z_{L_j})$ and $M_{1,j} = F_T[\Phi(z_{U_j} - \sigma\sqrt{T}) - \Phi(z_{L_j} - \sigma\sqrt{T})]$) and exact linear breakeven roots $S^* = -a_j / b_j$.
* **Cancellation-Free Variance ($\text{Std}[\Pi]$):** Computing $\mathbb{E}[\Pi^2] - (\mathbb{E}[\Pi])^2$ suffers from catastrophic floating-point cancellation on tight spreads. OptionLab integrates $\mathbb{E}[(\Pi(S_T) - \mathbb{E}[\Pi])^2]$ directly in standard normal $z$-space using **24-node piecewise Gauss-Legendre quadrature** mapped onto each strike interval $[z_{L_j}, z_{U_j}]$.
* **Dynamic Volatility Bias Classification:** Portfolio net Vega is computed analytically under Black-76 across all legs to dynamically classify structures as `long_vol`, `short_vol`, or `vol_neutral`.

---

## Volatility Forecasting & Machine Learning Pipeline

### Feature Engineering (`src/optionlab/volatility/features.py`)
All features at date $t$ are strictly past-only and annualized by $\sqrt{252}$:
* **Price & Realized Volatility (HAR-RV):** 1-day log return, annualized absolute return, rolling realized volatility across 5d / 10d / 20d / 60d windows, 20-day downside semi-volatility ($\text{downside\_rv\_20d}$), RiskMetrics EWMA ($\lambda = 0.94$), short-to-medium vol ratio ($\text{rv\_5d} / \text{rv\_20d}$), and 5d / 20d price momentum.
* **Option-Chain IV Surface & Flow:** Near-ATM implied volatility (`atm_iv`), OTM put-call IV skew (`iv_skew`), term-structure slope (`iv_term_slope`), log put-call volume ratio (`log_pcr_volume`), implied-to-realized vol ratios (`iv_rv20_ratio`, `iv_rv5_ratio`), 5-day IV change, and 60-day IV rank.

### Econometric & ML Model Suite (`src/optionlab/volatility/`)
| Model | Family | Key Technical Details |
| :--- | :--- | :--- |
| **GJR-GARCH(1,1)-t** | Parametric Econometric | Built from scratch via `L-BFGS-B` MLE with asymmetric leverage term $\gamma \mathbb{I}(r_{t-1}<0)$ and Student-$t$ fat tails ($\nu > 2$). Supports forward variance filtering across test steps without parameter refitting. |
| **HAR-RV-IV (Ridge)** | Linear Regularized | Standardized `Ridge(alpha=10.0)` on multi-horizon RV, downside RV, and IV surface features. |
| **XGBoost (QLIKE)** | Gradient Boosting | Custom exact **QLIKE variance loss** objective trained in log-variance space $z = \ln(\hat{\sigma}^2)$. |
| **HistGradientBoosting** | Gradient Boosting | Regularized histogram GBDT (`max_depth=3`, `min_samples_leaf=15`, `l2_regularization=1.0`). |
| **Random Forest** | Bagged Trees | Depth-constrained ensemble (`n_estimators=200`, `max_depth=5`, `min_samples_leaf=8`). |
| **Ensembles** | Model Blending | `Ensemble (HAR+HGB)` (50/50) and `Ensemble (HAR+GARCH+XGB)` (40/20/40). |

### Custom QLIKE Loss Objective (`qlike_xgb.py`)
Standard MSE penalizes volatility under-forecasts and over-forecasts symmetrically, which understates short-option tail risk during volatility spikes. OptionLab evaluates models on **QLIKE (Quasi-Likelihood) variance loss** and trains `XGBoost` directly on its exact log-variance gradient and positive-definite Hessian ($y = \sigma^2$, $z = \ln\hat{\sigma}^2$):

$$\mathcal{L}_{\text{QLIKE}}(y, z) = y e^{-z} + z - \ln(y) - 1, \qquad \frac{\partial \mathcal{L}}{\partial z} = 1 - y e^{-z}, \qquad \frac{\partial^2 \mathcal{L}}{\partial z^2} = y e^{-z} > 0$$

### Purged Expanding-Window Walk-Forward Protocol (`models.py`)
Because a 5-day future realized volatility target at index $t$ uses returns from $t+1$ through $t+5$, naive chronological splits leak future labels across the boundary. OptionLab enforces a **5-trading-day purge gap** (`train_end_exclusive = block_start - horizon_days + 1`) at every expanding step (`min_train_rows = 120`, `step_size = 5`).

---

## Market-Microstructure Guardrails & Indian Cost Model

### EOD Bhavcopy Hygiene
Raw EOD option chains contain stale deep-ITM prints and holiday-shifted expiries that create artificial arbitrage in naive backtests. OptionLab enforces:
1. **OTM/ATM Execution Rule:** Vertical spreads are restricted to the OTM/ATM side of the chain ($\text{CE strikes} \ge F_T - \text{step}$, $\text{PE strikes} \le F_T + \text{step}$), eliminating stale deep-ITM prints and cutting turnover fees while preserving synthetic payoff equivalence via put-call parity.
2. **Discounted Intrinsic Floor & Black-76 IV Inversion:** Every leg must close strictly above discounted intrinsic value and invert to a valid positive Black-76 IV.
3. **Adjacent-Leg IV Continuity Check:** Same-type vertical spreads whose inverted leg IVs jump by more than $2.5$ vol points per $100$ index points are rejected as asynchronous EOD close artifacts.
4. **Tail-Risk & Sizing Controls:** Configurable minimum Reward-to-Risk floor (`min_reward_to_risk`), minimum Probability of Profit (`min_pop`), maximum lot cap (`max_lots`), soft risk budget tolerance, and ranking by **Annualized Expected Return on Max Loss** rather than Gaussian Sharpe.

### Indian Derivatives Cost Model (`src/optionlab/backtesting/costs.py`)
All expected P&L calculations and historical backtests deduct itemized post-April 1, 2026 Indian statutory charges plus execution slippage:

| Cost Component | Rate / Formula | Applied On |
| :--- | :--- | :--- |
| **Discount Brokerage** | ₹20 per executed order (per leg) | Buy & Sell legs |
| **Securities Transaction Tax (STT)** | `0.15%` of option premium | Sell legs |
| **ITM Exercise STT** | `0.15%` of intrinsic value | Long ITM options held to expiry |
| **NSE Exchange Transaction Fee** | `0.03553%` of turnover | Buy & Sell legs |
| **SEBI Turnover Fee** | `0.0001%` (`₹10 / crore`) | Buy & Sell legs |
| **Stamp Duty** | `0.003%` of buy turnover | Buy legs only |
| **GST** | `18%` | Brokerage + Exchange Fee + SEBI Fee |
| **Bid-Ask Slippage** | `25 bps` (`0.25%`) of premium | Every leg |

---

## Out-of-Sample Empirical Validation (NIFTY)

Evaluated strictly out-of-sample via `scripts/validate_recommender_oos.py` across **67 settled trades** (`2025-08-26` to `2026-12-03`, ₹1,00,000 capital, 2.0% risk budget per trade, 5-day rebalance spacing, settled at real historical NSE expiry prices net of all costs):

| Metric | Out-of-Sample Result |
| :--- | :--- |
| **Settled OOS Trades** | `67` (`bear_put: 33, bear_call: 21, bull_call: 9, bull_put: 4`) |
| **Predicted POP vs. Realized Win Rate** | `45.4%` vs. **`46.3%`** (`+0.9%` diff) |
| **Predicted E[P&L] vs. Realized Avg P&L** | `₹+487` vs. **`₹+498`** per trade |
| **Total Net Realized P&L** | **`₹+33,388` (`+33.39%` on capital)** |
| **Time-Series Sharpe / Max Drawdown** | **`+1.22`** / `₹-13,873` (`-13.87%`) |
| **Avg Win / Avg Loss** | `₹+3,336` / `₹-1,946` |
| **Median / P05 / Expected Shortfall (5%)** | `₹-1,297` / `₹-2,460` / `₹-2,662` |
| **Max Consecutive Losses** | `4` |

---

## Evolutionary Rule Discovery & Volatility Backtesting

* **Genetic Strategy Discovery (`src/optionlab/optimisation/genetic_discovery.py`):** Searches over repeatable defined-risk vertical-spread entry rules (`StrategyGenome` controlling spread type, DTE bounds, moneyness target, spread width, liquidity floor, max loss per lot, and ML volatility-regime ratio bands) using tournament selection, uniform crossover, per-gene mutation, elitism, and purged chronological 60/20/20 splits.
* **Adaptive Volatility Backtester (`src/optionlab/backtesting/straddle_backtest.py`):** Simulates non-overlapping trades entering long ATM straddles when `Forecast / ATM IV >= 1.10` and short ATM iron butterflies when `Forecast / ATM IV <= 0.85`, evaluated with expiry-ordered drawdown, profit factor, trade Sharpe, and Sortino ratios.

---

## Project Structure

```text
OptionLab/
├── app/
│   └── streamlit_app.py              # Interactive Streamlit Strategy Studio
├── data/
│   ├── logs/                         # Bhavcopy download audit logs
│   ├── raw/                          # Downloaded NSE UDiFF ZIP archives (gitignored)
│   └── processed/                    # Cleaned chains, features & forecasts (gitignored)
├── docs/
│   └── research_log.md               # Research notes and audit history
├── scripts/
│   ├── download_bhavcopies.py        # Checksum-verified NSE UDiFF F&O downloader
│   ├── transform_bhavcopy_all.py     # Raw ZIP -> standardized option-chain CSV
│   ├── audit_historical_options.py   # Data integrity & duplicate-key audit
│   ├── build_enriched_volatility_dataset.py
│   ├── run_walk_forward_volatility_models.py
│   ├── run_volatility_backtest.py    # Adaptive straddle / iron butterfly backtest
│   ├── run_strategy_recommender.py   # Live CLI strategy recommender
│   ├── validate_recommender_oos.py   # Historical OOS settlement validator
│   └── run_ml_genetic_discovery.py   # ML-guided genetic strategy discovery
├── src/optionlab/
│   ├── pricing/                      # Black-Scholes, Greeks, IV solvers, chain analyzer
│   ├── volatility/                   # HAR-RV features, GJR-GARCH, QLIKE-XGB, walk-forward
│   ├── strategies/                   # Vertical spreads, candidate generator, recommender
│   ├── backtesting/                  # NSE cost model, straddle engine, metrics
│   └── optimisation/                 # Evolutionary strategy rule search
└── tests/                            # Pytest unit & math-verification suite
```

---

## Installation & Quick Start

### 1. Clone and install
```bash
git clone [https://github.com/akshanshj-2112/OptionLab.git](https://github.com/akshanshj-2112/OptionLab.git)
cd OptionLab
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest -q
```

### 2. Build local NSE dataset
Raw and processed market CSVs are excluded from version control. Generate them from official NSE UDiFF F&O Bhavcopies:
```bash
python scripts/download_bhavcopies.py
python scripts/transform_bhavcopy_all.py
python scripts/build_enriched_volatility_dataset.py
python scripts/run_walk_forward_volatility_models.py
```

### 3. Run the Dashboard or CLI Tools
```bash
# Launch interactive Streamlit Strategy Studio (http://localhost:8501)
streamlit run app/streamlit_app.py

# Run live CLI strategy recommender
python scripts/run_strategy_recommender.py --underlying NIFTY --capital 250000 --risk 0.05 --view auto

# Run out-of-sample historical settlement validation
python scripts/validate_recommender_oos.py --underlying NIFTY --capital 100000 --risk 0.02 --view auto --step-days 5

# Run adaptive straddle / iron butterfly backtest
python scripts/run_volatility_backtest.py
```

---

## Current Scope & Limitations

* **Supported Strategies:** Defined-risk vertical spreads (`BULL_CALL`, `BEAR_CALL`, `BULL_PUT`, `BEAR_PUT`), Long ATM Straddles, and Short ATM Iron Butterflies.
* **Market Data Basis:** Uses official NSE UDiFF EOD Bhavcopy daily closes plus a 25 bps slippage model rather than live intraday bid/ask order-book feeds.
* **Single-Position Sizing:** Sizes each trade independently against the configured per-trade risk budget rather than modeling multi-position portfolio margin (SPAN + exposure).

---

## Disclaimer

OptionLab is a quantitative research and educational platform. Historical EOD Bhavcopy closes and backtest simulations do not guarantee future performance and do not constitute financial or investment advice.