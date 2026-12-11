# OptionLab

**ML-assisted quantitative options strategy discovery, pricing, and risk-analytics platform for Indian index derivatives (NIFTY & BANKNIFTY).**

OptionLab treats options strategy selection as an exact statistical decision problem rather than a heuristic checklist. It forecasts future realized volatility out-of-sample, extracts expiry-specific implied forwards and implied volatilities from NSE UDiFF option chains, integrates exact multi-leg expiry payoff distributions without Monte Carlo noise, and deducts full post-Budget 2026 Indian statutory transaction costs before ranking or sizing trades.

---

## Key Capabilities

* **Purged Walk-Forward Volatility Forecasting:** Expanding-window benchmark suite with a strict 5-trading-day purge gap combining HAR-RV + option-chain surface features (`Ridge`, `HistGradientBoosting`, `Random Forest`, custom QLIKE-loss `XGBoost`, and a from-scratch `GJR-GARCH(1,1)` model with Student-$t$ innovations).
* **Exact Pricing & Payoff Integration:** Put-call parity implied forwards ($F_T = K + e^{rT}(C - P)$), Black-76 ATM IV inversion, additive-variance horizon blending, skew-preserving volatility scaling, closed-form truncated lognormal expected P&L & POP, and 24-node piecewise Gauss-Legendre quadrature for cancellation-free P&L standard deviation.
* **Market-Microstructure Guardrails:** Filters out stale deep-ITM EOD Bhavcopy prints via OTM/ATM execution rules, discounted intrinsic-value floors, and adjacent-leg IV continuity checks.
* **Indian Derivatives Cost Engine:** Models post-April 2026 NSE statutory charges (discount brokerage, STT on sell & ITM exercise, NSE exchange transaction fees, SEBI fees, stamp duty, 18% GST) plus 25 bps bid-ask slippage.
* **Interactive Strategy Studio (Streamlit):** Explore capital- and risk-sized strategies, filter by minimum Reward:Risk, minimum POP, and max lots, inspect net expiry payoff curves, and view walk-forward volatility history.
* **Out-of-Sample Validation & Genetic Discovery:** End-to-end historical expiry settlement validator and evolutionary rule discovery (`StrategyGenome`).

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

## Installation

### 1. Clone the repository
```bash
git clone [https://github.com/akshanshj-2112/OptionLab.git](https://github.com/akshanshj-2112/OptionLab.git)
cd OptionLab
```

### 2. Create a virtual environment and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 3. Verify installation
```bash
pytest -q
```

---

## Data Pipeline Setup

Raw and processed market CSVs are excluded from version control. To build the local dataset from official NSE UDiFF F&O Bhavcopies:

```bash
# 1. Download NSE UDiFF F&O Bhavcopies
python scripts/download_bhavcopies.py

# 2. Transform raw ZIPs into the unified historical option-chain CSV
python scripts/transform_bhavcopy_all.py

# 3. (Optional) Audit option-chain integrity
python scripts/audit_historical_options.py

# 4. Build leakage-free HAR-RV & IV-surface feature dataset
python scripts/build_enriched_volatility_dataset.py

# 5. Generate purged walk-forward 5-day volatility forecasts
python scripts/run_walk_forward_volatility_models.py
```

---

## Usage

### Launch the Streamlit Strategy Studio
```bash
streamlit run app/streamlit_app.py
```
Open `http://localhost:8501` to configure underlying (`NIFTY` / `BANKNIFTY`), trade date, capital, max risk %, soft risk tolerance, max lots, minimum Reward:Risk, and minimum POP.

### Run the Live CLI Recommender
```bash
python scripts/run_strategy_recommender.py \
  --underlying NIFTY \
  --capital 250000 \
  --risk 0.05 \
  --view auto
```

### Run Out-of-Sample Historical Validation
```bash
python scripts/validate_recommender_oos.py \
  --underlying NIFTY \
  --capital 100000 \
  --risk 0.02 \
  --view auto \
  --step-days 5
```

### Run Adaptive Volatility Backtest (Straddles & Iron Butterflies)
```bash
python scripts/run_volatility_backtest.py
```

---

## Out-of-Sample Validation Snapshot (NIFTY)

Evaluated strictly out-of-sample across **67 settled trades** (`2025-08-26` to `2026-12-03`, ₹1,00,000 capital, 2.0% risk budget, net of NSE statutory fees and slippage):

| Metric | Out-of-Sample Result |
| :--- | :--- |
| **Predicted POP vs. Realized Win Rate** | `45.4%` vs. `46.3%` (`+0.9%` diff) |
| **Predicted E[P&L] vs. Realized Avg P&L** | `₹+487` vs. `₹+498` per trade |
| **Total Net Realized P&L** | `₹+33,388` (`+33.39%` on capital) |
| **Time-Series Sharpe / Max Drawdown** | `+1.22` / `₹-13,873` (`-13.87%`) |
| **Max Consecutive Losses** | `4` |

---

## Current Scope & Limitations

* **Supported Strategies:** Defined-risk vertical spreads (`BULL_CALL`, `BEAR_CALL`, `BULL_PUT`, `BEAR_PUT`), Long ATM Straddles, and Short ATM Iron Butterflies.
* **Market Data Basis:** Uses official NSE UDiFF EOD Bhavcopy daily closes plus a 25 bps slippage model rather than live intraday bid/ask order-book feeds.
* **Single-Position Sizing:** Sizes each trade independently against the configured per-trade risk budget rather than modeling multi-position portfolio margin (SPAN + exposure).

---

## Disclaimer

OptionLab is a quantitative research and educational platform. Historical EOD Bhavcopy closes and backtest simulations do not guarantee future performance and do not constitute financial or investment advice.