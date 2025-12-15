# Quant Intraday Robust Pipeline

A production-style quantitative research repository for intraday trading strategies with robust execution modeling, proper cross-validation, and defensible backtesting.

## Defensibility Upgrades

This repository implements several critical improvements over naive backtesting approaches:

### 1. Next-Bar Open Execution

**Problem**: Traditional backtests assume you can enter at the same close price where the signal is generated. This is impossible in practice—you only see the close after the bar ends.

**Solution**: 
- If a signal is generated at bar t, we enter at OPEN(t+1)
- Exit at OPEN(t+h) for holding horizon h
- Trade returns are computed from actual executable prices

**Why It Matters**: Same-bar execution inflates returns by allowing trades at prices that weren't available when the decision was made. Our approach eliminates this lookahead bias.

### 2. Purged + Embargoed Walk-Forward CV

**Problem**: Labels are forward returns: `y[t] = log(close[t+h]/close[t])`. Standard CV allows label information to leak across fold boundaries.

**Solution**:
- **Purge**: Remove the last `h` bars from each training set (the label "sees" future prices)
- **Embargo**: Skip the first `h` bars of validation (features may be contaminated)

```
|-------- TRAIN --------|-- PURGE --|-- EMBARGO --|---- VAL ----|
```

**Why It Matters**: Without purge/embargo, validation performance is overstated because training data contains information about the validation period through overlapping labels.

### 3. Cost Stress-Testing

**Problem**: Zero-cost backtests are unrealistic. Real trading incurs spreads, slippage, and commissions.

**Solution**:
- Default 10 bps round-trip cost for all strategies
- Stress-test grid: [0, 2, 5, 10, 20, 50] bps
- Report Sharpe sensitivity to costs

**Why It Matters**: Many strategies that look profitable at zero cost become unprofitable at realistic cost levels. We identify strategies with true edge that survives costs.

### 4. Non-Overlapping Trades

**Problem**: Overlapping trades artificially inflate trade counts and smooth returns.

**Solution**: If we enter at bar i with horizon h, the next trade can only be at bar i+h.

**Why It Matters**: Each trade represents a discrete capital allocation. Overlapping trades would require more than 100% capital utilization.

### 5. Turnover Metrics

**Problem**: High-turnover strategies face higher real-world costs and capacity constraints.

**Solution**:
- Track trades per day for each strategy
- Include turnover in selection criteria
- Report trade frequency in results

**Why It Matters**: A strategy trading 50x/day at 5 bps/trade faces 250 bps/day in costs. Understanding turnover is essential for realistic capacity estimates.

## Repository Structure

```
portfolio_xgb_paper/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── main.py                  # Original pipeline (legacy reference)
│
├── src/                     # Source modules
│   ├── __init__.py
│   ├── config.py            # Configuration and paths
│   ├── data_io.py           # OHLCV loading and panel building
│   ├── features.py          # Technical indicators and features
│   ├── factors.py           # Factor construction
│   ├── cv.py                # Purged+embargoed walk-forward CV
│   ├── execution.py         # Next-bar execution engine
│   ├── backtest.py          # Performance metrics
│   ├── regression.py        # Factor regression
│   ├── selection.py         # Strategy selection pipeline
│   ├── portfolio.py         # MVO, HRP, rolling rebalance
│   └── reporting.py         # LaTeX tables and plots
│
├── notebooks/               # Step-by-step pipeline
│   ├── 01_build_panels.ipynb
│   ├── 02_features_factors.ipynb
│   ├── 03_wfcv_selection.ipynb
│   ├── 04_cost_stress_tests.ipynb
│   ├── 05_portfolios.ipynb
│   └── 06_figures_tables_for_paper.ipynb
│
├── data/                    # Data directory (not committed)
│   ├── raw/                 # Original CSV files
│   ├── intermediate/        # Processed panels and factors
│   └── features/            # Feature matrices per ticker
│
├── artifacts/               # Model artifacts (not committed)
│   ├── factors/
│   ├── strategies/          # Selection results
│   └── portfolios/          # Portfolio weights
│
└── reports/                 # Output reports
    ├── figures/
    ├── tables/
    └── latex/
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Place Data

Put your OHLCV CSV files in the `data/` directory with naming convention `{TICKER}_15m_prices.csv`.

Each CSV should have columns:
- `datetime` or `timestamp`: Datetime column
- `{ticker}_open`, `{ticker}_high`, `{ticker}_low`, `{ticker}_close`
- `{ticker}_volume` (optional)

### 3. Run Notebooks in Order

```bash
cd notebooks
jupyter lab
```

Run notebooks 01 through 06 in sequence.

### 4. Or Use the Python API

```python
from src import data_io, features, factors, selection, portfolio

# Prepare data
data = data_io.prepare_data_pipeline(save=True)

# Build factors
factor_15m, factor_1D = factors.build_factor_df(
    data['close_df'], data['ret1_df'], data['dvol_df']
)

# Run selection with all defensibility upgrades
strategies, fold_results = selection.run_strategy_selection(
    loaded=data['loaded'],
    open_df=data['open_df'],
    factor_1D=factor_1D,
    global_start=data['global_start'],
    global_end=data['global_end'],
    rt_cost_bps=10  # 10 bps round-trip cost
)
```

## Key Configuration

All parameters are centralized in `src/config.py`:

```python
# Cost modeling
DEFAULT_RT_COST_BPS = 10      # Default round-trip cost
COST_GRID_BPS = [0, 2, 5, 10, 20, 50]  # Stress-test grid

# CV parameters
N_FOLDS = 6                   # Walk-forward folds
TRAIN_YEARS = 1               # Training window
VAL_MONTHS = 6                # Validation window

# Gating thresholds
MIN_VAL_SHARPE = 1.8          # Minimum validation Sharpe
MAX_MKT_BETA = 1.5            # Maximum market beta
MAX_FACTOR_R2 = 0.95          # Maximum factor explanation

# Portfolio construction
MAX_TICKERS = 20              # Maximum tickers in portfolio
MAX_STRATS_PER_TICKER = 10    # Max strategies per ticker
```

## Artifacts

The pipeline saves intermediate results for reproducibility:

| File | Description |
|------|-------------|
| `data/intermediate/close_df.parquet` | Close price panel |
| `data/intermediate/open_df.parquet` | Open price panel |
| `data/intermediate/factor_*.parquet` | Factor returns |
| `data/features/X_{TICKER}.parquet` | Feature matrices |
| `artifacts/strategies/fold_results.parquet` | All CV fold results |
| `artifacts/strategies/selected_strategies.json` | Final selected strategies |
| `artifacts/portfolios/weights_*.parquet` | Portfolio weights |

## Technical Details

### Execution Engine

The `src/execution.py` module implements:

```python
# Core function: compute trade return with next-bar execution
def trade_logret_next_open(open_prices, entry_index, h, side, rt_cost_bps):
    """
    Entry at OPEN(t+1), exit at OPEN(t+1+h)
    Cost applied as round-trip basis points
    """
    entry_bar = entry_index + 1
    exit_bar = entry_bar + h
    
    entry_price = open_prices.iloc[entry_bar]
    exit_price = open_prices.iloc[exit_bar]
    
    gross_logret = side * np.log(exit_price / entry_price)
    net_logret = apply_cost(gross_logret, rt_cost_bps)
    
    return net_logret
```

### Purged Walk-Forward CV

The `src/cv.py` module implements:

```python
def make_purged_walk_forward_folds(index, start_ts, n_folds, 
                                    train_years, val_months,
                                    purge_bars, embargo_bars):
    """
    Create folds with leakage prevention.
    
    For horizon h:
    - Set purge_bars = h (remove label lookahead)
    - Set embargo_bars = h (prevent feature contamination)
    """
```

## Citation

If you use this code in research, please cite:

```bibtex
@software{quant_intraday_robust,
  title = {Quant Intraday Robust Pipeline},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/portfolio_xgb_paper}
}
```

## License

MIT License - see LICENSE file for details.

