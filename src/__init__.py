"""
Quant Intraday Robust Pipeline
==============================

A production-style quantitative research repository for intraday trading strategies
with robust execution modeling, proper cross-validation, and defensible backtesting.

Key modules:
- config: Global configuration and paths
- data_io: OHLCV data loading and panel construction
- features: Technical indicators and feature engineering
- factors: Factor construction (market, sector, momentum, etc.)
- cv: Purged and embargoed walk-forward cross-validation
- execution: Next-bar execution engine with cost modeling
- backtest: Performance metrics and equity curve utilities
- regression: Factor regression analysis
- selection: Strategy selection via WFCV
- portfolio: MVO, HRP, and rolling portfolio construction
- reporting: LaTeX tables and visualization

Defensibility Upgrades:
1. Next-bar open execution (no same-bar lookahead)
2. Purged + embargoed CV (no horizon leakage)
3. Cost stress-testing grid
4. Non-overlapping trades
5. Turnover metrics
"""

from . import config
from . import data_io
from . import features
from . import factors
from . import cv
from . import execution
from . import backtest
from . import regression
from . import selection
from . import portfolio
from . import reporting

__version__ = "1.0.0"
__all__ = [
    "config",
    "data_io", 
    "features",
    "factors",
    "cv",
    "execution",
    "backtest",
    "regression",
    "selection",
    "portfolio",
    "reporting",
]

