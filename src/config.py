"""
Configuration Module
====================

Centralized configuration for the quant pipeline. All paths, constants, and 
hyperparameters are defined here for reproducibility and easy modification.

DEFENSIBILITY NOTE:
------------------
- All data paths are relative to the project root
- Cost parameters are explicit and configurable for stress testing
- Thresholds are documented with rationale
"""

import os
from pathlib import Path

# =============================================================================
# PROJECT PATHS
# =============================================================================
# Project root is the parent of this src/ directory
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERMEDIATE_DIR = DATA_DIR / "intermediate"
FEATURES_DIR = DATA_DIR / "features"

# Artifact directories  
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FACTORS_DIR = ARTIFACTS_DIR / "factors"
STRATEGIES_DIR = ARTIFACTS_DIR / "strategies"
PORTFOLIOS_DIR = ARTIFACTS_DIR / "portfolios"

# Report directories
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
LATEX_DIR = REPORTS_DIR / "latex"

# Ensure directories exist
for d in [RAW_DATA_DIR, INTERMEDIATE_DIR, FEATURES_DIR, 
          FACTORS_DIR, STRATEGIES_DIR, PORTFOLIOS_DIR,
          FIGURES_DIR, TABLES_DIR, LATEX_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# TICKER DATA PATHS
# =============================================================================
# Map ticker symbols to their CSV files
# These paths assume data files are in data/ directory with naming convention {TICKER}_15m_prices.csv
def build_data_paths(data_dir: Path = DATA_DIR) -> dict:
    """
    Build ticker -> path mapping from available CSV files in data directory.
    
    Returns:
        dict: Mapping of ticker symbol to file path
    """
    paths = {}
    for f in data_dir.glob("*_15m_prices.csv"):
        ticker = f.stem.replace("_15m_prices", "")
        paths[ticker] = str(f)
    return paths

DATA_PATHS = build_data_paths()

# =============================================================================
# GLOBAL DATE RANGE
# =============================================================================
GLOBAL_START_STR = '2015-11-01'
GLOBAL_END_STR = '2025-11-17'

# =============================================================================
# TIME CONSTANTS
# =============================================================================
# 15-minute bars during Regular Trading Hours (RTH)
BARS_PER_DAY = 26  # 9:30 AM - 4:00 PM = 6.5 hours = 26 x 15min bars
TRADING_DAYS_Y = 252  # Trading days per year
BARS_PER_YEAR = BARS_PER_DAY * TRADING_DAYS_Y  # ~6,552 bars/year

# =============================================================================
# TRADING COSTS - DEFENSIBILITY CRITICAL
# =============================================================================
# Default round-trip cost in basis points
# NOTE: Old implementation used IN_BPS=0, OUT_BPS=0 which is unrealistic
# New default is 10 bps round-trip (~5 bps each way) for liquid large-caps
DEFAULT_RT_COST_BPS = 10

# Cost stress-test grid for robustness analysis
COST_GRID_BPS = [0, 2, 5, 10, 20, 50]

# Legacy cost parameters (deprecated, kept for compatibility)
IN_BPS = 0   # Entry cost (bps) - DEPRECATED
OUT_BPS = 0  # Exit cost (bps) - DEPRECATED

# =============================================================================
# SESSION WINDOWS
# =============================================================================
# Time windows for strategy training/evaluation
SESSION_WINDOWS = {
    'RTH_full': ('09:30', '16:00'),   # Full regular trading hours
    'PM_only': ('12:00', '16:00'),    # Afternoon only
    'AM_only': ('09:30', '12:00'),    # Morning only
    'Late_open': ('10:30', '16:00'),  # Avoid opening volatility
}

# =============================================================================
# HORIZON CONFIGURATIONS
# =============================================================================
# Holding periods in 15-minute bars
HORIZON_CONFIGS = {
    '15m': {
        'label': '15m_base',
        'h_list': [1, 2, 3, 4, 6, 8, 16, 24, 48, 96],  
        # 15m, 30m, 45m, 1h, 1.5h, 2h, 4h, 6h, 2-day, 4-day
    },
}

# =============================================================================
# MODEL GATING THRESHOLDS - STRATEGY SELECTION
# =============================================================================
# Minimum validation Sharpe ratio to consider a strategy
MIN_VAL_SHARPE = 1.8  # Same as main.py

# Maximum absolute beta to market factor (for market-neutrality)
MAX_MKT_BETA = 1.5  # Same as main.py

# Minimum alpha t-statistic (statistical significance)
MIN_ALPHA_T = 0.5  # Same as main.py

# Maximum factor R² (avoid strategies fully explained by factors)
MAX_FACTOR_R2 = 0.95  # Same as main.py

# =============================================================================
# EQUITY TREND FILTERS
# =============================================================================
# Minimum R² for equity curve linear trend (train and validation)
MIN_TREND_R2_TRAIN = 0.20  # Same as main.py
MIN_TREND_R2_VAL = 0.20  # Same as main.py

# Minimum fraction of folds where trend passes (recency-weighted)
MIN_TREND_PASS_RATE = 0.50  # Same as main.py

# =============================================================================
# MODEL PARAMETERS
# =============================================================================
MODEL_TYPES = ['xgb']  # Available: 'xgb', 'logit', 'linear'

# Numerical stability
EPS_COEF = 1e-6

# Decision thresholds for regression-based strategies
REG_BAND = 5e-4  # > +REG_BAND → long, < -REG_BAND → short, else flat

# Decision thresholds for logistic regression
PROBA_BAND = 0.05  # > 0.5+band → long, < 0.5-band → short, else flat

# =============================================================================
# WALK-FORWARD CV PARAMETERS - DEFENSIBILITY CRITICAL
# =============================================================================
# Number of folds for walk-forward cross-validation
N_FOLDS = 6

# Training window length (years)
TRAIN_YEARS = 1

# Validation window length (months)
VAL_MONTHS = 6

# =============================================================================
# PURGE AND EMBARGO - LEAKAGE PREVENTION
# =============================================================================
# For labels that are h-bar forward returns:
# - PURGE: Remove last h bars of training set (label lookahead prevention)
# - EMBARGO: Skip first h bars of validation (feature-label contamination)
#
# Default is to set purge_bars = embargo_bars = horizon h
# This is applied per-fold in cv.make_purged_walk_forward_folds()

# =============================================================================
# PORTFOLIO CONSTRUCTION
# =============================================================================
# Maximum tickers in portfolio
MAX_TICKERS = 20

# Maximum strategies per ticker per rebalance period
MAX_STRATS_PER_TICKER = 10

# Rolling window parameters
WINDOW_TRAIN_MONTHS = 9  # Training window for rolling portfolios
TEST_MONTHS = 1  # Test/holding period

# Initial portfolio value (for position sizing calculations)
INITIAL_PORTFOLIO_VALUE = 100_000

# Leverage (1.0 = no leverage)
LEVERAGE = 1.0

# =============================================================================
# SECTOR MAP (for factor construction)
# =============================================================================
SECTOR_MAP = {
    'AAPL': 'tech', 'AMD': 'tech', 'AMZN': 'tech', 'META': 'tech', 
    'MSFT': 'tech', 'TSLA': 'tech', 'NVDA': 'tech', 'GOOGL': 'tech',
    'GOOG': 'tech', 'INTC': 'tech', 'ADBE': 'tech', 'CRM': 'tech',
    'AVGO': 'tech', 'QCOM': 'tech', 'CSCO': 'tech', 'ORCL': 'tech',
    'INTU': 'tech', 'NFLX': 'tech', 'PYPL': 'tech',
    
    'GS': 'fin', 'JPM': 'fin', 'BAC': 'fin', 'C': 'fin', 'WFC': 'fin',
    'MS': 'fin', 'BLK': 'fin', 'SCHW': 'fin', 'AXP': 'fin', 'COF': 'fin',
    'BK': 'fin', 'MET': 'fin',
    
    'CVX': 'energy', 'XOM': 'energy', 'COP': 'energy', 'EOG': 'energy',
    'SLB': 'energy', 'OXY': 'energy', 'MPC': 'energy', 'VLO': 'energy',
    'PSX': 'energy',
    
    'CAT': 'industrial', 'DE': 'industrial', 'GE': 'industrial',
    'HON': 'industrial', 'BA': 'industrial', 'RTX': 'industrial',
    'LMT': 'industrial', 'NOC': 'industrial', 'GD': 'industrial',
    'UNP': 'industrial', 'UPS': 'industrial', 'FDX': 'industrial',
    'CSX': 'industrial', 'NSC': 'industrial', 'ETN': 'industrial',
    
    'COST': 'staples', 'WMT': 'staples', 'TGT': 'staples',
    'HD': 'staples', 'LOW': 'staples', 'TJX': 'staples',
    'MCD': 'staples', 'SBUX': 'staples', 'NKE': 'staples',
    
    'JNJ': 'health', 'UNH': 'health', 'PFE': 'health', 'MRK': 'health',
    'ABBV': 'health', 'ABT': 'health', 'TMO': 'health', 'DHR': 'health',
    'LLY': 'health', 'BMY': 'health', 'AMGN': 'health', 'GILD': 'health',
    'BIIB': 'health', 'REGN': 'health', 'VRTX': 'health', 'CVS': 'health',
    
    'AMT': 'reits', 'CCI': 'reits', 'PLD': 'reits', 'SPG': 'reits',
    
    'V': 'payments', 'MA': 'payments',
    
    'DIS': 'media', 'CMCSA': 'media',
    
    'LIN': 'materials', 'APD': 'materials', 'SHW': 'materials',
    'FCX': 'materials', 'NEM': 'materials',
    
    'QQQ': 'index', 'SPY': 'index',
    
    'F': 'auto', 'GM': 'auto',
    
    'MAR': 'travel', 'BKNG': 'travel', 'CMG': 'food',
    
    'IBM': 'tech_legacy', 'TXN': 'semis',
}

# =============================================================================
# RANDOM SEED
# =============================================================================
RANDOM_STATE = 7

# =============================================================================
# GPU / PERFORMANCE SETTINGS
# =============================================================================
# Set to True when running on Colab with GPU enabled
# Use T4 GPU in Colab (free tier) - sufficient for XGBoost
USE_GPU = False  # Set to True on Colab with GPU

# XGBoost settings
XGB_N_ESTIMATORS = 400  # Full training iterations

