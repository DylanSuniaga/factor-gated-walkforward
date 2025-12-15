# =============================================================================
# LEGACY MAIN.PY - Original Implementation
# =============================================================================
#
# This file contains the original monolithic pipeline implementation.
# It is preserved for reference but the code has been refactored into
# modular components in the src/ directory with important defensibility
# improvements.
#
# NEW ENTRY POINTS (RECOMMENDED):
# --------------------------------
# 1. Run notebooks 01-06 in notebooks/ directory for step-by-step execution
# 2. Use Python API:
#
#    from src import data_io, features, factors, selection, portfolio
#
#    # Prepare data
#    data = data_io.prepare_data_pipeline()
#
#    # Run strategy selection with defensibility upgrades
#    strategies, results = selection.run_strategy_selection(
#        loaded=data['loaded'],
#        open_df=data['open_df'],
#        factor_1D=factor_1D,
#        global_start=data['global_start'],
#        global_end=data['global_end'],
#        rt_cost_bps=10  # 10 bps round-trip cost
#    )
#
# DEFENSIBILITY IMPROVEMENTS IN NEW CODE:
# ----------------------------------------
# 1. Next-bar open execution (entry at OPEN[t+1], not CLOSE[t])
# 2. Purged + embargoed CV (prevents horizon leakage)
# 3. Explicit cost modeling (default 10 bps round-trip)
# 4. Non-overlapping trade enforcement
# 5. Turnover metrics tracking
#
# See README.md for full documentation.
# =============================================================================

# %%
# %% [markdown]
# # 1) DATA PREPROCESSING & FACTOR CONSTRUCTION

# %%
import os, math, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False

import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, log_loss
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.covariance import LedoitWolf

pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 250)

# =========================
# CONFIG
# =========================
DATA_PATHS = {
    'AAPL': './../10y data/AAPL_15m_prices.csv',
    'ABBV': './../10y data/ABBV_15m_prices.csv',
    'ABT': './../10y data/ABT_15m_prices.csv',
    'ADBE': './../10y data/ADBE_15m_prices.csv',
    'AMGN': './../10y data/AMGN_15m_prices.csv',
    'AMT': './../10y data/AMT_15m_prices.csv',
    'AMD': './../10y data/AMD_15m_prices.csv',
    'AMZN': './../10y data/AMZN_15m_prices.csv',
    'APD': './../10y data/APD_15m_prices.csv',
    'AVGO': './../10y data/AVGO_15m_prices.csv',

    'AXP': './../10y data/AXP_15m_prices.csv',
    'BA': './../10y data/BA_15m_prices.csv',
    'BAC': './../10y data/BAC_15m_prices.csv',
    'BMY': './../10y data/BMY_15m_prices.csv',
    'BK': './../10y data/BK_15m_prices.csv',
    'BIIB': './../10y data/BIIB_15m_prices.csv',
    'BLK': './../10y data/BLK_15m_prices.csv',

    'C': './../10y data/C_15m_prices.csv',
    'CAT': './../10y data/CAT_15m_prices.csv',
    'CCI': './../10y data/CCI_15m_prices.csv',
    'CMG': './../10y data/CMG_15m_prices.csv',
    'COF': './../10y data/COF_15m_prices.csv',
    'COP': './../10y data/COP_15m_prices.csv',
    'COST': './../10y data/COST_15m_prices.csv',
    'CRM': './../10y data/CRM_15m_prices.csv',
    'CSCO': './../10y data/CSCO_15m_prices.csv',
    'CSX': './../10y data/CSX_15m_prices.csv',
    'CVS': './../10y data/CVS_15m_prices.csv',
    'CVX': './../10y data/CVX_15m_prices.csv',

    'DE': './../10y data/DE_15m_prices.csv',
    'DHR': './../10y data/DHR_15m_prices.csv',
    'DIS': './../10y data/DIS_15m_prices.csv',

    'EOG': './../10y data/EOG_15m_prices.csv',
    'ETN': './../10y data/ETN_15m_prices.csv',

    'FCX': './../10y data/FCX_15m_prices.csv',
    'FDX': './../10y data/FDX_15m_prices.csv',
    'F': './../10y data/F_15m_prices.csv',

    'GE': './../10y data/GE_15m_prices.csv',
    'GILD': './../10y data/GILD_15m_prices.csv',
    'GM': './../10y data/GM_15m_prices.csv',
    'GOOGL': './../10y data/GOOGL_15m_prices.csv',
    'GOOG': './../10y data/GOOG_15m_prices.csv',
    'GS': './../10y data/GS_15m_prices.csv',
    'GD': './../10y data/GD_15m_prices.csv',

    'HD': './../10y data/HD_15m_prices.csv',
    'HON': './../10y data/HON_15m_prices.csv',

    'IBM': './../10y data/IBM_15m_prices.csv',
    'INTC': './../10y data/INTC_15m_prices.csv',
    'INTU': './../10y data/INTU_15m_prices.csv',

    'JNJ': './../10y data/JNJ_15m_prices.csv',
    'JPM': './../10y data/JPM_15m_prices.csv',

    'LLY': './../10y data/LLY_15m_prices.csv',
    'LMT': './../10y data/LMT_15m_prices.csv',
    'LOW': './../10y data/LOW_15m_prices.csv',
    'LMT': './../10y data/LMT_15m_prices.csv',

    'MA': './../10y data/MA_15m_prices.csv',
    'MAR': './../10y data/MAR_15m_prices.csv',
    'MCD': './../10y data/MCD_15m_prices.csv',
    #'META': './../10y data/META_15m_prices.csv',
    'MET': './../10y data/MET_15m_prices.csv',
    'MPC': './../10y data/MPC_15m_prices.csv',
    'MRK': './../10y data/MRK_15m_prices.csv',
    'MS': './../10y data/MS_15m_prices.csv',
    'MSFT': './../10y data/MSFT_15m_prices.csv',

    'NEM': './../10y data/NEM_15m_prices.csv',
    'NFLX': './../10y data/NFLX_15m_prices.csv',
    'NKE': './../10y data/NKE_15m_prices.csv',
    'NOC': './../10y data/NOC_15m_prices.csv',
    'NVDA': './../10y data/NVDA_15m_prices.csv',
    'NSC': './../10y data/NSC_15m_prices.csv',

    'OXY': './../10y data/OXY_15m_prices.csv',

    'ORCL': './../10y data/ORCL_15m_prices.csv',
    'PFE': './../10y data/PFE_15m_prices.csv',
    'PLD': './../10y data/PLD_15m_prices.csv',
    'PSX': './../10y data/PSX_15m_prices.csv',
    'PYPL': './../10y data/PYPL_15m_prices.csv',

    'QCOM': './../10y data/QCOM_15m_prices.csv',
    'QQQ': './../10y data/QQQ_15m_prices.csv',

    'REGN': './../10y data/REGN_15m_prices.csv',

    'SBUX': './../10y data/SBUX_15m_prices.csv',

    'SCHW': './../10y data/SCHW_15m_prices.csv',
    'SHW': './../10y data/SHW_15m_prices.csv',
    'SLB': './../10y data/SLB_15m_prices.csv',
    'SPG': './../10y data/SPG_15m_prices.csv',
    'SPY': './../10y data/SPY_15m_prices.csv',

    'TJX': './../10y data/TJX_15m_prices.csv',
    'TMO': './../10y data/TMO_15m_prices.csv',
    'TSLA': './../10y data/TSLA_15m_prices.csv',
    'TGT': './../10y data/TGT_15m_prices.csv',
    'TXN': './../10y data/TXN_15m_prices.csv',

    'UNH': './../10y data/UNH_15m_prices.csv',
    'UNP': './../10y data/UNP_15m_prices.csv',
    'UPS': './../10y data/UPS_15m_prices.csv',

    'VRTX': './../10y data/VRTX_15m_prices.csv',
    'VLO': './../10y data/VLO_15m_prices.csv',
    'V': './../10y data/V_15m_prices.csv',

    'WFC': './../10y data/WFC_15m_prices.csv',
    'WMT': './../10y data/WMT_15m_prices.csv',

    'XOM': './../10y data/XOM_15m_prices.csv',
}


# Trading costs (bps)
IN_BPS   = 0    # entry cost (bps)
OUT_BPS  = 0    # exit cost (bps)

GLOBAL_START_STR = '2015-11-01'
GLOBAL_END_STR   = '2025-11-17'

# approx bars per year at 15m RTH
BARS_PER_DAY   = 26
TRADING_DAYS_Y = 252
BARS_PER_YEAR  = BARS_PER_DAY * TRADING_DAYS_Y

# model gating thresholds (you can tweak)
MIN_VAL_SHARPE   = 1.8     # was 1.0
MAX_MKT_BETA     = 1.5     # was 1.5
MIN_ALPHA_T      = 0.5     # was 2.0
MAX_FACTOR_R2    = 0.95    # was 0.95


MODEL_TYPES = ['xgb']
EPS_COEF    = 1e-6  # for stability checks
REG_BAND     = 5e-4   # > +REG_BAND → long, < -REG_BAND → short, else flat

# For logistic (probability of "up" vs "down")
PROBA_BAND   = 0.05   # > 0.5+band → long, < 0.5-band → short, else flat

SESSION_WINDOWS = {
    'RTH_full' : ('09:30', '16:00'),
    'PM_only'  : ('12:00', '16:00'),
    'AM_only'  : ('09:30', '12:00'),
    'Late_open': ('10:30', '16:00'),
}

# horizon configs (in 15m bars)
HORIZON_CONFIGS = {
    '15m': {
        'label': '15m_base',
        'h_list': [1,2,3,4,6,8,16, 24,48,96],  # 15m, 30m, 1h, 2h
    },
}

# =========================
# OHLCV helpers & TA
# =========================
def infer_ohlcv_cols(df: pd.DataFrame):
    def _infer_prefix(cols):
        for c in cols:
            lc = c.lower()
            if lc.endswith('_open'):  return c[:-5]
            if lc.endswith('_close'): return c[:-6]
        return cols[0].split('_')[0]
    prefix = _infer_prefix(df.columns)
    OPEN  = f"{prefix}_open"
    HIGH  = f"{prefix}_high"
    LOW   = f"{prefix}_low"
    CLOSE = f"{prefix}_close"
    VOL   = f"{prefix}_volume" if f"{prefix}_volume" in df.columns else None
    return { 'OPEN': OPEN, 'HIGH': HIGH, 'LOW': LOW, 'CLOSE': CLOSE, 'VOL': VOL }

def ema(s, span):
    return s.ewm(span=span, adjust=False, min_periods=span).mean()

def sma(s, n):
    return s.rolling(n, min_periods=n).mean()

def true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat([high-low, (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    return tr

def atr(high, low, close, n=14):
    return true_range(high,low,close).rolling(n, min_periods=n).mean()

def rsi(close, length=14):
    d = close.diff()
    gain = d.clip(lower=0); loss = -d.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss
    return 100 - (100/(1+rs))

def stochastic(high, low, close, k=14, d=3):
    ll = low.rolling(k, min_periods=k).min()
    hh = high.rolling(k, min_periods=k).max()
    pct_k = (close-ll)/(hh-ll)*100.0
    pct_d = pct_k.rolling(d, min_periods=d).mean()
    return pct_k, pct_d

def macd(close, fast=12, slow=26, sig=9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal = ema(macd_line, sig)
    hist = macd_line - signal
    return macd_line, signal, hist

def keltner_channels(high, low, close, ema_len=20, atr_len=20, mul=2.0):
    mid = ema(close, ema_len)
    rng = atr(high, low, close, atr_len)
    upper = mid + mul*rng
    lower = mid - mul*rng
    return upper, mid, lower

def bollinger(close, n=20, k=2.0):
    m = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return m + k*sd, m, m - k*sd, sd

def dmi_adx(high, low, close, n=14):
    up = high.diff()
    dn = -low.diff()
    plus_dm  = np.where((up>dn)&(up>0), up, 0.0)
    minus_dm = np.where((dn>up)&(dn>0), dn, 0.0)
    tr = true_range(high,low,close)
    plus_di  = 100*pd.Series(plus_dm, index=close.index).ewm(alpha=1/n, adjust=False).mean()/tr.ewm(alpha=1/n, adjust=False).mean()
    minus_di = 100*pd.Series(minus_dm, index=close.index).ewm(alpha=1/n, adjust=False).mean()/tr.ewm(alpha=1/n, adjust=False).mean()
    dx = ((plus_di-minus_di).abs()/(plus_di+minus_di))*100.0
    adx = dx.ewm(alpha=1/n, adjust=False).mean()
    return plus_di, minus_di, adx

def build_signals(df: pd.DataFrame, cols: dict) -> dict:
    OPEN, HIGH, LOW, CLOSE, VOL = cols['OPEN'], cols['HIGH'], cols['LOW'], cols['CLOSE'], cols.get('VOL', None)
    close = df[CLOSE].astype(float)
    high  = df[HIGH].astype(float)
    low   = df[LOW].astype(float)

    sig = {}

    # 1) RSI touches
    r = rsi(close, 14)
    sig['rsi_touch_overbought_short'] = (r >= 70).fillna(False)
    sig['rsi_touch_oversold_long']    = (r <= 30).fillna(False)
    sig['2_period_rsi_touch_overbought_short'] = (r >= 90).fillna(False)
    sig['2_period_rsi_touch_oversold_long'] = (r >= 10).fillna(False)

    # 2) Stoch cross
    K, D = stochastic(high, low, close, 14, 3)
    sig['stoch_cross_long']  = ((K.shift(1)<D.shift(1)) & (K>=D) & (K<20)).fillna(False)
    sig['stoch_cross_short'] = ((K.shift(1)>D.shift(1)) & (K<=D) & (K>80)).fillna(False)

    # 3) MACD cross
    m, s, h = macd(close)
    sig['macd_cross_long']  = ((m.shift(1)<s.shift(1)) & (m>=s)).fillna(False)
    sig['macd_cross_short'] = ((m.shift(1)>s.shift(1)) & (m<=s)).fillna(False)

    # 4) Keltner breakout
    ku, km, kl = keltner_channels(high, low, close)
    sig['keltner_breakout_long']  = (close > ku).fillna(False)
    sig['keltner_breakout_short'] = (close < kl).fillna(False)

    # 5) Bollinger mean reversion
    bu, bm, bl, _ = bollinger(close)
    sig['boll_mean_rev_long']  = (close < bl).fillna(False)
    sig['boll_mean_rev_short'] = (close > bu).fillna(False)

    # 6) EMA trend + ADX filter
    efast, eslow = ema(close,12), ema(close,26)
    _,_,adx = dmi_adx(high, low, close)
    sig['ema_trend_adx_long']  = ((efast>eslow) & (adx>18)).fillna(False)
    sig['ema_trend_adx_short'] = ((efast<eslow) & (adx>18)).fillna(False)

    # 7) 10-bar momentum
    roc10 = close.pct_change(10)
    sig['momentum_10_up_long']    = (roc10 > 0.02).fillna(False)
    sig['momentum_10_down_short'] = (roc10 < -0.02).fillna(False)

    # 8) SMA20 vs SMA50 cross
    sma20 = sma(close, 20)
    sma50 = sma(close, 50)
    sig['sma20_above_sma50_long']  = (sma20 > sma50).fillna(False)
    sig['sma20_below_sma50_short'] = (sma20 < sma50).fillna(False)

     # 200-bar SMA (on this intraday series)
    sma200 = sma(close, 200)
    sig['close_above_sma200'] = (close > sma200).fillna(False)
    sig['close_below_sma200'] = (close < sma200).fillna(False)

    # 9) ADX strong trend filter
    sig['adx_strong_trend'] = (adx > 25).fillna(False)

    return {k: v.astype(bool) for k,v in sig.items()}

def add_price_features(df, cols):
    CLOSE = cols['CLOSE']
    HIGH  = cols['HIGH']
    LOW   = cols['LOW']
    VOL   = cols.get('VOL', None)

    close = df[CLOSE].astype(float)
    high  = df[HIGH].astype(float)
    low   = df[LOW].astype(float)
    idx   = df.index

    out = pd.DataFrame(index=df.index)

    # --- Basic returns / price stats (as before) ---
    out['ret_1']   = np.log(close / close.shift(1))
    out['ret_4']   = np.log(close / close.shift(4))
    out['ret_16']  = np.log(close / close.shift(16))
    out['vol_20']  = close.pct_change().rolling(20).std()
    out['z_20']    = (close - close.rolling(20).mean()) / (close.rolling(20).std(ddof=0))
    # ============================
    # Volatility regimes (NO LOOKAHEAD)
    # ============================
    # Base series: 20-bar vol
    vol20 = out['vol_20']

    # Use only *past* info for regime stats:
    # shift(1) so at time t we only see vol up to t-1
    vol20_past = vol20.shift(1)

    # Expanding mean/std of vol based only on past
    vol20_mean = vol20_past.expanding(min_periods=50).mean()
    vol20_std  = vol20_past.expanding(min_periods=50).std(ddof=0)

    # Z-score of current vol vs past volatility regime
    z_vol = (vol20_past - vol20_mean) / vol20_std
    out['vol20_zscore'] = z_vol

    # -------- Regime thresholds (fixed, no data-mining) --------
    # You can tweak these:
    LOW_TH  = -0.5   # ≤ -0.5σ → low vol
    HIGH_TH =  0.5   # ≥ +0.5σ → high vol

    # Boolean regime flags
    out['vol_regime_low']  = (z_vol <= LOW_TH).fillna(False)
    out['vol_regime_mid']  = ((z_vol > LOW_TH) & (z_vol < HIGH_TH)).fillna(False)
    out['vol_regime_high'] = (z_vol >= HIGH_TH).fillna(False)

    # ==============
    # Time features
    # ==============
    out['time_of_day'] = idx.hour + idx.minute / 60.0   # numeric time in hours
    out['day_of_week'] = idx.dayofweek                  # 0=Mon, 6=Sun
    out['month']       = idx.month                      # 1..12
    out['quarter']     = idx.quarter                    # 1..4

    # ===========================
    # Intraday high/low & VWAP
    # ===========================
    day_key = idx.normalize()  # "date" for grouping

    intraday_high = high.groupby(day_key).cummax()
    intraday_low  = low.groupby(day_key).cummin()

    out['close_over_day_high'] = close / intraday_high
    out['close_over_day_low']  = close / intraday_low

    # VWAP-based features (only if volume exists)
    if VOL is not None and VOL in df.columns:
        vol = df[VOL].astype(float)

        pv = (close * vol).groupby(day_key).cumsum()
        v_cum = vol.groupby(day_key).cumsum()
        intraday_vwap = pv / v_cum

        out['dist_to_vwap'] = (close - intraday_vwap) / intraday_vwap

        # Rolling volume level + z-score (no look-ahead)
        out['vol_roll_20'] = vol.rolling(20, min_periods=5).mean()

        vol_mean_60 = vol.rolling(60, min_periods=20).mean()
        vol_std_60  = vol.rolling(60, min_periods=20).std(ddof=0)
        out['vol_z_60'] = (vol - vol_mean_60) / vol_std_60
    else:
        out['dist_to_vwap']  = np.nan
        out['vol_roll_20']   = np.nan
        out['vol_z_60']      = np.nan

    # ===========================
    # Range / spread features
    # ===========================
    hl = high - low
    out['high_low']        = hl
    out['high_low_over_c'] = hl / close

    # =========================================
    # Up vs down bars in last N=4 bars (no leak)
    # =========================================
    up   = (out['ret_1'] > 0).astype(int)
    down = (out['ret_1'] < 0).astype(int)

    out['up_bars_4']   = up.rolling(4, min_periods=1).sum()
    out['down_bars_4'] = down.rolling(4, min_periods=1).sum()

    # =========================================
    # Time since last "local" high / low (past-only)
    # =========================================
    LOOKBACK = 20

    past_max = high.shift(1).rolling(LOOKBACK, min_periods=1).max()
    past_min = low.shift(1).rolling(LOOKBACK, min_periods=1).min()

    is_new_high = high >= past_max
    is_new_low  = low  <= past_min

    def bars_since_last_event(mask: pd.Series):
        arr = mask.astype(bool).values
        out_arr = np.full(len(arr), np.nan, dtype=float)
        last_idx = None
        for i, flag in enumerate(arr):
            if flag:
                last_idx = i
                out_arr[i] = 0.0
            else:
                if last_idx is not None:
                    out_arr[i] = float(i - last_idx)
                else:
                    out_arr[i] = np.nan
        return pd.Series(out_arr, index=mask.index)

    out['bars_since_local_high'] = bars_since_last_event(is_new_high)
    out['bars_since_local_low']  = bars_since_last_event(is_new_low)

    # ========================================================
    # Daily-based previous highs/lows: 1D, 7D, ~1M (21 trading)
    # ========================================================
    # Build daily OHLC from intraday, then roll on *past* days only (shift(1))
    daily_high = high.resample('1D').max()
    daily_low  = low.resample('1D').min()

    # Previous 1 day high/low
    prev1d_high_d = daily_high.shift(1)
    prev1d_low_d  = daily_low.shift(1)

    # Previous 7 days (trailing window, excluding today via shift(1))
    prev7d_high_d = daily_high.shift(1).rolling(7, min_periods=1).max()
    prev7d_low_d  = daily_low.shift(1).rolling(7, min_periods=1).min()

    # Previous 1 "month" ≈ 21 trading days
    prev1m_high_d = daily_high.shift(1).rolling(21, min_periods=1).max()
    prev1m_low_d  = daily_low.shift(1).rolling(21, min_periods=1).min()

    # Map daily values back to 15m index (forward-fill within each day)
    prev1d_high = prev1d_high_d.reindex(idx, method='ffill')
    prev1d_low  = prev1d_low_d.reindex(idx, method='ffill')

    prev7d_high = prev7d_high_d.reindex(idx, method='ffill')
    prev7d_low  = prev7d_low_d.reindex(idx, method='ffill')

    prev1m_high = prev1m_high_d.reindex(idx, method='ffill')
    prev1m_low  = prev1m_low_d.reindex(idx, method='ffill')

    # ================
    # Distance features
    # ================

    # 1D
    out['prev1d_high'] = prev1d_high
    out['prev1d_low']  = prev1d_low

    out['dist_close_prev1d_high_abs'] = close - prev1d_high
    out['dist_close_prev1d_low_abs']  = close - prev1d_low

    out['dist_close_prev1d_high_pct'] = (close - prev1d_high) / prev1d_high
    out['dist_close_prev1d_low_pct']  = (close - prev1d_low) / prev1d_low

    # 7D
    out['prev7d_high'] = prev7d_high
    out['prev7d_low']  = prev7d_low

    out['dist_close_prev7d_high_abs'] = close - prev7d_high
    out['dist_close_prev7d_low_abs']  = close - prev7d_low

    out['dist_close_prev7d_high_pct'] = (close - prev7d_high) / prev7d_high
    out['dist_close_prev7d_low_pct']  = (close - prev7d_low) / prev7d_low

    # 1M (~21 trading days)
    out['prev1m_high'] = prev1m_high
    out['prev1m_low']  = prev1m_low

    out['dist_close_prev1m_high_abs'] = close - prev1m_high
    out['dist_close_prev1m_low_abs']  = close - prev1m_low

    out['dist_close_prev1m_high_pct'] = (close - prev1m_high) / prev1m_high
    out['dist_close_prev1m_low_pct']  = (close - prev1m_low) / prev1m_low

    # =========================================
    # Daily close → 3-day up/down streaks (no lookahead)
    # =========================================

    # Daily close from intraday (last bar per calendar day)
    daily_close = close.resample('1D').last()
    daily_ret = daily_close.pct_change()

    # For day D, check if D-1, D-2, D-3 were all down / all up
    three_down_d = (
        (daily_ret.shift(1) < 0) &
        (daily_ret.shift(2) < 0) &
        (daily_ret.shift(3) < 0)
    )

    three_up_d = (
        (daily_ret.shift(1) > 0) &
        (daily_ret.shift(2) > 0) &
        (daily_ret.shift(3) > 0)
    )

    # Map daily flags to each intraday bar by date using .map()
    day_key = idx.normalize()  # same shape as intraday index

    down_map = three_down_d.astype(int).to_dict()
    up_map   = three_up_d.astype(int).to_dict()

    out['three_down_days_prior'] = day_key.map(down_map).fillna(0).astype(int)
    out['three_up_days_prior']   = day_key.map(up_map).fillna(0).astype(int)

    return out

def future_dlog_multi(df, cols, h_list):
    CLOSE = cols['CLOSE']
    c = df[CLOSE].astype(float)
    out = {}
    for h in h_list:
        out[f'y_reg_h{h}'] = np.log(c.shift(-h) / c)
    return pd.DataFrame(out, index=df.index)


def load_ohlcv(csv_path: str):
    df = pd.read_csv(csv_path)
    date_cols = [c for c in df.columns if c.lower() in ['date','datetime','timestamp']]
    if not date_cols:
        raise ValueError(f"{csv_path}: no date/datetime column found")
    df.index = pd.to_datetime(df[date_cols[0]], utc=True, errors='coerce')
    df = df.drop(columns=[date_cols[0]]).sort_index()
    df = df.tz_convert('America/New_York')
    cols = infer_ohlcv_cols(df)
    df = df[~df.index.duplicated(keep='last')]
    return df, cols

# =========================
# Load all tickers and clamp to common window
# =========================
loaded = {}
mins, maxs = [], []

for tk, path in DATA_PATHS.items():
    try:
        df, cols = load_ohlcv(path)
        loaded[tk] = (df, cols)
        mins.append(df.index.min()); maxs.append(df.index.max())
        print(f"{tk}: loaded {len(df):,} rows")
    except Exception as e:
        print('SKIP', tk, '->', e)

if not loaded:
    raise RuntimeError("No data loaded — check your paths.")



common_min = max(mins)
common_max = min(maxs)

gs = pd.Timestamp(GLOBAL_START_STR).tz_localize(common_min.tz)
ge = pd.Timestamp(GLOBAL_END_STR).tz_localize(common_min.tz)
GLOBAL_START = max(common_min, gs)
GLOBAL_END   = min(common_max, ge)

print('Common window across tickers:', common_min, '→', common_max)
print('Using global window:', GLOBAL_START, '→', GLOBAL_END)

# restrict each ticker to global window
for tk in list(loaded.keys()):
    df, cols = loaded[tk]
    df_t = df.loc[(df.index >= GLOBAL_START) & (df.index <= GLOBAL_END)]
    if df_t.empty:
        print(f"{tk}: empty after window clamp, dropping.")
        loaded.pop(tk)
    else:
        loaded[tk] = (df_t, cols)



# =========================
# Build panel of close & dollar volume for factor construction
# =========================
close_panel = {}
dvol_panel  = {}

for tk, (df, cols) in loaded.items():
    c = df[cols['CLOSE']].astype(float)
    v = df[cols['VOL']].astype(float) if cols.get('VOL') in df.columns else None
    close_panel[tk] = c
    if v is not None:
        dvol_panel[tk] = c * v

close_df = pd.DataFrame(close_panel).sort_index()
ret1_df  = np.log(close_df / close_df.shift(1))
# 1D close per ticker (last 15m bar of each day)
daily_close_df = close_df.resample('1D').last()


if dvol_panel:
    dvol_df = pd.DataFrame(dvol_panel).sort_index()
else:
    dvol_df = None

# =========================
# Factor construction (from available data)
# =========================
# simple sector map for your universe
SECTOR_MAP = {
    'AAPL': 'tech', 'AMD': 'tech', 'AMZN': 'tech', 'META': 'tech', 'MSFT': 'tech', 'TSLA': 'tech',
    'GS': 'fin', 'JPM': 'fin',
    'CVX': 'energy',
    'CAT': 'industrial',
    'COST': 'staples', 'JNJ': 'staples',
    'QQQ': 'index',
}

def equal_weight_basket(returns_df, tickers):
    tickers = [t for t in tickers if t in returns_df.columns]
    if not tickers:
        return pd.Series(index=returns_df.index, dtype=float)
    return returns_df[tickers].mean(axis=1)

def build_factor_df(close_df, ret1_df, dvol_df, sector_map):
    fac = pd.DataFrame(index=close_df.index)

    # 1) Market factor: equal-weight of all non-QQQ + QQQ (or just QQQ)
    if 'QQQ' in ret1_df.columns:
        fac['MKT'] = ret1_df['QQQ']
    else:
        fac['MKT'] = ret1_df.mean(axis=1)

    # 2) Sector baskets (tech, fin, energy, industrial, staples)
    sectors = {}
    for tk, sec in sector_map.items():
        sectors.setdefault(sec, []).append(tk)

    for sec, tks in sectors.items():
        fac[f'SEC_{sec}'] = equal_weight_basket(ret1_df, tks)

    # 3) Momentum factor: winner-minus-loser using 20-bar trailing log returns
    mom_20 = np.log(close_df / close_df.shift(20))
    # rank at each timestamp
    rank = mom_20.rank(axis=1, method='first')
    n = rank.shape[1]
    top = mom_20.columns[(rank >= 0.8 * n).any(axis=0)]  # crude; optional
    bot = mom_20.columns[(rank <= 0.2 * n).any(axis=0)]
    # more robust: per time stamp selection
    wins = []
    loss = []
    for ts in mom_20.index:
        r = mom_20.loc[ts].dropna()
        if len(r) < 4:
            wins.append(np.nan); loss.append(np.nan); continue
        q80 = r.quantile(0.8); q20 = r.quantile(0.2)
        g_long = r.index[r >= q80]
        g_short = r.index[r <= q20]
        wins.append(ret1_df.loc[ts, g_long].mean() if len(g_long) else np.nan)
        loss.append(ret1_df.loc[ts, g_short].mean() if len(g_short) else np.nan)
    wins = pd.Series(wins, index=mom_20.index)
    loss = pd.Series(loss, index=mom_20.index)
    fac['MOM'] = wins - loss

    # 4) Volatility factor: high realized vol minus low vol (20-bar rolling)
    rv = ret1_df.rolling(20).std()
    vol_wins = []
    vol_loss = []
    for ts in rv.index:
        r = rv.loc[ts].dropna()
        if len(r) < 4:
            vol_wins.append(np.nan); vol_loss.append(np.nan); continue
        q80 = r.quantile(0.8); q20 = r.quantile(0.2)
        hi = r.index[r >= q80]
        lo = r.index[r <= q20]
        vol_wins.append(ret1_df.loc[ts, hi].mean() if len(hi) else np.nan)
        vol_loss.append(ret1_df.loc[ts, lo].mean() if len(lo) else np.nan)
    fac['VOL'] = pd.Series(vol_wins, index=rv.index) - pd.Series(vol_loss, index=rv.index)

    # 5) Liquidity factor: Amihud illiquidity high-minus-low if dvol available
    if dvol_df is not None:
        illiq = (ret1_df.abs() / dvol_df.replace(0, np.nan)).rolling(20).mean()
        liq_wins = []; liq_loss = []
        for ts in illiq.index:
            r = illiq.loc[ts].dropna()
            if len(r) < 4:
                liq_wins.append(np.nan); liq_loss.append(np.nan); continue
            q80 = r.quantile(0.8); q20 = r.quantile(0.2)
            # illiquid = high ILLIQ => long side
            hi = r.index[r >= q80]
            lo = r.index[r <= q20]
            liq_wins.append(ret1_df.loc[ts, hi].mean() if len(hi) else np.nan)
            liq_loss.append(ret1_df.loc[ts, lo].mean() if len(lo) else np.nan)
        fac['LIQ'] = pd.Series(liq_wins, index=illiq.index) - pd.Series(liq_loss, index=illiq.index)

    # daily factor returns (for regression)
    fac_daily = fac.resample('1D').sum()

    return fac, fac_daily

factor_15m, factor_1D = build_factor_df(close_df, ret1_df, dvol_df, SECTOR_MAP)

print("Factor columns (15m):", list(factor_15m.columns))
print("Factor columns (1D):", list(factor_1D.columns))


# %%
# %% [markdown]
# # 2) TRAINING + WALK-FORWARD VALIDATION + FACTOR-BASED GATING

# %%
from tqdm.auto import tqdm

# =========================
# Trend config (tune these)
# =========================
MIN_TREND_R2_TRAIN   = 0.20   # min R^2 for train equity trend
MIN_TREND_R2_VAL     = 0.20   # min R^2 for val equity trend
MIN_TREND_PASS_RATE  = 0.50   # min fraction of folds where trend passes (recency-weighted)

def eq_curve_from_logrets(index, logrets, bars_per_year=BARS_PER_YEAR):
    leq = np.cumsum(pd.Series(logrets, index=index).fillna(0.0))
    eq = np.exp(leq)
    return eq / eq.iloc[0] if len(eq) else eq

def eq_curve_from_long_only(index,
                            future_dlog_series,
                            take_mask,
                            holding_h,
                            in_bps=IN_BPS,
                            out_bps=OUT_BPS,
                            bars_per_year=BARS_PER_YEAR):
    """
    Long-only equity curve with NON-OVERLAPPING trades:
    - If we enter at bar i with horizon h, we cannot enter again until i + h.
    """
    y = future_dlog_series.reindex(index)
    mask = pd.Series(take_mask, index=index).astype(bool)

    rt_cost = (in_bps + out_bps) / 1e4
    gross_simple = np.exp(y) - 1.0
    net_simple   = gross_simple - rt_cost
    net_simple   = np.clip(net_simple, -0.9999, None)
    net_log      = np.log1p(net_simple).values

    logrets = np.zeros(len(index), dtype=float)
    i = 0
    n = len(index)
    while i < n:
        if mask.iloc[i]:
            # take this trade and then skip the next holding_h-1 bars
            logrets[i] = net_log[i]
            i += holding_h
        else:
            i += 1

    return eq_curve_from_logrets(index, logrets, bars_per_year=bars_per_year)

def eq_curve_from_short_only(index,
                             future_dlog_series,
                             take_mask,
                             holding_h,
                             in_bps=IN_BPS,
                             out_bps=OUT_BPS,
                             bars_per_year=BARS_PER_YEAR):
    """
    Short-only equity curve with NON-OVERLAPPING trades:
    - Same as long-only but PnL is from -future_dlog_series (you profit when price falls).
    """
    return eq_curve_from_long_only(
        index=index,
        future_dlog_series=-future_dlog_series,
        take_mask=take_mask,
        holding_h=holding_h,
        in_bps=IN_BPS,
        out_bps=OUT_BPS,
        bars_per_year=bars_per_year,
    )

def eq_curve_from_long_short(index,
                             future_dlog_series,
                             take_mask_long,
                             take_mask_short,
                             holding_h,
                             in_bps=IN_BPS,
                             out_bps=OUT_BPS,
                             bars_per_year=BARS_PER_YEAR):
    """
    Long/short equity curve with NON-OVERLAPPING trades:
    - At each bar, you can either go long, go short, or stay flat.
    - If a trade is taken at bar i, we skip the next holding_h-1 bars.
    """
    y = future_dlog_series.reindex(index)

    mask_long  = pd.Series(take_mask_long,  index=index).astype(bool)
    mask_short = pd.Series(take_mask_short, index=index).astype(bool)

    rt_cost = (in_bps + out_bps) / 1e4

    # Long leg
    gross_simple_long = np.exp(y) - 1.0
    net_simple_long   = gross_simple_long - rt_cost
    net_simple_long   = np.clip(net_simple_long, -0.9999, None)
    net_log_long      = np.log1p(net_simple_long).values

    # Short leg == long on -y
    y_short = -y
    gross_simple_short = np.exp(y_short) - 1.0
    net_simple_short   = gross_simple_short - rt_cost
    net_simple_short   = np.clip(net_simple_short, -0.9999, None)
    net_log_short      = np.log1p(net_simple_short).values

    logrets = np.zeros(len(index), dtype=float)
    i = 0
    n = len(index)
    while i < n:
        if mask_long.iloc[i] and not mask_short.iloc[i]:
            # take LONG trade
            logrets[i] = net_log_long[i]
            i += holding_h
        elif mask_short.iloc[i] and not mask_long.iloc[i]:
            # take SHORT trade
            logrets[i] = net_log_short[i]
            i += holding_h
        else:
            i += 1

    return eq_curve_from_logrets(index, logrets, bars_per_year=bars_per_year)


def perf_summary(eq: pd.Series, bars_per_year: int = BARS_PER_YEAR) -> dict:
    if len(eq) < 2:
        return {'total_return': np.nan, 'CAGR': np.nan, 'max_dd': np.nan, 'ann_sharpe': np.nan, 'vol_ann': np.nan}
    total_ret = float(eq.iloc[-1]/eq.iloc[0] - 1.0)
    dlog = np.diff(np.log(eq.values))
    mu = np.mean(dlog) if len(dlog) else np.nan
    sd = np.std(dlog, ddof=1) if len(dlog) else np.nan
    sharpe = mu/sd*np.sqrt(bars_per_year) if (sd and sd>0) else np.nan
    vol_ann = sd*np.sqrt(bars_per_year) if (sd and sd>0) else np.nan
    rolling_max = pd.Series(eq).cummax().values
    dd = (eq.values/rolling_max - 1.0).min()
    years = (eq.index[-1]-eq.index[0]).days/365.25
    cagr = (eq.iloc[-1])**(1/years)-1.0 if years>0 else np.nan
    return {'total_return': float(total_ret), 'CAGR': float(cagr), 'max_dd': float(dd),
            'ann_sharpe': float(sharpe), 'vol_ann': float(vol_ann)}

def equity_trend_metrics(eq: pd.Series):
    """
    Fit log(eq) ~ a + b * t and return (slope, R^2).
    Used to enforce 'consistently going up' filters.
    """
    eq = pd.Series(eq).dropna()
    if len(eq) < 20:
        return np.nan, np.nan
    y = np.log(eq.values)
    x = np.arange(len(eq), dtype=float)
    # linear fit
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = intercept + slope * x
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1.0 - ss_res/ss_tot if ss_tot > 0 else np.nan
    return float(slope), float(r2)

def make_walk_forward_folds(index: pd.DatetimeIndex,
                            start_ts: pd.Timestamp,
                            n_folds: int = 6,
                            train_years: int = 1,
                            val_months: int = 6):
    tz = index.tz
    start_ts = start_ts.tz_convert(tz)
    folds = []
    train_start = start_ts
    for k in range(n_folds):
        train_end = train_start + pd.DateOffset(years=train_years)
        val_start = train_end
        val_end   = val_start + pd.DateOffset(months=val_months)
        if train_end > index.max() or val_start > index.max():
            break
        folds.append({
            'fold': k + 1,
            'train_start': train_start,
            'train_end': train_end,
            'val_start': val_start,
            'val_end': val_end,
        })
        train_start = val_end
    # no prints here, we stay quiet
    return folds

def build_model(model_type: str):
    mt = model_type.lower()
    if mt == 'logit':
        return Pipeline([
            ('sc', StandardScaler(with_mean=False)),
            ('lr', LogisticRegression(max_iter=1000, penalty='l2', random_state=7))
        ]), 'logistic_regression'
    if mt == 'linear':
        return Pipeline([
            ('sc', StandardScaler(with_mean=False)),
            ('lr', LinearRegression())
        ]), 'linear_regression'
    if mt == 'xgb':
        if not HAVE_XGB:
            raise RuntimeError("xgboost not installed")
        return XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, reg_alpha=0.0,
            n_jobs=-1, random_state=7, tree_method="hist",
        ), 'xgboost_regressor'
    raise ValueError(f"Unknown model_type: {model_type}")

def factor_regression_daily(strategy_logrets_15m: pd.Series,
                            factor_daily: pd.DataFrame):
    """
    Convert 15m logrets -> daily simple returns -> factor regression vs factor_daily.
    """
    if strategy_logrets_15m.empty:
        return None

    strat_daily = strategy_logrets_15m.resample('1D').sum()
    strat_daily = np.exp(strat_daily) - 1.0
    df = pd.concat([strat_daily.rename('ret'), factor_daily], axis=1, join='inner').dropna()
    if df.shape[0] < 60:
        return None

    y = df['ret']
    X = sm.add_constant(df.drop(columns=['ret']))
    model = sm.OLS(y, X).fit()

    res = {
        'alpha': model.params.get('const', np.nan),
        'alpha_t': model.tvalues.get('const', np.nan),
        'betas': model.params.drop(index='const', errors='ignore'),
        'r2': model.rsquared
    }
    return res

# Store everything
all_strategies = []  # each row: dict with metadata + feature_cols, etc.
all_fold_results_debug = []


# =========================
# MAIN TRAINING LOOP
# =========================
for tk in tqdm(list(loaded.keys()), desc="Training WFCV + factor gates"):
    df_raw, cols = loaded[tk]

    # Precompute TA + price features once per ticker
    df = df_raw.copy()
    sigs = build_signals(df, cols)
    X_base = add_price_features(df, cols)

    # combine boolean signals (15m) as features
    for name, s in sigs.items():
        X_base[f'{name}__15m'] = s.astype('int8')

    # precompute factor slice for this ticker's index (15m)
    fac_local = factor_15m.reindex(df.index).ffill()

    for session_name, (t_start, t_end) in SESSION_WINDOWS.items():
        df_sess = df.between_time(t_start, t_end)
        if df_sess.empty:
            continue

        idx_sess = df_sess.index
        X_sess   = X_base.reindex(idx_sess).ffill()
        fac_sess = fac_local.reindex(idx_sess).ffill()

        if len(X_sess) < 3000:
            continue

        folds = make_walk_forward_folds(
            index=idx_sess,
            start_ts=max(GLOBAL_START, idx_sess.min()),
            n_folds=6,
            train_years=1,
            val_months=6,
        )
        if not folds:
            continue

        for h_mode, cfg in HORIZON_CONFIGS.items():
            h_list = cfg['h_list']

            # multi-h targets (15m based)
            y_multi = future_dlog_multi(df_sess, cols, h_list=h_list)

            for h in h_list:
                y_reg_col = f'y_reg_h{h}'
                y_reg = y_multi[y_reg_col]
                y_cls = (y_reg > 0).astype('int8')

                data = pd.concat([X_sess, y_reg.rename('y_reg'), y_cls.rename('y_cls')], axis=1)
                data = data[np.isfinite(data['y_reg'])]
                if len(data) < 2000:
                    continue

                feature_cols = [c for c in data.columns if c not in ('y_reg', 'y_cls')]

                # Walk-forward folds
                ticker_session_h_results = []

                for f in folds:
                    fid = f['fold']
                    tr_s, tr_e = f['train_start'], f['train_end']
                    va_s, va_e = f['val_start'], f['val_end']

                    df_train = data.loc[tr_s:tr_e]
                    df_val   = data.loc[va_s:va_e]

                    if df_train.empty or df_val.empty:
                        continue

                    X_tr = df_train[feature_cols].fillna(0.0)
                    X_va = df_val[feature_cols].fillna(0.0)

                    y_tr_reg = df_train['y_reg'].astype(float)
                    y_va_reg = df_val['y_reg'].astype(float)
                    y_tr_cls = df_train['y_cls'].astype(int)
                    y_va_cls = df_val['y_cls'].astype(int)

                    for mt in MODEL_TYPES:
                        if mt == 'xgb' and not HAVE_XGB:
                            continue

                        model, mtype = build_model(mt)
                        y_tr = y_tr_cls if mtype == 'logistic_regression' else y_tr_reg
                        model.fit(X_tr, y_tr)

                        # -----------------------
                        # LONG & SHORT strategies
                        # -----------------------
                        fold_side_results = []

                        if mtype == 'logistic_regression':
                        # probabilities on train & val
                            proba_tr = model.predict_proba(X_tr)[:, 1]
                            proba_va = model.predict_proba(X_va)[:, 1]
                            thr = 0.5

                            # LONG side
                            take_mask_tr_long = proba_tr >= thr
                            take_mask_va_long = proba_va >= thr

                            eq_tr_long = eq_curve_from_long_only(
                                index=y_tr_reg.index,
                                future_dlog_series=y_tr_reg,
                                take_mask=take_mask_tr_long,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            eq_va_long = eq_curve_from_long_only(
                                index=y_va_reg.index,
                                future_dlog_series=y_va_reg,
                                take_mask=take_mask_va_long,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            logrets_va_long = np.log(eq_va_long).diff().fillna(0.0)

                            # SHORT side
                            take_mask_tr_short = proba_tr <= (1.0 - thr)
                            take_mask_va_short = proba_va <= (1.0 - thr)

                            eq_tr_short = eq_curve_from_short_only(
                                index=y_tr_reg.index,
                                future_dlog_series=y_tr_reg,
                                take_mask=take_mask_tr_short,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            eq_va_short = eq_curve_from_short_only(
                                index=y_va_reg.index,
                                future_dlog_series=y_va_reg,
                                take_mask=take_mask_va_short,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            logrets_va_short = np.log(eq_va_short).diff().fillna(0.0)

                            # LONG/SHORT combined (same thresholds)
                            eq_tr_ls = eq_curve_from_long_short(
                                index=y_tr_reg.index,
                                future_dlog_series=y_tr_reg,
                                take_mask_long=take_mask_tr_long,
                                take_mask_short=take_mask_tr_short,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            eq_va_ls = eq_curve_from_long_short(
                                index=y_va_reg.index,
                                future_dlog_series=y_va_reg,
                                take_mask_long=take_mask_va_long,
                                take_mask_short=take_mask_va_short,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            logrets_va_ls = np.log(eq_va_ls).diff().fillna(0.0)

                            fold_side_results.append(('long',       eq_tr_long,  eq_va_long,  logrets_va_long))
                            fold_side_results.append(('short',      eq_tr_short, eq_va_short, logrets_va_short))
                            fold_side_results.append(('long_short', eq_tr_ls,    eq_va_ls,    logrets_va_ls))


                        else:
                            # regression models: yhat on train & val
                            yhat_tr = model.predict(X_tr).astype(float)
                            yhat_va = model.predict(X_va).astype(float)
                            thr = 0.0

                            # LONG side (predict up)
                            take_mask_tr_long = yhat_tr >= thr
                            take_mask_va_long = yhat_va >= thr

                            eq_tr_long = eq_curve_from_long_only(
                                index=y_tr_reg.index,
                                future_dlog_series=y_tr_reg,
                                take_mask=take_mask_tr_long,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            eq_va_long = eq_curve_from_long_only(
                                index=y_va_reg.index,
                                future_dlog_series=y_va_reg,
                                take_mask=take_mask_va_long,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            logrets_va_long = np.log(eq_va_long).diff().fillna(0.0)

                            # SHORT side (predict down)
                            take_mask_tr_short = yhat_tr <= thr
                            take_mask_va_short = yhat_va <= thr

                            eq_tr_short = eq_curve_from_short_only(
                                index=y_tr_reg.index,
                                future_dlog_series=y_tr_reg,
                                take_mask=take_mask_tr_short,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            eq_va_short = eq_curve_from_short_only(
                                index=y_va_reg.index,
                                future_dlog_series=y_va_reg,
                                take_mask=take_mask_va_short,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            logrets_va_short = np.log(eq_va_short).diff().fillna(0.0)

                            # LONG/SHORT combined
                            eq_tr_ls = eq_curve_from_long_short(
                                index=y_tr_reg.index,
                                future_dlog_series=y_tr_reg,
                                take_mask_long=take_mask_tr_long,
                                take_mask_short=take_mask_tr_short,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            eq_va_ls = eq_curve_from_long_short(
                                index=y_va_reg.index,
                                future_dlog_series=y_va_reg,
                                take_mask_long=take_mask_va_long,
                                take_mask_short=take_mask_va_short,
                                holding_h=h,
                                in_bps=IN_BPS,
                                out_bps=OUT_BPS,
                            )
                            logrets_va_ls = np.log(eq_va_ls).diff().fillna(0.0)

                            fold_side_results.append(('long',       eq_tr_long,  eq_va_long,  logrets_va_long))
                            fold_side_results.append(('short',      eq_tr_short, eq_va_short, logrets_va_short))
                            fold_side_results.append(('long_short', eq_tr_ls,    eq_va_ls,    logrets_va_ls))


                        # now evaluate both long & short variants
                        for side, eq_tr, eq_va, logrets_va in fold_side_results:
                            if len(eq_va) < 2:
                                continue
                            

                            stats = perf_summary(eq_va, bars_per_year=BARS_PER_YEAR)
                            # quick hard filters BEFORE we do factor regression
                            if (
                                np.isnan(stats['ann_sharpe']) or
                                stats['ann_sharpe'] < MIN_VAL_SHARPE
                            ):
                                continue   # don't even bother with trends/factors

                            # train/OOS trend metrics
                            slope_tr, r2_tr = equity_trend_metrics(eq_tr)
                            slope_va, r2_va = equity_trend_metrics(eq_va)

                            trend_train_pass = (slope_tr > 0.0) and (r2_tr >= MIN_TREND_R2_TRAIN)
                            trend_val_pass   = (slope_va > 0.0) and (r2_va >= MIN_TREND_R2_VAL)

                            # Factor regression on validation period
                            factor_res = factor_regression_daily(
                                strategy_logrets_15m=logrets_va,
                                factor_daily=factor_1D
                            )

                            alpha = factor_res['alpha'] if factor_res else np.nan
                            alpha_t = factor_res['alpha_t'] if factor_res else np.nan
                            r2 = factor_res['r2'] if factor_res else np.nan
                            beta_mkt = (
                                factor_res['betas'].get('MKT', np.nan)
                                if factor_res and 'MKT' in factor_res['betas'].index
                                else np.nan
                            )

                            passes = (
                                (stats['ann_sharpe'] is not np.nan and stats['ann_sharpe'] >= MIN_VAL_SHARPE) and
                                (not np.isnan(beta_mkt) and abs(beta_mkt) <= MAX_MKT_BETA) and
                                (alpha > 0) and
                                (not np.isnan(r2) and r2 <= MAX_FACTOR_R2)
                            )

                            meta = {
                                'ticker': tk,
                                'session': session_name,
                                'h_mode': h_mode,
                                'h': h,
                                'model_type': mt,
                                'side': side,  # 'long' or 'short'
                                'deploy_model_type': mtype,
                                'fold': fid,
                                'train_start': tr_s,
                                'train_end': tr_e,
                                'val_start': va_s,
                                'val_end': va_e,
                                'sharpe_val': stats['ann_sharpe'],
                                'total_return_val': stats['total_return'],
                                'max_dd_val': stats['max_dd'],
                                'alpha_val': alpha,
                                'alpha_t_val': alpha_t,
                                'beta_mkt_val': beta_mkt,
                                'factor_r2_val': r2,
                                'passes_gates': passes,
                                'trend_slope_tr': slope_tr,
                                'trend_r2_tr': r2_tr,
                                'trend_slope_va': slope_va,
                                'trend_r2_va': r2_va,
                                'trend_train_pass': trend_train_pass,
                                'trend_val_pass': trend_val_pass,
                            }
                            ticker_session_h_results.append(meta)
                            all_fold_results_debug.append(meta)

                # aggregate across folds & keep only strategies that pass consistently
                if ticker_session_h_results:
                    df_res = pd.DataFrame(ticker_session_h_results)
                    now_ts = GLOBAL_END  # or pd.Timestamp("2025-11-17", tz=GLOBAL_END.tz)

                    grouped = df_res.groupby(['ticker','session','h_mode','h','model_type','side'])
                    for (g_tk, g_session, g_hmode, g_h, g_mt, g_side), sub in grouped:
                        if len(sub) < 2:
                            continue

                        # --- 1) fold midpoint in time (use validation window) ---
                        val_start = pd.to_datetime(sub['val_start'])
                        val_end   = pd.to_datetime(sub['val_end'])
                        mid_ts = val_start + (val_end - val_start) / 2

                        # --- 2) recency in YEARS, not days ---
                        years_from_now = (now_ts - mid_ts).dt.days.astype(float) / 365.25
                        years_from_now = np.clip(years_from_now, 0.0, None)  # guard against negatives

                        # --- 3) recency weights: 1 / (1 + years) ---
                        raw_w = 1.0 / (1.0 + years_from_now)

                        if (not np.isfinite(raw_w).any()) or raw_w.sum() == 0:
                            w = np.ones(len(sub)) / len(sub)
                        else:
                            w = raw_w / raw_w.sum()

                        # --- 4) weighted fold aggregation ---
                        passes_float   = sub['passes_gates'].astype(float)
                        sharpe_float   = sub['sharpe_val'].astype(float)
                        alpha_float    = sub['alpha_val'].astype(float)

                        trend_tr_pass_float = sub['trend_train_pass'].astype(float)
                        trend_va_pass_float = sub['trend_val_pass'].astype(float)

                        pass_rate          = np.average(passes_float,         weights=w)
                        mean_sharpe        = np.average(sharpe_float,         weights=w)
                        train_trend_rate   = np.average(trend_tr_pass_float,  weights=w)
                        val_trend_rate     = np.average(trend_va_pass_float,  weights=w)

                        alpha_median = np.median(alpha_float)
                        alpha_pass   = (alpha_float >= alpha_median).astype(float)
                        alpha_pass_w = np.average(alpha_pass, weights=w)

                        if (
                            pass_rate       >= 0.5 and
                            mean_sharpe     >= MIN_VAL_SHARPE and
                            alpha_pass_w    >= 0.5 and
                            train_trend_rate >= MIN_TREND_PASS_RATE and
                            val_trend_rate   >= MIN_TREND_PASS_RATE
                        ):
                            all_strategies.append({
                                'ticker': g_tk,
                                'session': g_session,
                                'h_mode': g_hmode,
                                'h': g_h,
                                'model_type': g_mt,
                                'side': g_side,
                                'mean_sharpe_val': mean_sharpe,
                                'pass_rate': pass_rate,
                                'train_trend_rate': train_trend_rate,
                                'val_trend_rate': val_trend_rate,
                                'feature_cols': feature_cols,
                            })

print(f"\nTotal candidate strategies that passed WFCV + factor + trend gates: {len(all_strategies)}")
df_debug = pd.DataFrame(all_fold_results_debug)
print(df_debug[['sharpe_val', 'alpha_t_val', 'beta_mkt_val', 'factor_r2_val',
                'trend_slope_tr', 'trend_r2_tr', 'trend_slope_va', 'trend_r2_va']].describe())


# %%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Build debug DataFrame with alpha / beta / sharpe
df_debug = pd.DataFrame(all_fold_results_debug)

# Keep only finite rows for the metrics we care about
df_plot = (
    df_debug
    .replace([np.inf, -np.inf], np.nan)
    .dropna(subset=['alpha_val', 'beta_mkt_val', 'sharpe_val'])
    .copy()
)

# -------------------------------------------------
# Build a combined score of alpha + Sharpe
# -------------------------------------------------
# z-scores (guard against zero std)
alpha_mean, alpha_std = df_plot['alpha_val'].mean(), df_plot['alpha_val'].std(ddof=1)
sharpe_mean, sharpe_std = df_plot['sharpe_val'].mean(), df_plot['sharpe_val'].std(ddof=1)

df_plot['alpha_z']  = (df_plot['alpha_val']  - alpha_mean)  / (alpha_std  if alpha_std  > 0 else 1.0)
df_plot['sharpe_z'] = (df_plot['sharpe_val'] - sharpe_mean) / (sharpe_std if sharpe_std > 0 else 1.0)

# equal-weight combo; tweak 0.5/0.5 if you want
df_plot['score_combo'] = 0.5 * df_plot['alpha_z'] + 0.5 * df_plot['sharpe_z']

# Top 100 by combined score
top100 = df_plot.sort_values('score_combo', ascending=False).head(100)

# =========================
# 1) Alpha vs Beta (MKT) – top 100 by combo
# =========================
plt.figure(figsize=(7, 5))
plt.scatter(top100['beta_mkt_val'], top100['alpha_val'], s=20, alpha=0.7)
plt.axhline(0, color='gray', linewidth=1, linestyle='--')
plt.axvline(0, color='gray', linewidth=1, linestyle='--')
plt.xlabel("Beta vs MKT")
plt.ylabel("Alpha")
plt.title("Top 100 (by alpha+Sharpe score): Alpha vs Market Beta")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =========================
# 2) Alpha vs Sharpe – top 100 by combo
# =========================
plt.figure(figsize=(7, 5))
plt.scatter(top100['sharpe_val'], top100['alpha_val'], s=20, alpha=0.7)
plt.axhline(0, color='gray', linewidth=1, linestyle='--')
plt.xlabel("Validation Sharpe")
plt.ylabel("Alpha")
plt.title("Top 100 (by alpha+Sharpe score): Alpha vs Sharpe")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =========================
# 3) Top 20 strategies by alpha (with metrics)
# =========================
top20_alpha = (
    df_debug
    .replace([np.inf, -np.inf], np.nan)
    .dropna(subset=['alpha_val'])
    .sort_values('alpha_val', ascending=False)
    .head(20)
)

cols_to_show = [
    'ticker', 'session', 'h_mode', 'h', 'model_type', 'side',
    'sharpe_val', 'alpha_val', 'alpha_t_val',
    'beta_mkt_val', 'factor_r2_val'
]

# add whichever of these exists
if 'pass_rate' in top20_alpha.columns:
    cols_to_show.append('pass_rate')
if 'passes_gates' in top20_alpha.columns:
    cols_to_show.append('passes_gates')

print("\nTop 20 strategies by alpha:")
print(top20_alpha[cols_to_show].to_string(index=False))


# %%
# helper: refit and generate strategy 15m logreturns for a given strategy config
def generate_strategy_logrets_for_period(strategy_cfg,
                                         df_full, X_full, cols,
                                         start_date, end_date):
    tk         = strategy_cfg['ticker']
    session    = strategy_cfg['session']
    h_mode     = strategy_cfg['h_mode']
    h          = strategy_cfg['h']
    model_type = strategy_cfg['model_type']
    feat_cols  = strategy_cfg['feature_cols']
    side       = strategy_cfg.get('side', 'long')  # 'long', 'short', or 'long_short'
    if side == 'long_short':
        # return empty Series so caller just ignores this strategy
        return pd.Series(dtype=float)

    # session slice
    t_start, t_end = SESSION_WINDOWS[session]
    df_sess = df_full.between_time(t_start, t_end)
    if df_sess.empty:
        return pd.Series(dtype=float)

    X_sess = X_full.reindex(df_sess.index).ffill()

    # multi-h targets
    h_list = HORIZON_CONFIGS[h_mode]['h_list']
    y_multi = future_dlog_multi(df_sess, cols, h_list=h_list)
    y_reg = y_multi[f'y_reg_h{h}']

    data = pd.concat([X_sess[feat_cols], y_reg.rename('y_reg')], axis=1)
    data = data[np.isfinite(data['y_reg'])]
    if data.empty:
        return pd.Series(dtype=float)

    # train/test split: train up to 2023-12-31, evaluate [start_date, end_date]
    tz = data.index.tz
    split_date = pd.Timestamp("2023-12-31").tz_localize(tz)

    df_train = data.loc[:split_date]
    df_test  = data.loc[start_date:end_date]

    if df_train.empty or df_test.empty:
        return pd.Series(dtype=float)

    X_tr = df_train[feat_cols].fillna(0.0)
    y_tr_reg = df_train['y_reg'].astype(float)
    y_tr_cls = (y_tr_reg > 0).astype(int)

    X_te = df_test[feat_cols].fillna(0.0)
    y_te_reg = df_test['y_reg'].astype(float)

    model, mtype = build_model(model_type)
    y_tr = y_tr_cls if mtype == 'logistic_regression' else y_tr_reg
    model.fit(X_tr, y_tr)

    # build BOTH long and short masks
    if mtype == 'logistic_regression':
        proba_te = model.predict_proba(X_te)[:, 1]
        thr = 0.5
        take_mask_long  = proba_te >= thr
        take_mask_short = proba_te <= (1.0 - thr)
    else:
        yhat_te = model.predict(X_te).astype(float)
        thr = 0.0
        take_mask_long  = yhat_te >= thr
        take_mask_short = yhat_te <= thr

    # equity curve by side
    if side == 'long':
        eq_te = eq_curve_from_long_only(
            index=y_te_reg.index,
            future_dlog_series=y_te_reg,
            take_mask=take_mask_long,
            holding_h=h,
            in_bps=IN_BPS,
            out_bps=OUT_BPS,
        )
    elif side == 'short':
        eq_te = eq_curve_from_short_only(
            index=y_te_reg.index,
            future_dlog_series=y_te_reg,
            take_mask=take_mask_short,
            holding_h=h,
            in_bps=IN_BPS,
            out_bps=OUT_BPS,
        )
    elif side == 'long_short':
        print('skipping long short')
        return None
       #eq_te = eq_curve_from_long_short(
            #index=y_te_reg.index,
            #future_dlog_series=y_te_reg,
            #take_mask_long=take_mask_long,
            #take_mask_short=take_mask_short,
            #holding_h=h,
            #in_bps=IN_BPS,
            #out_bps=OUT_BPS,
        #)
    else:
        raise ValueError(f"Unknown side: {side}")

    logrets_te = np.log(eq_te).diff().fillna(0.0)
    return logrets_te



# Build per-strategy daily returns for 2024 & 2025
strategy_daily_rets_2024 = {}
strategy_daily_rets_2025 = {}
from tqdm.auto import tqdm


for s_cfg in tqdm(all_strategies, desc="Generating MVO inputs", total=len(all_strategies)):
    tk      = s_cfg['ticker']
    session = s_cfg['session']
    h_mode  = s_cfg['h_mode']
    h       = s_cfg['h']
    mt      = s_cfg['model_type']
    side    = s_cfg.get('side', 'long')
    

    df_full, cols = loaded[tk]
    sigs = build_signals(df_full, cols)
    X_full = add_price_features(df_full, cols)
    for name, s in sigs.items():
        X_full[f'{name}__15m'] = s.astype('int8')

    # unified name for strategy (include side)
    strat_name = f"{tk}_{session}_{h_mode}_h{h}_{mt}_{side}"

    # generate 15m logrets 2024 & 2025
    tz = df_full.index.tz
    start_2024 = pd.Timestamp("2024-01-01").tz_localize(tz)
    end_2024   = pd.Timestamp("2024-12-31").tz_localize(tz)
    start_2025 = pd.Timestamp("2025-01-01").tz_localize(tz)
    end_2025   = min(pd.Timestamp("2025-12-31").tz_localize(tz), df_full.index.max())

    logrets_2024 = generate_strategy_logrets_for_period(
        s_cfg, df_full, X_full, cols, start_2024, end_2024
    )
    logrets_2025 = generate_strategy_logrets_for_period(
        s_cfg, df_full, X_full, cols, start_2025, end_2025
    )

    if len(logrets_2024) < 50 or len(logrets_2025) < 20:
        continue

    # daily simple returns
    strat_daily_2024 = (np.exp(logrets_2024.resample('1D').sum()) - 1.0).rename(strat_name)
    strat_daily_2025 = (np.exp(logrets_2025.resample('1D').sum()) - 1.0).rename(strat_name)

    strategy_daily_rets_2024[strat_name] = strat_daily_2024
    strategy_daily_rets_2025[strat_name] = strat_daily_2025

# combine into DataFrames
if not strategy_daily_rets_2024 or not strategy_daily_rets_2025:
    raise RuntimeError("No strategies with sufficient 2024/2025 data.")

daily_2024 = pd.concat(strategy_daily_rets_2024.values(), axis=1).dropna(how='all')
daily_2025 = pd.concat(strategy_daily_rets_2025.values(), axis=1).dropna(how='all')

# align columns intersection only
common_strats = sorted(set(daily_2024.columns) & set(daily_2025.columns))
daily_2024 = daily_2024[common_strats].dropna(how='all')
daily_2025 = daily_2025[common_strats].dropna(how='all')

print(f"Strategies in 2024/2025 intersection: {len(common_strats)}")
print(common_strats[:10])



# %%
from sklearn.covariance import LedoitWolf
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform

# =========================
# Ledoit-Wolf shrinkage MVO on 2024
# =========================
R_2024 = daily_2024.dropna()
mu_2024 = R_2024.mean().values  # daily mean
lw = LedoitWolf().fit(R_2024.values)
Sigma_2024 = lw.covariance_

# unconstrained max-Sharpe: w ∝ Σ^{-1} μ
try:

    inv_Sigma = np.linalg.inv(Sigma_2024)
except np.linalg.LinAlgError:
    inv_Sigma = np.linalg.pinv(Sigma_2024)

w_raw = inv_Sigma @ mu_2024
w_raw = np.maximum(w_raw, 0.0)
if w_raw.sum() == 0:
    # fallback to equal-weight
    w_mvo = np.ones_like(w_raw) / len(w_raw)
else:
    w_mvo = w_raw / w_raw.sum()

weights_mvo = pd.Series(w_mvo, index=R_2024.columns, name='weight_mvo')
print("\nShrinkage MVO weights (2024 training):")
print(weights_mvo.sort_values(ascending=False).head(20))

# =========================
# Hierarchical Risk Parity (HRP) on 2024
# =========================

def correl_dist(corr):
    """
    López de Prado distance: d_ij = sqrt(0.5 * (1 - ρ_ij))
    """
    return np.sqrt(0.5 * (1.0 - corr))

def get_quasi_diag(link):
    """
    Quasi-diagonalization to get the order of clustered items.
    link: scipy linkage matrix
    returns: list of indices (ints) representing order
    """
    link = link.astype(int)

    # start with two children of the last merge
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]  # total number of original items

    while sort_ix.max() >= num_items:
        # double space index to insert children in between
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)

        # find entries which refer to merged clusters (>= num_items)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index              # positions in sort_ix
        j = df0.values - num_items # row indices in linkage matrix

        # left child
        sort_ix[i] = link[j, 0]

        # right child (FIXED: remove .values)
        df1 = pd.Series(link[j, 1], index=i + 1)

        # combine and re-sort indices
        sort_ix = pd.concat([sort_ix, df1]).sort_index()

    return sort_ix.tolist()


def get_cluster_var(cov, cluster_items):
    """
    Cluster variance: w' Σ w with inverse-variance weights within cluster.
    cov: full covariance matrix (np.array)
    cluster_items: list of indices in this cluster
    """
    cov_sub = cov[np.ix_(cluster_items, cluster_items)]
    # inverse-variance weights
    ivp = 1.0 / np.diag(cov_sub)
    ivp = ivp / ivp.sum()
    var = ivp @ cov_sub @ ivp
    return float(var)

def hrp_allocation(cov, ordered_indices):
    """
    Recursive bisection HRP allocation.
    cov: covariance matrix (np.array)
    ordered_indices: list of ints, order from quasi-diagonalization
    returns: pd.Series of weights (summing to 1) indexed by ordered_indices
    """
    w = pd.Series(1.0, index=ordered_indices)
    clusters = [ordered_indices]

    while len(clusters) > 0:
        cluster = clusters.pop(0)
        if len(cluster) <= 1:
            continue

        # split cluster into two halves
        split = len(cluster) // 2
        c1 = cluster[:split]
        c2 = cluster[split:]

        clusters.extend([c1, c2])

        var1 = get_cluster_var(cov, c1)
        var2 = get_cluster_var(cov, c2)

        # allocate inversely proportional to variance
        alpha1 = 1.0 - var1 / (var1 + var2)
        alpha2 = 1.0 - alpha1

        w[c1] *= alpha1
        w[c2] *= alpha2

    # normalize to 1
    return w / w.sum()

# Correlation & distance
corr_2024 = np.corrcoef(R_2024.values.T)
dist = correl_dist(corr_2024)

# condensed distance for linkage
dist_condensed = squareform(dist, checks=False)

# hierarchical clustering (single linkage is standard for HRP)
link = sch.linkage(dist_condensed, method='single')

# quasi-diagonalized order of strategies
sort_ix = get_quasi_diag(link)
cols_ordered = R_2024.columns[sort_ix]

# HRP allocation in that ordered space
w_hrp_ordered = hrp_allocation(Sigma_2024, sort_ix)

# map back to full column index
weights_hrp = pd.Series(0.0, index=R_2024.columns, name='weight_hrp')
weights_hrp[cols_ordered] = w_hrp_ordered.values

print("\nHRP weights (2024 training):")
print(weights_hrp.sort_values(ascending=False).head(20))

# =========================
# Apply weights (MVO / EW / HRP) to 2024 & 2025 daily strategy returns
# =========================
R_2024 = daily_2024.dropna()
R_2025 = daily_2025.dropna()

# Use same universe for all portfolios
cols_universe = weights_mvo.index

R_2024_w = daily_2024[cols_universe].fillna(0.0)
R_2025_w = daily_2025[cols_universe].fillna(0.0)

# ----- MVO portfolio -----
port_daily_2024_mvo = (R_2024_w @ weights_mvo).rename('portfolio_mvo')
port_daily_2025_mvo = (R_2025_w @ weights_mvo).rename('portfolio_mvo')

# ----- Equal-weight portfolio -----
n_strats = len(cols_universe)
w_eq = pd.Series(1.0 / n_strats, index=cols_universe, name='weight_eq')

port_daily_2024_eq = (R_2024_w @ w_eq).rename('portfolio_eq')
port_daily_2025_eq = (R_2025_w @ w_eq).rename('portfolio_eq')

# ----- HRP portfolio -----
# Reindex HRP weights to the same universe (they already match, but just in case)
w_hrp = weights_hrp.reindex(cols_universe).fillna(0.0)
w_hrp = w_hrp / w_hrp.sum()  # ensure sums to 1

port_daily_2024_hrp = (R_2024_w @ w_hrp).rename('portfolio_hrp')
port_daily_2025_hrp = (R_2025_w @ w_hrp).rename('portfolio_hrp')

# Equity curves
eq_port_2024_mvo = (1 + port_daily_2024_mvo).cumprod()
eq_port_2025_mvo = (1 + port_daily_2025_mvo).cumprod()

eq_port_2024_eq = (1 + port_daily_2024_eq).cumprod()
eq_port_2025_eq = (1 + port_daily_2025_eq).cumprod()

eq_port_2024_hrp = (1 + port_daily_2024_hrp).cumprod()
eq_port_2025_hrp = (1 + port_daily_2025_hrp).cumprod()

eq_mkt_2024 = (1 + factor_1D['MKT'].reindex(eq_port_2024_mvo.index).fillna(0.0)).cumprod()
eq_mkt_2025 = (1 + factor_1D['MKT'].reindex(eq_port_2025_mvo.index).fillna(0.0)).cumprod()

# =========================
# Plot 2024 (train) and 2025 (OOS) portfolio vs market
# =========================
plt.figure(figsize=(10, 10))

# 2024 in-sample
plt.subplot(2, 1, 1)
plt.plot(eq_port_2024_mvo.index, eq_port_2024_mvo.values, label='MVO (2024, train)')
plt.plot(eq_port_2024_eq.index,  eq_port_2024_eq.values,  label='Equal-Weight (2024, train)', alpha=0.8)
plt.plot(eq_port_2024_hrp.index, eq_port_2024_hrp.values, label='HRP (2024, train)', alpha=0.8)
plt.plot(eq_mkt_2024.index,      eq_mkt_2024.values,      label='Market (MKT)', alpha=0.7)
plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title("2024 In-Sample: MVO vs EQ vs HRP vs Market (log scale)")

# 2025 out-of-sample
plt.subplot(2, 1, 2)
plt.plot(eq_port_2025_mvo.index, eq_port_2025_mvo.values, label='MVO (2025, OOS)')
plt.plot(eq_port_2025_eq.index,  eq_port_2025_eq.values,  label='Equal-Weight (2025, OOS)', alpha=0.8)
plt.plot(eq_port_2025_hrp.index, eq_port_2025_hrp.values, label='HRP (2025, OOS)', alpha=0.8)
plt.plot(eq_mkt_2025.index,      eq_mkt_2025.values,      label='Market (MKT)', alpha=0.7)
plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title("2025 Out-of-Sample: MVO vs EQ vs HRP vs Market (log scale)")

plt.tight_layout()
plt.show()

# =========================
# 2025 Portfolio performance stats
# =========================
eq_port_2025_mvo_full = eq_port_2025_mvo  # just for naming clarity
eq_port_2025_eq_full  = eq_port_2025_eq
eq_port_2025_hrp_full = eq_port_2025_hrp

port_stats_2025_mvo = perf_summary(eq_port_2025_mvo_full, bars_per_year=TRADING_DAYS_Y)
port_stats_2025_eq  = perf_summary(eq_port_2025_eq_full,  bars_per_year=TRADING_DAYS_Y)
port_stats_2025_hrp = perf_summary(eq_port_2025_hrp_full, bars_per_year=TRADING_DAYS_Y)

print("\n2025 Portfolio performance (MVO):")
for k, v in port_stats_2025_mvo.items():
    print(f"  {k}: {v:.4f}")

print("\n2025 Portfolio performance (Equal-Weight):")
for k, v in port_stats_2025_eq.items():
    print(f"  {k}: {v:.4f}")

print("\n2025 Portfolio performance (HRP):")
for k, v in port_stats_2025_hrp.items():
    print(f"  {k}: {v:.4f}")


# %%
from scipy.spatial.distance import squareform
import scipy.cluster.hierarchy as sch

MAX_TICKERS = 20           # number of stocks you want in the portfolio
MAX_STRATS_PER_TICKER = 10  # max strategies per ticker per month

# =========================
# Rolling Ledoit-Wolf MVO (6M/7M train → 1M test, post-hoc prune)
# =========================

# Combine 2024 + 2025 into a single daily return panel
R_all = pd.concat([daily_2024, daily_2025]).sort_index()
R_all = R_all[common_strats].dropna(how='all')

# Monthly start dates over the available window
month_starts = pd.date_range(
    start=R_all.index.min().normalize(),
    end=R_all.index.max().normalize(),
    freq='MS'
)

window_train_months = 9 # 6–7M lookback
test_months = 1

# Three rolling portfolios
port_daily_mvo = pd.Series(0.0, index=R_all.index)
port_daily_hrp = pd.Series(0.0, index=R_all.index)
port_daily_eq  = pd.Series(0.0, index=R_all.index)

# store weights per method
weights_by_period_mvo = {}
weights_by_period_hrp = {}
weights_by_period_eq  = {}
tickers_by_period     = {}

# rounding diagnostics (for MVO only, as before)
rounding_log = []
rounding_impact_log = []

leverage = 1
portfolio_value = 100000 

for i in range(window_train_months, len(month_starts)):
    train_start = month_starts[i - window_train_months]
    train_end   = month_starts[i] - pd.Timedelta(days=1)

    test_start = month_starts[i]
    if i + test_months < len(month_starts):
        test_end = month_starts[i + test_months] - pd.Timedelta(days=1)
    else:
        # last, possibly partial month → go up to last available date
        test_end = R_all.index.max()

    train = R_all.loc[train_start:train_end].dropna(how='all')
    test  = R_all.loc[test_start:test_end].dropna(how='all')

    # require enough data in train + non-empty test
    if train.shape[0] < 60 or test.empty:
        continue

    # -----------------------------
    # 1) Ledoit-Wolf MVO on ALL strategies
    # -----------------------------
    lw = LedoitWolf().fit(train.values)
    Sigma = lw.covariance_
    mu    = train.mean().values  # daily mean

    # unconstrained max-Sharpe: w ∝ Σ^{-1} μ, long-only, normalized
    try:
        inv_Sigma = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        inv_Sigma = np.linalg.pinv(Sigma)

    w_raw = inv_Sigma @ mu
    w_raw = np.maximum(w_raw, 0.0)

    if w_raw.sum() == 0:
        w = np.ones_like(w_raw) / len(w_raw)
    else:
        w = w_raw / w_raw.sum()

    w_series = pd.Series(w, index=train.columns, name=f"w_{test_start.date()}")

    # -----------------------------
    # 2) Aggregate weights to ticker-level
    # -----------------------------
    ticker_weights = {}
    for col, w_i in w_series.items():
        tk = col.split('_')[0]   # ticker = prefix before first "_"
        ticker_weights[tk] = ticker_weights.get(tk, 0.0) + float(w_i)

    # sort tickers by total weight (descending)
    ticker_sorted = sorted(ticker_weights.items(), key=lambda x: x[1], reverse=True)

    # pick top MAX_TICKERS (or fewer if not enough)
    keep_tickers = [tk for tk, _ in ticker_sorted[:MAX_TICKERS]]
    if len(keep_tickers) == 0:
        continue

    tickers_by_period[test_start] = keep_tickers

    # -----------------------------
    # 3) Per-ticker cap: keep only top K strategies per ticker
    # -----------------------------
    w_df = w_series.to_frame("w")
    w_df["ticker"] = w_df.index.to_series().str.split("_").str[0]

    # restrict to chosen tickers
    w_df = w_df[w_df["ticker"].isin(keep_tickers)]
    if w_df.empty:
        continue

    w_df["rank_in_ticker"] = w_df.groupby("ticker")["w"].rank(
        method="first", ascending=False
    )

    keep_strat_index = w_df.index[w_df["rank_in_ticker"] <= MAX_STRATS_PER_TICKER]

    # zero out everything else
    w_filtered = w_series.where(w_series.index.isin(keep_strat_index), 0.0)

    # renormalize
    if w_filtered.sum() > 0:
        w_filtered = w_filtered / w_filtered.sum()
    else:
        w_filtered = w_series / w_series.sum()

    w_filtered.name = f"w_{test_start.date()}"

    # Base test returns matrix (for all methods on same universe)
    test_w_base = test[w_filtered.index].fillna(0.0)

    # =============================
    # 3a) MVO: enforce integer-ish short rounding (your existing logic)
    # =============================
    adjusted_weights = {}

    # daily close price for the rebalance date: last close BEFORE test_start
    rebalance_day = test_start - pd.Timedelta(days=1)
    close_t = close_df.asof(rebalance_day)  # Series: TICKER → close_t

    for strat, w_i in w_filtered.items():
        ticker = strat.split('_')[0]
        close_price = close_t.get(ticker, np.nan)

        # If no price -> keep as-is
        if pd.isna(close_price):
            adjusted_weights[strat] = w_i
            continue

        name_lower = strat.lower()
        is_short = ("short" in name_lower or "long" in name_lower)

        if not is_short:
            adjusted_weights[strat] = w_i
            continue

        # ====== Short rounding logic ======
        dollars = w_i * portfolio_value
        shares = dollars / close_price

        shares_int = np.round(shares)  # nearest whole share
        w_new = (shares_int * close_price) / portfolio_value

        adjusted_weights[strat] = float(w_new)

        if not np.isclose(shares_int, shares):
            rounding_log.append({
                "test_start": test_start.date(),
                "strategy": strat,
                "ticker": ticker,
                "close_price": float(close_price),
                "w_before": float(w_i),
                "w_after": float(w_new),
                "shares_before": float(shares),
                "shares_int": float(shares_int),
                "delta_weight": float(w_new - w_i),
            })

    w_adj_mvo = pd.Series(adjusted_weights, index=w_filtered.index)

    if w_adj_mvo.sum() > 0:
        w_adj_mvo = w_adj_mvo / w_adj_mvo.sum()
    else:
        w_adj_mvo = w_filtered / w_filtered.sum()

    # Portfolio returns BEFORE rounding (diagnostics)
    port_before = (test_w_base @ w_filtered)
    port_after_mvo = (test_w_base @ w_adj_mvo) * leverage

    total_before = (1.0 + port_before).prod()
    total_after  = (1.0 + port_after_mvo).prod()
    rounding_impact_log.append({
        "test_start": test_start.date(),
        "days": int(len(port_after_mvo)),
        "total_return_before": float(total_before - 1.0),
        "total_return_after": float(total_after - 1.0),
        "delta_total_return": float(total_after - total_before),
        "mean_ret_before": float(port_before.mean()),
        "mean_ret_after": float(port_after_mvo.mean()),
        "delta_mean_ret": float(port_after_mvo.mean() - port_before.mean()),
    })

    weights_by_period_mvo[test_start] = w_adj_mvo
    port_daily_mvo.loc[test_w_base.index] = port_after_mvo.values

        # =============================
    # 3b) HRP weights on SAME PRUNED UNIVERSE
    # =============================
    train_pruned = train[keep_strat_index].dropna(how='all')

    if train_pruned.shape[1] > 1:
        # Correlation / covariance
        corr = train_pruned.corr()
        cov  = train_pruned.cov()

        # --- Clean covariance: kill NaNs / infs and ensure positive diagonal ---
        cov = cov.replace([np.inf, -np.inf], np.nan)
        # if an entire column is NaN, zero it out (will be handled by fallback anyway)
        cov = cov.fillna(0.0)

        # force strictly positive diagonal (avoid zero-variance blowups)
        for col in cov.columns:
            if cov.loc[col, col] <= 0:
                cov.loc[col, col] = 1e-8

        cov_values = cov.values

        # distance matrix from correlation
        corr_values = corr.fillna(0.0).values
        dist = np.sqrt(0.5 * (1 - corr_values))
        dist_condensed = squareform(dist, checks=False)

        link = sch.linkage(dist_condensed, method='single')
        sort_ix = get_quasi_diag(link)  # helper you defined

        cols_ordered = cov.columns[sort_ix]
        cov_ordered  = cov.loc[cols_ordered, cols_ordered].values

        # --- HRP allocation in ordered space ---
        w_hrp_ordered = hrp_allocation(cov_ordered, sort_ix)
        w_hrp_ordered = np.asarray(w_hrp_ordered, dtype=float)

        # --- Safety: if HRP produced NaN/inf or non-positive sum, fallback to 1/n ---
        if (not np.all(np.isfinite(w_hrp_ordered))) or (w_hrp_ordered.sum() <= 0):
            n_keep = len(keep_strat_index)
            w_hrp_series = pd.Series(1.0 / n_keep, index=train_pruned.columns)
        else:
            w_hrp_series = pd.Series(w_hrp_ordered, index=cols_ordered)
            # normalize again just to be safe
            s = w_hrp_series.sum()
            if s > 0:
                w_hrp_series /= s
            else:
                n_keep = len(keep_strat_index)
                w_hrp_series = pd.Series(1.0 / n_keep, index=train_pruned.columns)

        # expand back to full w_filtered index with zeros elsewhere
        w_hrp_full = w_filtered * 0.0
        w_hrp_full.loc[w_hrp_series.index] = w_hrp_series

    else:
        # Fallback: if only 1 asset, HRP == 1/n
        w_hrp_full = w_filtered.copy()

    if w_hrp_full.sum() > 0:
        w_hrp_full = w_hrp_full / w_hrp_full.sum()

    weights_by_period_hrp[test_start] = w_hrp_full

    # HRP portfolio for this month
    port_hrp_month = (test_w_base @ w_hrp_full) * leverage
    port_daily_hrp.loc[test_w_base.index] = port_hrp_month.values


    # =============================
    # 3c) Equal-weight on SAME PRUNED UNIVERSE (1/n)
    # =============================
    n_keep = len(keep_strat_index)
    if n_keep > 0:
        w_eq = pd.Series(1.0 / n_keep, index=keep_strat_index)
        w_eq_full = w_filtered * 0.0
        w_eq_full.loc[w_eq.index] = w_eq
    else:
        # degenerate fallback: use w_filtered
        w_eq_full = w_filtered.copy()

    if w_eq_full.sum() > 0:
        w_eq_full = w_eq_full / w_eq_full.sum()

    weights_by_period_eq[test_start] = w_eq_full

    port_eq_month = (test_w_base @ w_eq_full) * leverage
    port_daily_eq.loc[test_w_base.index] = port_eq_month.values

# =========================
# Trim leading zero periods for each portfolio
# =========================
def trim_leading_zeros(s):
    nz = s != 0.0
    if nz.any():
        return s.loc[nz.idxmax():]
    return s

port_daily_mvo = trim_leading_zeros(port_daily_mvo)
port_daily_hrp = trim_leading_zeros(port_daily_hrp)
port_daily_eq  = trim_leading_zeros(port_daily_eq)

# Align indices (in case they differ by a few days at the front)
common_idx = port_daily_mvo.index.union(port_daily_hrp.index).union(port_daily_eq.index)
port_daily_mvo = port_daily_mvo.reindex(common_idx).fillna(0.0)
port_daily_hrp = port_daily_hrp.reindex(common_idx).fillna(0.0)
port_daily_eq  = port_daily_eq.reindex(common_idx).fillna(0.0)

# =========================
# Build equity curves and compare to market
# =========================
eq_port_mvo = (1 + port_daily_mvo).cumprod()
eq_port_hrp = (1 + port_daily_hrp).cumprod()
eq_port_eq  = (1 + port_daily_eq).cumprod()

eq_mkt = (1 + factor_1D['MKT'].reindex(eq_port_mvo.index).fillna(0.0)).cumprod()

plt.figure(figsize=(10, 6))
plt.plot(eq_port_mvo.index, eq_port_mvo.values, label='Rolling MVO (pruned + rounding)')
plt.plot(eq_port_hrp.index, eq_port_hrp.values, label='Rolling HRP (same universe)', alpha=0.9)
plt.plot(eq_port_eq.index,  eq_port_eq.values,  label='Rolling 1/n (same universe)', alpha=0.9)
plt.plot(eq_mkt.index,      eq_mkt.values,      label='Market (MKT)', alpha=0.7)
plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title("Rolling 6–7M → 1M: MVO vs HRP vs 1/n vs Market (log scale)")
plt.tight_layout()
plt.show()

# =========================
# Performance stats over the whole rolling period
# =========================
stats_mvo = perf_summary(eq_port_mvo, bars_per_year=TRADING_DAYS_Y)
stats_hrp = perf_summary(eq_port_hrp, bars_per_year=TRADING_DAYS_Y)
stats_eq  = perf_summary(eq_port_eq,  bars_per_year=TRADING_DAYS_Y)

print("\nRolling portfolio performance:")
print("MVO (pruned + rounding):")
for k, v in stats_mvo.items():
    print(f"  {k}: {v:.4f}")

print("\nHRP (same pruned universe):")
for k, v in stats_hrp.items():
    print(f"  {k}: {v:.4f}")

print("\nEqual-Weight 1/n (same pruned universe):")
for k, v in stats_eq.items():
    print(f"  {k}: {v:.4f}")


# %%
import statsmodels.api as sm

# =========================
# Alpha / Beta vs Market
# =========================

# Align portfolio daily returns with daily market factor
reg_df = pd.concat(
    [
        port_daily_eq.rename("port_ret"),
        factor_1D["MKT"].reindex(port_daily_eq.index).rename("mkt_ret")
    ],
    axis=1
).dropna()

Y = reg_df["port_ret"]          # portfolio simple returns
X = sm.add_constant(reg_df["mkt_ret"])  # add intercept for alpha
model = sm.OLS(Y, X).fit()

alpha_daily = model.params["const"]
beta_mkt    = model.params["mkt_ret"]

alpha_t = model.tvalues["const"]
beta_t  = model.tvalues["mkt_ret"]

# Annualize alpha assuming TRADING_DAYS_Y trading days per year
alpha_annual = (1 + alpha_daily)**TRADING_DAYS_Y - 1

print("==== CAPM Regression: Portfolio vs MKT ====")
print(f"Daily alpha:  {alpha_daily:.6f}")
print(f"Annual alpha:{alpha_annual:.4%}")
print(f"Beta (MKT):  {beta_mkt:.4f}")
print(f"t(alpha):    {alpha_t:.3f}")
print(f"t(beta):     {beta_t:.3f}")
print(f"R^2:         {model.rsquared:.4f}")

# If you want the full regression table:
# print(model.summary())


# %%
import numpy as np
import pandas as pd

# Build from your existing debug list
df_debug = pd.DataFrame(all_fold_results_debug)

# Clean up infinities
df_clean = df_debug.replace([np.inf, -np.inf], np.nan)

group_keys = ['ticker', 'session', 'h_mode', 'h', 'model_type', 'side']

# ---------- Top strategies by validation Sharpe ----------
df_sharpe = (
    df_clean
    .dropna(subset=['sharpe_val'])
    .groupby(group_keys, as_index=False)
    .agg({
        'sharpe_val': 'median',
        'alpha_val': 'median',
        'beta_mkt_val': 'median',
        'factor_r2_val': 'median'
    })
    .sort_values('sharpe_val', ascending=False)
)

top_sharpe = df_sharpe.head(20)

cols_to_show = [
    'ticker', 'session', 'h_mode', 'h', 'model_type', 'side',
    'sharpe_val', 'alpha_val', 'beta_mkt_val', 'factor_r2_val'
]

top_sharpe[cols_to_show].to_latex(
    'top_strategies_by_sharpe.tex',
    index=False,
    float_format='%.3f'
)

# ---------- Top strategies by factor alpha ----------
df_alpha = (
    df_clean
    .dropna(subset=['alpha_val'])
    .groupby(group_keys, as_index=False)
    .agg({
        'alpha_val': 'median',
        'sharpe_val': 'median',
        'beta_mkt_val': 'median',
        'factor_r2_val': 'median'
    })
    .sort_values('alpha_val', ascending=False)
)

top_alpha = df_alpha.head(20)

top_alpha[cols_to_show].to_latex(
    'top_strategies_by_alpha.tex',
    index=False,
    float_format='%.3f'
)

print("Saved LaTeX tables:")
print("  - top_strategies_by_sharpe.tex")
print("  - top_strategies_by_alpha.tex")


# %%



