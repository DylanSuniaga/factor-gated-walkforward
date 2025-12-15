"""
Features Module
===============

Technical indicators and feature engineering for the quant pipeline.
Includes all standard TA indicators plus custom features.

DEFENSIBILITY NOTE:
------------------
- All features use only PAST data (no lookahead bias)
- Expanding windows use shift(1) where needed
- Volatility regimes use historical-only statistics
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional

from . import config


# =============================================================================
# BASIC TECHNICAL INDICATORS
# =============================================================================

def ema(s: pd.Series, span: int) -> pd.Series:
    """
    Exponential Moving Average.
    
    Args:
        s: Price series
        span: EMA span (period)
        
    Returns:
        EMA series
    """
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    """
    Simple Moving Average.
    
    Args:
        s: Price series
        n: Window length
        
    Returns:
        SMA series
    """
    return s.rolling(n, min_periods=n).mean()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """
    True Range: max of (high-low, |high-prev_close|, |low-prev_close|).
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        
    Returns:
        True Range series
    """
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """
    Average True Range.
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        n: ATR period (default: 14)
        
    Returns:
        ATR series
    """
    return true_range(high, low, close).rolling(n, min_periods=n).mean()


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """
    Relative Strength Index.
    
    Args:
        close: Close price series
        length: RSI period (default: 14)
        
    Returns:
        RSI series (0-100)
    """
    d = close.diff()
    gain = d.clip(lower=0)
    loss = -d.clip(upper=0)
    
    avg_gain = gain.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
    
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def stochastic(
    high: pd.Series, 
    low: pd.Series, 
    close: pd.Series, 
    k: int = 14, 
    d: int = 3
) -> tuple:
    """
    Stochastic Oscillator (%K and %D).
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        k: %K period (default: 14)
        d: %D smoothing period (default: 3)
        
    Returns:
        Tuple of (pct_k, pct_d) series
    """
    ll = low.rolling(k, min_periods=k).min()
    hh = high.rolling(k, min_periods=k).max()
    pct_k = (close - ll) / (hh - ll) * 100.0
    pct_d = pct_k.rolling(d, min_periods=d).mean()
    return pct_k, pct_d


def macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> tuple:
    """
    MACD (Moving Average Convergence Divergence).
    
    Args:
        close: Close price series
        fast: Fast EMA period (default: 12)
        slow: Slow EMA period (default: 26)
        sig: Signal line period (default: 9)
        
    Returns:
        Tuple of (macd_line, signal_line, histogram)
    """
    macd_line = ema(close, fast) - ema(close, slow)
    signal = ema(macd_line, sig)
    hist = macd_line - signal
    return macd_line, signal, hist


def keltner_channels(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    ema_len: int = 20,
    atr_len: int = 20,
    mul: float = 2.0
) -> tuple:
    """
    Keltner Channels.
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        ema_len: EMA period for midline (default: 20)
        atr_len: ATR period (default: 20)
        mul: ATR multiplier (default: 2.0)
        
    Returns:
        Tuple of (upper, mid, lower) bands
    """
    mid = ema(close, ema_len)
    rng = atr(high, low, close, atr_len)
    upper = mid + mul * rng
    lower = mid - mul * rng
    return upper, mid, lower


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> tuple:
    """
    Bollinger Bands.
    
    Args:
        close: Close price series
        n: SMA period (default: 20)
        k: Standard deviation multiplier (default: 2.0)
        
    Returns:
        Tuple of (upper, middle, lower, std_dev)
    """
    m = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return m + k * sd, m, m - k * sd, sd


def dmi_adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> tuple:
    """
    Directional Movement Index and ADX.
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series
        n: Period (default: 14)
        
    Returns:
        Tuple of (plus_di, minus_di, adx)
    """
    up = high.diff()
    dn = -low.diff()
    
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    
    tr = true_range(high, low, close)
    
    plus_di = 100 * pd.Series(plus_dm, index=close.index).ewm(alpha=1/n, adjust=False).mean() / \
              tr.ewm(alpha=1/n, adjust=False).mean()
    minus_di = 100 * pd.Series(minus_dm, index=close.index).ewm(alpha=1/n, adjust=False).mean() / \
               tr.ewm(alpha=1/n, adjust=False).mean()
    
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di)) * 100.0
    adx = dx.ewm(alpha=1/n, adjust=False).mean()
    
    return plus_di, minus_di, adx


# =============================================================================
# SIGNAL GENERATION
# =============================================================================

def build_signals(df: pd.DataFrame, cols: dict) -> Dict[str, pd.Series]:
    """
    Build trading signal features from OHLCV data.
    
    These are boolean signals based on technical conditions that can be
    used as features for ML models.
    
    Args:
        df: OHLCV DataFrame
        cols: Column mapping from infer_ohlcv_cols()
        
    Returns:
        Dict of signal_name -> boolean Series
    """
    OPEN, HIGH, LOW, CLOSE = cols['OPEN'], cols['HIGH'], cols['LOW'], cols['CLOSE']
    VOL = cols.get('VOL', None)
    
    close = df[CLOSE].astype(float)
    high = df[HIGH].astype(float)
    low = df[LOW].astype(float)
    
    sig = {}
    
    # 1) RSI touches
    r = rsi(close, 14)
    sig['rsi_touch_overbought_short'] = (r >= 70).fillna(False)
    sig['rsi_touch_oversold_long'] = (r <= 30).fillna(False)
    sig['2_period_rsi_touch_overbought_short'] = (r >= 90).fillna(False)
    sig['2_period_rsi_touch_oversold_long'] = (r >= 10).fillna(False)
    
    # 2) Stochastic cross
    K, D = stochastic(high, low, close, 14, 3)
    sig['stoch_cross_long'] = ((K.shift(1) < D.shift(1)) & (K >= D) & (K < 20)).fillna(False)
    sig['stoch_cross_short'] = ((K.shift(1) > D.shift(1)) & (K <= D) & (K > 80)).fillna(False)
    
    # 3) MACD cross
    m, s, h = macd(close)
    sig['macd_cross_long'] = ((m.shift(1) < s.shift(1)) & (m >= s)).fillna(False)
    sig['macd_cross_short'] = ((m.shift(1) > s.shift(1)) & (m <= s)).fillna(False)
    
    # 4) Keltner breakout
    ku, km, kl = keltner_channels(high, low, close)
    sig['keltner_breakout_long'] = (close > ku).fillna(False)
    sig['keltner_breakout_short'] = (close < kl).fillna(False)
    
    # 5) Bollinger mean reversion
    bu, bm, bl, _ = bollinger(close)
    sig['boll_mean_rev_long'] = (close < bl).fillna(False)
    sig['boll_mean_rev_short'] = (close > bu).fillna(False)
    
    # 6) EMA trend + ADX filter
    efast, eslow = ema(close, 12), ema(close, 26)
    _, _, adx_val = dmi_adx(high, low, close)
    sig['ema_trend_adx_long'] = ((efast > eslow) & (adx_val > 18)).fillna(False)
    sig['ema_trend_adx_short'] = ((efast < eslow) & (adx_val > 18)).fillna(False)
    
    # 7) 10-bar momentum
    roc10 = close.pct_change(10)
    sig['momentum_10_up_long'] = (roc10 > 0.02).fillna(False)
    sig['momentum_10_down_short'] = (roc10 < -0.02).fillna(False)
    
    # 8) SMA20 vs SMA50 cross
    sma20 = sma(close, 20)
    sma50 = sma(close, 50)
    sig['sma20_above_sma50_long'] = (sma20 > sma50).fillna(False)
    sig['sma20_below_sma50_short'] = (sma20 < sma50).fillna(False)
    
    # 9) 200-bar SMA
    sma200 = sma(close, 200)
    sig['close_above_sma200'] = (close > sma200).fillna(False)
    sig['close_below_sma200'] = (close < sma200).fillna(False)
    
    # 10) ADX strong trend filter
    sig['adx_strong_trend'] = (adx_val > 25).fillna(False)
    
    return {k: v.astype(bool) for k, v in sig.items()}


# =============================================================================
# PRICE FEATURES
# =============================================================================

def add_price_features(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """
    Add comprehensive price-based features to a DataFrame.
    
    DEFENSIBILITY NOTE:
    ------------------
    All features use ONLY past information. No lookahead bias.
    - Expanding stats use shift(1) so at time t we only see up to t-1
    - Daily-based features use previous day's data via shift(1)
    
    Args:
        df: OHLCV DataFrame
        cols: Column mapping from infer_ohlcv_cols()
        
    Returns:
        DataFrame with feature columns
    """
    CLOSE = cols['CLOSE']
    HIGH = cols['HIGH']
    LOW = cols['LOW']
    VOL = cols.get('VOL', None)
    
    close = df[CLOSE].astype(float)
    high = df[HIGH].astype(float)
    low = df[LOW].astype(float)
    idx = df.index
    
    out = pd.DataFrame(index=df.index)
    
    # --- Basic returns / price stats ---
    out['ret_1'] = np.log(close / close.shift(1))
    out['ret_4'] = np.log(close / close.shift(4))
    out['ret_16'] = np.log(close / close.shift(16))
    out['vol_20'] = close.pct_change().rolling(20).std()
    out['z_20'] = (close - close.rolling(20).mean()) / (close.rolling(20).std(ddof=0))
    
    # === Volatility regimes (NO LOOKAHEAD) ===
    vol20 = out['vol_20']
    # shift(1) so at time t we only see vol up to t-1
    vol20_past = vol20.shift(1)
    vol20_mean = vol20_past.expanding(min_periods=50).mean()
    vol20_std = vol20_past.expanding(min_periods=50).std(ddof=0)
    z_vol = (vol20_past - vol20_mean) / vol20_std
    out['vol20_zscore'] = z_vol
    
    # Regime thresholds
    LOW_TH = -0.5
    HIGH_TH = 0.5
    out['vol_regime_low'] = (z_vol <= LOW_TH).fillna(False)
    out['vol_regime_mid'] = ((z_vol > LOW_TH) & (z_vol < HIGH_TH)).fillna(False)
    out['vol_regime_high'] = (z_vol >= HIGH_TH).fillna(False)
    
    # === Time features ===
    out['time_of_day'] = idx.hour + idx.minute / 60.0
    out['day_of_week'] = idx.dayofweek
    out['month'] = idx.month
    out['quarter'] = idx.quarter
    
    # === Intraday high/low & VWAP ===
    day_key = idx.normalize()
    intraday_high = high.groupby(day_key).cummax()
    intraday_low = low.groupby(day_key).cummin()
    out['close_over_day_high'] = close / intraday_high
    out['close_over_day_low'] = close / intraday_low
    
    # VWAP-based features
    if VOL is not None and VOL in df.columns:
        vol = df[VOL].astype(float)
        pv = (close * vol).groupby(day_key).cumsum()
        v_cum = vol.groupby(day_key).cumsum()
        intraday_vwap = pv / v_cum
        out['dist_to_vwap'] = (close - intraday_vwap) / intraday_vwap
        out['vol_roll_20'] = vol.rolling(20, min_periods=5).mean()
        vol_mean_60 = vol.rolling(60, min_periods=20).mean()
        vol_std_60 = vol.rolling(60, min_periods=20).std(ddof=0)
        out['vol_z_60'] = (vol - vol_mean_60) / vol_std_60
    else:
        out['dist_to_vwap'] = np.nan
        out['vol_roll_20'] = np.nan
        out['vol_z_60'] = np.nan
    
    # === Range / spread features ===
    hl = high - low
    out['high_low'] = hl
    out['high_low_over_c'] = hl / close
    
    # === Up vs down bars in last 4 bars ===
    up = (out['ret_1'] > 0).astype(int)
    down = (out['ret_1'] < 0).astype(int)
    out['up_bars_4'] = up.rolling(4, min_periods=1).sum()
    out['down_bars_4'] = down.rolling(4, min_periods=1).sum()
    
    # === Time since last local high/low (past-only) ===
    LOOKBACK = 20
    past_max = high.shift(1).rolling(LOOKBACK, min_periods=1).max()
    past_min = low.shift(1).rolling(LOOKBACK, min_periods=1).min()
    is_new_high = high >= past_max
    is_new_low = low <= past_min
    
    def bars_since_last_event(mask: pd.Series) -> pd.Series:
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
        return pd.Series(out_arr, index=mask.index)
    
    out['bars_since_local_high'] = bars_since_last_event(is_new_high)
    out['bars_since_local_low'] = bars_since_last_event(is_new_low)
    
    # === Daily-based previous highs/lows ===
    daily_high = high.resample('1D').max()
    daily_low = low.resample('1D').min()
    
    # Previous 1 day
    prev1d_high_d = daily_high.shift(1)
    prev1d_low_d = daily_low.shift(1)
    
    # Previous 7 days
    prev7d_high_d = daily_high.shift(1).rolling(7, min_periods=1).max()
    prev7d_low_d = daily_low.shift(1).rolling(7, min_periods=1).min()
    
    # Previous 21 days (~1 month)
    prev1m_high_d = daily_high.shift(1).rolling(21, min_periods=1).max()
    prev1m_low_d = daily_low.shift(1).rolling(21, min_periods=1).min()
    
    # Map to intraday index
    prev1d_high = prev1d_high_d.reindex(idx, method='ffill')
    prev1d_low = prev1d_low_d.reindex(idx, method='ffill')
    prev7d_high = prev7d_high_d.reindex(idx, method='ffill')
    prev7d_low = prev7d_low_d.reindex(idx, method='ffill')
    prev1m_high = prev1m_high_d.reindex(idx, method='ffill')
    prev1m_low = prev1m_low_d.reindex(idx, method='ffill')
    
    # Distance features
    out['prev1d_high'] = prev1d_high
    out['prev1d_low'] = prev1d_low
    out['dist_close_prev1d_high_abs'] = close - prev1d_high
    out['dist_close_prev1d_low_abs'] = close - prev1d_low
    out['dist_close_prev1d_high_pct'] = (close - prev1d_high) / prev1d_high
    out['dist_close_prev1d_low_pct'] = (close - prev1d_low) / prev1d_low
    
    out['prev7d_high'] = prev7d_high
    out['prev7d_low'] = prev7d_low
    out['dist_close_prev7d_high_abs'] = close - prev7d_high
    out['dist_close_prev7d_low_abs'] = close - prev7d_low
    out['dist_close_prev7d_high_pct'] = (close - prev7d_high) / prev7d_high
    out['dist_close_prev7d_low_pct'] = (close - prev7d_low) / prev7d_low
    
    out['prev1m_high'] = prev1m_high
    out['prev1m_low'] = prev1m_low
    out['dist_close_prev1m_high_abs'] = close - prev1m_high
    out['dist_close_prev1m_low_abs'] = close - prev1m_low
    out['dist_close_prev1m_high_pct'] = (close - prev1m_high) / prev1m_high
    out['dist_close_prev1m_low_pct'] = (close - prev1m_low) / prev1m_low
    
    # === Daily close streaks ===
    daily_close = close.resample('1D').last()
    daily_ret = daily_close.pct_change()
    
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
    
    day_key = idx.normalize()
    down_map = three_down_d.astype(int).to_dict()
    up_map = three_up_d.astype(int).to_dict()
    out['three_down_days_prior'] = day_key.map(down_map).fillna(0).astype(int)
    out['three_up_days_prior'] = day_key.map(up_map).fillna(0).astype(int)
    
    return out


def future_dlog_multi(df: pd.DataFrame, cols: dict, h_list: list) -> pd.DataFrame:
    """
    Compute future log returns for multiple horizons.
    
    DEFENSIBILITY NOTE:
    ------------------
    These are LABELS/TARGETS only, not features!
    They use future data (shift(-h)) and must only be used for:
    1. Training targets
    2. Realized PnL calculation (never for features)
    
    For backtesting, use execution.trade_logret_next_open() instead,
    which properly models next-bar execution.
    
    Args:
        df: OHLCV DataFrame
        cols: Column mapping
        h_list: List of horizons (in bars)
        
    Returns:
        DataFrame with columns 'y_reg_h{h}' for each horizon
    """
    CLOSE = cols['CLOSE']
    c = df[CLOSE].astype(float)
    
    out = {}
    for h in h_list:
        out[f'y_reg_h{h}'] = np.log(c.shift(-h) / c)
        
    return pd.DataFrame(out, index=df.index)


def build_feature_matrix(
    df: pd.DataFrame,
    cols: dict,
    include_signals: bool = True
) -> pd.DataFrame:
    """
    Build complete feature matrix for a single ticker.
    
    Args:
        df: OHLCV DataFrame
        cols: Column mapping
        include_signals: Include boolean signal features
        
    Returns:
        Feature DataFrame
    """
    # Price features
    X = add_price_features(df, cols)
    
    # Boolean signals
    if include_signals:
        sigs = build_signals(df, cols)
        for name, s in sigs.items():
            X[f'{name}__15m'] = s.astype('int8')
    
    return X


def save_feature_matrix(
    X: pd.DataFrame,
    ticker: str,
    output_dir=None
) -> None:
    """
    Save feature matrix to parquet file.
    
    Args:
        X: Feature DataFrame
        ticker: Ticker symbol
        output_dir: Output directory (default: config.FEATURES_DIR)
    """
    if output_dir is None:
        output_dir = config.FEATURES_DIR
        
    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    X.to_parquet(output_dir / f'X_{ticker}.parquet')


def load_feature_matrix(ticker: str, input_dir=None) -> pd.DataFrame:
    """
    Load feature matrix from parquet file.
    
    Args:
        ticker: Ticker symbol
        input_dir: Input directory (default: config.FEATURES_DIR)
        
    Returns:
        Feature DataFrame
    """
    if input_dir is None:
        input_dir = config.FEATURES_DIR
        
    from pathlib import Path
    input_dir = Path(input_dir)
    
    return pd.read_parquet(input_dir / f'X_{ticker}.parquet')

