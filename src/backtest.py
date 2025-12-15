"""
Backtest Module
===============

Performance metrics and equity curve analysis utilities.

DEFENSIBILITY NOTE:
------------------
All metrics are computed on realized returns, not label returns.
Use with equity curves from the execution module for accurate results.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple

from . import config


def perf_summary(
    eq: pd.Series,
    bars_per_year: int = None,
    risk_free_rate: float = 0.0
) -> Dict[str, float]:
    """
    Compute comprehensive performance metrics for an equity curve.
    
    Args:
        eq: Equity curve series (starts at 1.0 typically)
        bars_per_year: Number of bars per year for annualization
                       Default: config.BARS_PER_YEAR for 15m data
        risk_free_rate: Annual risk-free rate (default: 0)
        
    Returns:
        Dict with performance metrics:
        - total_return: Total cumulative return
        - CAGR: Compound annual growth rate
        - max_dd: Maximum drawdown (negative value)
        - ann_sharpe: Annualized Sharpe ratio
        - vol_ann: Annualized volatility
        - calmar: Calmar ratio (CAGR / |max_dd|)
        - sortino: Sortino ratio (using downside deviation)
    """
    if bars_per_year is None:
        bars_per_year = config.BARS_PER_YEAR
        
    if len(eq) < 2:
        return {
            'total_return': np.nan,
            'CAGR': np.nan,
            'max_dd': np.nan,
            'ann_sharpe': np.nan,
            'vol_ann': np.nan,
            'calmar': np.nan,
            'sortino': np.nan,
        }
    
    # Total return
    total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    
    # Log returns for statistics
    dlog = np.diff(np.log(eq.values))
    
    # Mean and std of bar returns
    mu = np.mean(dlog) if len(dlog) else np.nan
    sd = np.std(dlog, ddof=1) if len(dlog) else np.nan
    
    # Annualized Sharpe
    rf_per_bar = risk_free_rate / bars_per_year
    sharpe = (mu - rf_per_bar) / sd * np.sqrt(bars_per_year) if (sd and sd > 0) else np.nan
    
    # Annualized volatility
    vol_ann = sd * np.sqrt(bars_per_year) if (sd and sd > 0) else np.nan
    
    # Maximum drawdown
    rolling_max = pd.Series(eq).cummax().values
    dd = (eq.values / rolling_max - 1.0).min()
    
    # CAGR
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1.0 if years > 0 else np.nan
    
    # Calmar ratio
    calmar = cagr / abs(dd) if dd != 0 else np.nan
    
    # Sortino ratio (downside deviation)
    negative_rets = dlog[dlog < 0]
    downside_std = np.std(negative_rets, ddof=1) if len(negative_rets) > 1 else np.nan
    sortino = (mu - rf_per_bar) / downside_std * np.sqrt(bars_per_year) if (downside_std and downside_std > 0) else np.nan
    
    return {
        'total_return': float(total_ret),
        'CAGR': float(cagr),
        'max_dd': float(dd),
        'ann_sharpe': float(sharpe),
        'vol_ann': float(vol_ann),
        'calmar': float(calmar) if not np.isnan(calmar) else np.nan,
        'sortino': float(sortino) if not np.isnan(sortino) else np.nan,
    }


def equity_trend_metrics(eq: pd.Series) -> Tuple[float, float]:
    """
    Fit linear trend to log equity curve and return slope and R².
    
    Used to enforce "consistently going up" filters on strategies.
    A high R² indicates smooth, consistent returns rather than
    a few lucky trades.
    
    Args:
        eq: Equity curve series
        
    Returns:
        Tuple of (slope, R²)
        - slope: Daily growth rate (in log terms)
        - R²: Goodness of fit (1.0 = perfect linear growth)
        
    Example:
        >>> slope, r2 = equity_trend_metrics(equity_curve)
        >>> if slope > 0 and r2 > 0.3:
        ...     print("Consistent upward trend")
    """
    eq = pd.Series(eq).dropna()
    
    if len(eq) < 20:
        return np.nan, np.nan
    
    y = np.log(eq.values)
    x = np.arange(len(eq), dtype=float)
    
    # Linear fit
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = intercept + slope * x
    
    # R² calculation
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    
    return float(slope), float(r2)


def compute_drawdown_series(eq: pd.Series) -> pd.Series:
    """
    Compute drawdown series from equity curve.
    
    Args:
        eq: Equity curve series
        
    Returns:
        Drawdown series (values between -1 and 0)
    """
    rolling_max = eq.cummax()
    drawdown = eq / rolling_max - 1.0
    return drawdown


def compute_underwater_periods(eq: pd.Series) -> pd.DataFrame:
    """
    Identify underwater periods (drawdown episodes).
    
    Args:
        eq: Equity curve series
        
    Returns:
        DataFrame with columns: start, end, duration, depth
    """
    dd = compute_drawdown_series(eq)
    
    # Find periods where drawdown < 0
    in_dd = (dd < 0).astype(int)
    starts = (in_dd.diff() == 1)
    ends = (in_dd.diff() == -1)
    
    periods = []
    start_idx = None
    
    for i, (is_start, is_end) in enumerate(zip(starts, ends)):
        if is_start:
            start_idx = i
        if is_end and start_idx is not None:
            period_dd = dd.iloc[start_idx:i]
            periods.append({
                'start': eq.index[start_idx],
                'end': eq.index[i],
                'duration_bars': i - start_idx,
                'max_depth': period_dd.min(),
            })
            start_idx = None
    
    return pd.DataFrame(periods)


def compute_monthly_returns(eq: pd.Series) -> pd.Series:
    """
    Compute monthly returns from equity curve.
    
    Args:
        eq: Equity curve series
        
    Returns:
        Monthly return series
    """
    monthly_eq = eq.resample('ME').last()
    monthly_ret = monthly_eq.pct_change()
    return monthly_ret.dropna()


def compute_annual_returns(eq: pd.Series) -> pd.Series:
    """
    Compute annual returns from equity curve.
    
    Args:
        eq: Equity curve series
        
    Returns:
        Annual return series
    """
    annual_eq = eq.resample('YE').last()
    annual_ret = annual_eq.pct_change()
    return annual_ret.dropna()


def compute_rolling_sharpe(
    eq: pd.Series,
    window_bars: int = None,
    bars_per_year: int = None
) -> pd.Series:
    """
    Compute rolling Sharpe ratio.
    
    Args:
        eq: Equity curve series
        window_bars: Rolling window size (default: 252 * bars_per_day)
        bars_per_year: Bars per year for annualization
        
    Returns:
        Rolling Sharpe ratio series
    """
    if bars_per_year is None:
        bars_per_year = config.BARS_PER_YEAR
        
    if window_bars is None:
        window_bars = bars_per_year // 4  # Quarterly window
    
    logrets = np.log(eq).diff()
    
    rolling_mean = logrets.rolling(window_bars).mean()
    rolling_std = logrets.rolling(window_bars).std()
    
    rolling_sharpe = rolling_mean / rolling_std * np.sqrt(bars_per_year)
    
    return rolling_sharpe


def compare_strategies(
    equity_curves: Dict[str, pd.Series],
    bars_per_year: int = None
) -> pd.DataFrame:
    """
    Compare multiple strategies side by side.
    
    Args:
        equity_curves: Dict of strategy_name -> equity_curve
        bars_per_year: Bars per year for annualization
        
    Returns:
        DataFrame with performance metrics for each strategy
    """
    if bars_per_year is None:
        bars_per_year = config.BARS_PER_YEAR
        
    results = []
    
    for name, eq in equity_curves.items():
        metrics = perf_summary(eq, bars_per_year)
        slope, r2 = equity_trend_metrics(eq)
        
        results.append({
            'strategy': name,
            **metrics,
            'trend_slope': slope,
            'trend_r2': r2,
        })
    
    return pd.DataFrame(results).set_index('strategy')


def compute_information_ratio(
    strategy_eq: pd.Series,
    benchmark_eq: pd.Series,
    bars_per_year: int = None
) -> float:
    """
    Compute Information Ratio relative to a benchmark.
    
    IR = (strategy_return - benchmark_return) / tracking_error
    
    Args:
        strategy_eq: Strategy equity curve
        benchmark_eq: Benchmark equity curve
        bars_per_year: Bars per year for annualization
        
    Returns:
        Annualized Information Ratio
    """
    if bars_per_year is None:
        bars_per_year = config.BARS_PER_YEAR
    
    # Align series
    common_idx = strategy_eq.index.intersection(benchmark_eq.index)
    strat = strategy_eq.loc[common_idx]
    bench = benchmark_eq.loc[common_idx]
    
    # Compute returns
    strat_ret = np.log(strat).diff().dropna()
    bench_ret = np.log(bench).diff().dropna()
    
    # Active return
    active_ret = strat_ret - bench_ret
    
    # Information ratio
    te = active_ret.std()
    if te == 0 or np.isnan(te):
        return np.nan
        
    ir = active_ret.mean() / te * np.sqrt(bars_per_year)
    
    return float(ir)


def compute_beta_alpha(
    strategy_returns: pd.Series,
    market_returns: pd.Series,
    bars_per_year: int = None
) -> Tuple[float, float, float]:
    """
    Compute CAPM beta and alpha.
    
    Args:
        strategy_returns: Strategy return series (simple or log)
        market_returns: Market return series
        bars_per_year: Bars per year for alpha annualization
        
    Returns:
        Tuple of (alpha, beta, r_squared)
    """
    if bars_per_year is None:
        bars_per_year = config.BARS_PER_YEAR
    
    # Align series
    common_idx = strategy_returns.index.intersection(market_returns.index)
    y = strategy_returns.loc[common_idx].dropna()
    x = market_returns.loc[common_idx].dropna()
    
    common = y.index.intersection(x.index)
    y = y.loc[common]
    x = x.loc[common]
    
    if len(y) < 20:
        return np.nan, np.nan, np.nan
    
    # Simple linear regression
    x_mean = x.mean()
    y_mean = y.mean()
    
    cov_xy = ((x - x_mean) * (y - y_mean)).mean()
    var_x = ((x - x_mean) ** 2).mean()
    
    beta = cov_xy / var_x if var_x > 0 else np.nan
    alpha = y_mean - beta * x_mean
    
    # R²
    y_pred = alpha + beta * x
    ss_res = ((y - y_pred) ** 2).sum()
    ss_tot = ((y - y_mean) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    
    # Annualize alpha
    alpha_annual = alpha * bars_per_year
    
    return float(alpha_annual), float(beta), float(r2)

