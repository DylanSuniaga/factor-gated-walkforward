"""
Execution Module
================

Next-bar execution engine with cost modeling and trade statistics.

DEFENSIBILITY CRITICAL:
----------------------
This module implements realistic trade execution that eliminates
same-bar lookahead bias:

1. NEXT-BAR EXECUTION:
   - If a signal is generated at bar t, we enter at OPEN(t+1)
   - We exit at OPEN(t+h) for holding horizon h
   - This prevents using close[t] to enter at close[t] (unrealistic)
   
2. COST MODEL:
   - Uses round-trip cost in basis points (rt_cost_bps)
   - Applied as a deduction from trade returns
   - Stress-test with multiple cost levels for robustness
   
3. NON-OVERLAPPING TRADES:
   - If we enter at bar i with horizon h, next trade at i+h earliest
   - Prevents overcounting returns from overlapping trades
   
4. TURNOVER METRICS:
   - Compute trades per day for capacity analysis
   - High turnover strategies face higher real-world costs

The old implementation computed returns as log(close[t+h]/close[t]),
which implicitly assumes:
- Entry at close[t] (impossible - you see the signal after the close)
- No spread/slippage
- Zero transaction costs

This module fixes all of these issues.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

from . import config


@dataclass
class TradeStats:
    """Statistics for a set of trades."""
    n_trades: int
    trades_per_day: float
    avg_holding_bars: float
    total_bars: int
    trade_pct: float  # Percentage of bars with active position


def trade_logret_next_open(
    open_prices: pd.Series,
    entry_index: int,
    h: int,
    side: int,
    rt_cost_bps: float = config.DEFAULT_RT_COST_BPS
) -> float:
    """
    Compute log return for a single trade with next-bar open execution.
    
    DEFENSIBILITY CRITICAL:
    ----------------------
    - Entry at OPEN(t+1) where t is the signal bar (entry_index)
    - Exit at OPEN(t+1+h) = OPEN(t+h+1) for horizon h
    - Cost applied as round-trip basis points deduction
    
    This eliminates same-bar lookahead:
    - Signal at close[t] -> enter at open[t+1] (next bar)
    - Hold for h bars -> exit at open[t+h+1]
    
    Args:
        open_prices: Series of open prices with DatetimeIndex
        entry_index: Integer position index where signal is generated
        h: Holding horizon in bars
        side: Trade direction (+1 for long, -1 for short)
        rt_cost_bps: Round-trip cost in basis points
        
    Returns:
        Log return of the trade (after costs)
        Returns np.nan if trade cannot be executed (out of bounds)
        
    Example:
        >>> # Signal at bar 100, hold for 16 bars, go long
        >>> logret = trade_logret_next_open(open_prices, 100, 16, side=+1)
    """
    n = len(open_prices)
    
    # Entry at next bar open
    entry_bar = entry_index + 1
    # Exit at entry + h bars (which is signal + h + 1)
    exit_bar = entry_bar + h
    
    # Check bounds
    if entry_bar >= n or exit_bar >= n:
        return np.nan
    
    # Get prices
    entry_price = open_prices.iloc[entry_bar]
    exit_price = open_prices.iloc[exit_bar]
    
    if pd.isna(entry_price) or pd.isna(exit_price) or entry_price <= 0:
        return np.nan
    
    # Gross log return (before costs)
    gross_logret = np.log(exit_price / entry_price)
    
    # Apply direction
    gross_logret = side * gross_logret
    
    # Apply round-trip cost
    # Convert bps to decimal: 10 bps = 0.0010
    rt_cost_decimal = rt_cost_bps / 10000.0
    
    # Convert log return to simple, subtract cost, convert back to log
    gross_simple = np.exp(gross_logret) - 1.0
    net_simple = gross_simple - rt_cost_decimal
    
    # Clip to prevent log of negative
    net_simple = np.clip(net_simple, -0.9999, None)
    net_logret = np.log1p(net_simple)
    
    return net_logret


def compute_trade_logrets_vectorized(
    open_prices: pd.Series,
    take_mask: np.ndarray,
    h: int,
    side: int,
    rt_cost_bps: float = config.DEFAULT_RT_COST_BPS
) -> pd.Series:
    """
    Compute log returns for all trades indicated by take_mask using next-bar execution.
    
    This is a vectorized version that computes trade returns for all signal bars
    at once, but does NOT enforce non-overlapping (that's done in equity curve).
    
    Args:
        open_prices: Series of open prices
        take_mask: Boolean mask indicating signal bars
        h: Holding horizon in bars
        side: Trade direction (+1 for long, -1 for short)
        rt_cost_bps: Round-trip cost in basis points
        
    Returns:
        Series with log returns at each signal bar (NaN elsewhere)
    """
    n = len(open_prices)
    logrets = pd.Series(np.nan, index=open_prices.index)
    
    # Entry at next bar, exit at entry + h
    entry_bars = np.arange(n) + 1  # entry_bar = signal_bar + 1
    exit_bars = entry_bars + h     # exit_bar = entry_bar + h
    
    # Valid trades: where we have data for entry and exit
    valid = (entry_bars < n) & (exit_bars < n) & take_mask
    
    if not valid.any():
        return logrets
    
    # Get prices for valid trades
    valid_entry_bars = entry_bars[valid]
    valid_exit_bars = exit_bars[valid]
    
    entry_prices = open_prices.iloc[valid_entry_bars].values
    exit_prices = open_prices.iloc[valid_exit_bars].values
    
    # Compute gross log returns
    gross_logrets = np.log(exit_prices / entry_prices)
    
    # Apply direction
    gross_logrets = side * gross_logrets
    
    # Apply cost
    rt_cost_decimal = rt_cost_bps / 10000.0
    gross_simple = np.exp(gross_logrets) - 1.0
    net_simple = gross_simple - rt_cost_decimal
    net_simple = np.clip(net_simple, -0.9999, None)
    net_logrets = np.log1p(net_simple)
    
    # Assign to output at SIGNAL bar indices (not entry bar)
    signal_indices = np.where(valid)[0]
    logrets.iloc[signal_indices] = net_logrets
    
    return logrets


def eq_curve_nonoverlap_from_trade_logrets(
    index: pd.DatetimeIndex,
    trade_logrets: pd.Series,
    take_mask: np.ndarray,
    h: int
) -> pd.Series:
    """
    Build equity curve from trade log returns with non-overlapping execution.
    
    DEFENSIBILITY CRITICAL:
    ----------------------
    Enforces non-overlapping trades: if we take a trade at bar i,
    we skip bars i+1 through i+h-1 before considering another trade.
    
    This prevents:
    - Overcounting returns from overlapping positions
    - Unrealistic position sizing (100% capital per trade)
    
    Args:
        index: DatetimeIndex for the equity curve
        trade_logrets: Series of trade log returns at signal bars
        take_mask: Boolean mask of signal bars
        h: Holding horizon (used to determine skip period)
        
    Returns:
        Equity curve series (starts at 1.0)
        
    Example:
        >>> trade_logrets = compute_trade_logrets_vectorized(...)
        >>> eq = eq_curve_nonoverlap_from_trade_logrets(
        ...     index, trade_logrets, take_mask, h=16
        ... )
    """
    n = len(index)
    mask = np.asarray(take_mask, dtype=bool)
    logrets_arr = trade_logrets.reindex(index).fillna(0.0).values
    
    # Build non-overlapping log return series
    eq_logrets = np.zeros(n, dtype=float)
    i = 0
    
    while i < n:
        if mask[i] and not np.isnan(logrets_arr[i]):
            # Take this trade
            eq_logrets[i] = logrets_arr[i]
            # Skip next h-1 bars (trade occupies bars i through i+h-1)
            i += h
        else:
            i += 1
    
    # Build equity curve
    cum_logret = np.cumsum(eq_logrets)
    eq = np.exp(cum_logret)
    
    return pd.Series(eq, index=index)


def eq_curve_from_signals_next_open(
    open_prices: pd.Series,
    take_mask: np.ndarray,
    h: int,
    side: int,
    rt_cost_bps: float = config.DEFAULT_RT_COST_BPS
) -> pd.Series:
    """
    Complete equity curve from signals using next-bar open execution.
    
    This is the main function for building realistic equity curves.
    Combines:
    1. Next-bar open execution
    2. Cost modeling
    3. Non-overlapping trades
    
    Args:
        open_prices: Series of open prices
        take_mask: Boolean mask of signal bars
        h: Holding horizon
        side: +1 for long, -1 for short
        rt_cost_bps: Round-trip cost in basis points
        
    Returns:
        Equity curve series (starts at 1.0)
    """
    # Compute trade log returns
    trade_logrets = compute_trade_logrets_vectorized(
        open_prices, take_mask, h, side, rt_cost_bps
    )
    
    # Build equity curve with non-overlapping
    eq = eq_curve_nonoverlap_from_trade_logrets(
        open_prices.index, trade_logrets, take_mask, h
    )
    
    return eq


def eq_curve_long_short_next_open(
    open_prices: pd.Series,
    take_mask_long: np.ndarray,
    take_mask_short: np.ndarray,
    h: int,
    rt_cost_bps: float = config.DEFAULT_RT_COST_BPS
) -> pd.Series:
    """
    Build equity curve for a long/short strategy with next-bar execution.
    
    At each bar, we can go long, short, or stay flat.
    Non-overlapping: if we take any trade at bar i, skip to bar i+h.
    
    Args:
        open_prices: Series of open prices
        take_mask_long: Boolean mask for long signals
        take_mask_short: Boolean mask for short signals
        h: Holding horizon
        rt_cost_bps: Round-trip cost in basis points
        
    Returns:
        Equity curve series
    """
    n = len(open_prices)
    index = open_prices.index
    
    mask_long = np.asarray(take_mask_long, dtype=bool)
    mask_short = np.asarray(take_mask_short, dtype=bool)
    
    # Compute trade log returns for both sides
    logrets_long = compute_trade_logrets_vectorized(
        open_prices, mask_long, h, side=+1, rt_cost_bps=rt_cost_bps
    ).fillna(0.0).values
    
    logrets_short = compute_trade_logrets_vectorized(
        open_prices, mask_short, h, side=-1, rt_cost_bps=rt_cost_bps
    ).fillna(0.0).values
    
    # Build non-overlapping equity curve
    eq_logrets = np.zeros(n, dtype=float)
    i = 0
    
    while i < n:
        took_trade = False
        
        # Long takes priority if both signals
        if mask_long[i] and not mask_short[i] and logrets_long[i] != 0:
            eq_logrets[i] = logrets_long[i]
            took_trade = True
        elif mask_short[i] and not mask_long[i] and logrets_short[i] != 0:
            eq_logrets[i] = logrets_short[i]
            took_trade = True
        
        if took_trade:
            i += h
        else:
            i += 1
    
    cum_logret = np.cumsum(eq_logrets)
    eq = np.exp(cum_logret)
    
    return pd.Series(eq, index=index)


def trade_stats_from_mask(
    index: pd.DatetimeIndex,
    take_mask: np.ndarray,
    h: int
) -> TradeStats:
    """
    Compute trade statistics from a signal mask.
    
    Accounts for non-overlapping trades: after taking a trade at bar i,
    the next trade can only be at bar i+h.
    
    Args:
        index: DatetimeIndex of the data
        take_mask: Boolean mask of signal bars
        h: Holding horizon
        
    Returns:
        TradeStats with trade count and frequency metrics
    """
    n = len(index)
    mask = np.asarray(take_mask, dtype=bool)
    
    # Count actual trades (non-overlapping)
    n_trades = 0
    bars_in_trade = 0
    i = 0
    
    while i < n:
        if mask[i]:
            n_trades += 1
            bars_in_trade += min(h, n - i)  # Bars occupied by this trade
            i += h
        else:
            i += 1
    
    # Compute metrics
    total_bars = n
    
    # Trading days in the period
    if len(index) > 0:
        n_days = (index.max() - index.min()).days
        if n_days <= 0:
            n_days = 1
    else:
        n_days = 1
    
    trading_days = max(1, n_days * 252 / 365)  # Approximate trading days
    trades_per_day = n_trades / trading_days if trading_days > 0 else 0
    
    # Average holding period (should be close to h)
    avg_holding = h if n_trades > 0 else 0
    
    # Percentage of bars with active position
    trade_pct = bars_in_trade / total_bars * 100 if total_bars > 0 else 0
    
    return TradeStats(
        n_trades=n_trades,
        trades_per_day=trades_per_day,
        avg_holding_bars=avg_holding,
        total_bars=total_bars,
        trade_pct=trade_pct
    )


def get_logrets_from_eq_curve(eq: pd.Series) -> pd.Series:
    """
    Extract log returns from an equity curve.
    
    Args:
        eq: Equity curve series
        
    Returns:
        Log return series
    """
    return np.log(eq).diff().fillna(0.0)


# =============================================================================
# LEGACY COMPATIBILITY FUNCTIONS
# =============================================================================
# These replicate the old behavior for comparison, but should NOT be used
# for defensible backtesting.

def eq_curve_from_logrets_legacy(
    index: pd.DatetimeIndex,
    logrets: np.ndarray
) -> pd.Series:
    """
    Legacy: Build equity curve from log returns.
    
    DEPRECATED: This assumes close-to-close execution which is unrealistic.
    Use eq_curve_from_signals_next_open() instead.
    """
    leq = np.cumsum(pd.Series(logrets, index=index).fillna(0.0))
    eq = np.exp(leq)
    return eq / eq.iloc[0] if len(eq) else eq


def eq_curve_from_long_only_legacy(
    index: pd.DatetimeIndex,
    future_dlog_series: pd.Series,
    take_mask: np.ndarray,
    holding_h: int,
    in_bps: float = 0,
    out_bps: float = 0
) -> pd.Series:
    """
    Legacy: Long-only equity curve using close-to-close returns.
    
    DEPRECATED: This assumes close-to-close execution which is unrealistic.
    The `future_dlog_series` directly uses future close prices as PnL,
    which creates lookahead bias.
    
    Use eq_curve_from_signals_next_open() instead.
    """
    y = future_dlog_series.reindex(index)
    mask = pd.Series(take_mask, index=index).astype(bool)
    
    rt_cost = (in_bps + out_bps) / 1e4
    gross_simple = np.exp(y) - 1.0
    net_simple = gross_simple - rt_cost
    net_simple = np.clip(net_simple, -0.9999, None)
    net_log = np.log1p(net_simple).values
    
    logrets = np.zeros(len(index), dtype=float)
    i = 0
    n = len(index)
    
    while i < n:
        if mask.iloc[i]:
            logrets[i] = net_log[i]
            i += holding_h
        else:
            i += 1
    
    return eq_curve_from_logrets_legacy(index, logrets)

