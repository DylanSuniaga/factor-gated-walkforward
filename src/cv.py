"""
Cross-Validation Module
=======================

Purged and embargoed walk-forward cross-validation for time series.

DEFENSIBILITY CRITICAL:
----------------------
This module implements proper leakage prevention for time series CV:

1. PURGE: Remove the last `purge_bars` from training set
   - Labels are h-bar forward returns: y[t] = log(close[t+h]/close[t])
   - If we train up to bar T, labels at T-h+1 through T "see" prices up to T
   - Purging removes bars where the label overlaps with validation period
   
2. EMBARGO: Skip the first `embargo_bars` of validation set
   - After purging, there's still potential feature leakage
   - Features at validation start may use data from training end
   - Embargo creates a gap to prevent this contamination

Standard walk-forward CV WITHOUT purge/embargo creates data leakage:
- Training on bar T uses label that includes close[T+h]
- Validation starting at T+1 uses close[T+h] in its early predictions
- This overstates out-of-sample performance

With purge_bars = embargo_bars = h (the horizon), leakage is eliminated.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass

from . import config


@dataclass
class FoldSpec:
    """Specification for a single CV fold."""
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    purge_bars: int
    embargo_bars: int


def make_walk_forward_folds(
    index: pd.DatetimeIndex,
    start_ts: pd.Timestamp,
    n_folds: int = 6,
    train_years: int = 1,
    val_months: int = 6
) -> List[Dict]:
    """
    Create walk-forward CV folds (legacy, no purge/embargo).
    
    DEPRECATED: Use make_purged_walk_forward_folds() instead.
    
    This is kept for backward compatibility with the original main.py.
    For new code, use the purged+embargo version.
    
    Args:
        index: DatetimeIndex of the data
        start_ts: Starting timestamp for first training window
        n_folds: Number of folds
        train_years: Training window length in years
        val_months: Validation window length in months
        
    Returns:
        List of fold dicts with train/val start/end timestamps
    """
    tz = index.tz
    start_ts = start_ts.tz_convert(tz) if start_ts.tz is not None else start_ts.tz_localize(tz)
    
    folds = []
    train_start = start_ts
    
    for k in range(n_folds):
        train_end = train_start + pd.DateOffset(years=train_years)
        val_start = train_end
        val_end = val_start + pd.DateOffset(months=val_months)
        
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
        
    return folds


def make_purged_walk_forward_folds(
    index: pd.DatetimeIndex,
    start_ts: pd.Timestamp,
    n_folds: int = 6,
    train_years: int = 1,
    val_months: int = 6,
    purge_bars: int = 0,
    embargo_bars: int = 0
) -> List[Dict]:
    """
    Create walk-forward CV folds with purge and embargo for leakage prevention.
    
    DEFENSIBILITY CRITICAL:
    ----------------------
    This function implements proper time series CV that prevents data leakage
    when using multi-bar forward returns as labels.
    
    For labels y[t] = log(close[t+h]/close[t]):
    - Set purge_bars = h to remove label lookahead from training
    - Set embargo_bars = h to prevent feature contamination in validation
    
    The fold structure is:
    
        |-------- TRAIN --------|-- PURGE --|-- EMBARGO --|---- VAL ----|
        train_start      train_end_adj                val_start_adj  val_end
    
    Args:
        index: DatetimeIndex of the data
        start_ts: Starting timestamp for first training window
        n_folds: Number of folds to create
        train_years: Training window length in years
        val_months: Validation window length in months
        purge_bars: Number of bars to remove from end of training set
                    (should equal horizon h to prevent label leakage)
        embargo_bars: Number of bars to skip at start of validation set
                      (should equal horizon h to prevent feature leakage)
                      
    Returns:
        List of fold dicts with keys:
        - fold: Fold number (1-indexed)
        - train_start: Training start timestamp
        - train_end: Original training end (before purge)
        - train_end_adj: Adjusted training end (after purge)
        - val_start: Original validation start
        - val_start_adj: Adjusted validation start (after embargo)
        - val_end: Validation end timestamp
        - purge_bars: Number of purge bars applied
        - embargo_bars: Number of embargo bars applied
        
    Example:
        >>> folds = make_purged_walk_forward_folds(
        ...     index=df.index,
        ...     start_ts=pd.Timestamp('2016-01-01'),
        ...     purge_bars=16,  # for 4-hour horizon (16 x 15min)
        ...     embargo_bars=16
        ... )
    """
    tz = index.tz
    if start_ts.tz is None:
        start_ts = start_ts.tz_localize(tz)
    else:
        start_ts = start_ts.tz_convert(tz)
    
    folds = []
    train_start = start_ts
    
    for k in range(n_folds):
        # Original boundaries
        train_end = train_start + pd.DateOffset(years=train_years)
        val_start = train_end
        val_end = val_start + pd.DateOffset(months=val_months)
        
        # Check we have enough data
        if train_end > index.max() or val_start > index.max():
            break
        
        # Get actual bar indices for purge/embargo calculation
        train_mask = (index >= train_start) & (index < train_end)
        val_mask = (index >= val_start) & (index < val_end)
        
        train_indices = index[train_mask]
        val_indices = index[val_mask]
        
        if len(train_indices) <= purge_bars or len(val_indices) <= embargo_bars:
            # Not enough data in this fold
            train_start = val_end
            continue
        
        # Apply purge: remove last purge_bars from training
        if purge_bars > 0 and len(train_indices) > purge_bars:
            train_end_adj = train_indices[-(purge_bars + 1)]
        else:
            train_end_adj = train_end
        
        # Apply embargo: skip first embargo_bars of validation
        if embargo_bars > 0 and len(val_indices) > embargo_bars:
            val_start_adj = val_indices[embargo_bars]
        else:
            val_start_adj = val_start
        
        folds.append({
            'fold': k + 1,
            'train_start': train_start,
            'train_end': train_end,
            'train_end_adj': train_end_adj,
            'val_start': val_start,
            'val_start_adj': val_start_adj,
            'val_end': val_end,
            'purge_bars': purge_bars,
            'embargo_bars': embargo_bars,
        })
        
        # Next fold starts after this validation period
        train_start = val_end
        
    return folds


def get_fold_data(
    data: pd.DataFrame,
    fold: Dict,
    use_adjusted: bool = True
) -> tuple:
    """
    Extract training and validation data for a fold.
    
    Args:
        data: Full DataFrame with DatetimeIndex
        fold: Fold dict from make_purged_walk_forward_folds()
        use_adjusted: If True, use purge/embargo-adjusted boundaries
        
    Returns:
        Tuple of (train_df, val_df)
    """
    if use_adjusted and 'train_end_adj' in fold:
        train_end = fold['train_end_adj']
        val_start = fold['val_start_adj']
    else:
        train_end = fold['train_end']
        val_start = fold['val_start']
    
    train_df = data.loc[fold['train_start']:train_end]
    val_df = data.loc[val_start:fold['val_end']]
    
    return train_df, val_df


def print_fold_summary(folds: List[Dict]) -> None:
    """
    Print a summary of the CV folds.
    
    Args:
        folds: List of fold dicts
    """
    print(f"\nWalk-Forward CV Summary: {len(folds)} folds")
    print("-" * 80)
    
    for f in folds:
        purge_info = f"purge={f.get('purge_bars', 0)}" if 'purge_bars' in f else ""
        embargo_info = f"embargo={f.get('embargo_bars', 0)}" if 'embargo_bars' in f else ""
        
        train_start = f['train_start'].strftime('%Y-%m-%d')
        
        if 'train_end_adj' in f:
            train_end = f['train_end_adj'].strftime('%Y-%m-%d')
            val_start = f['val_start_adj'].strftime('%Y-%m-%d')
        else:
            train_end = f['train_end'].strftime('%Y-%m-%d')
            val_start = f['val_start'].strftime('%Y-%m-%d')
            
        val_end = f['val_end'].strftime('%Y-%m-%d')
        
        print(f"Fold {f['fold']}: Train [{train_start} → {train_end}] "
              f"Val [{val_start} → {val_end}] {purge_info} {embargo_info}")
    
    print("-" * 80)


def compute_effective_sample_sizes(
    index: pd.DatetimeIndex,
    folds: List[Dict],
    use_adjusted: bool = True
) -> pd.DataFrame:
    """
    Compute effective sample sizes for each fold after purge/embargo.
    
    Args:
        index: Full DatetimeIndex
        folds: List of fold dicts
        use_adjusted: Use purge/embargo-adjusted boundaries
        
    Returns:
        DataFrame with fold statistics
    """
    stats = []
    
    for f in folds:
        if use_adjusted and 'train_end_adj' in f:
            train_mask = (index >= f['train_start']) & (index <= f['train_end_adj'])
            val_mask = (index >= f['val_start_adj']) & (index <= f['val_end'])
        else:
            train_mask = (index >= f['train_start']) & (index <= f['train_end'])
            val_mask = (index >= f['val_start']) & (index <= f['val_end'])
        
        n_train = train_mask.sum()
        n_val = val_mask.sum()
        
        stats.append({
            'fold': f['fold'],
            'n_train': n_train,
            'n_val': n_val,
            'purge_bars': f.get('purge_bars', 0),
            'embargo_bars': f.get('embargo_bars', 0),
            'train_start': f['train_start'],
            'val_end': f['val_end'],
        })
    
    return pd.DataFrame(stats)

