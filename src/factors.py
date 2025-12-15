"""
Factors Module
==============

Factor construction for the quant pipeline.
Builds market, sector, momentum, volatility, and liquidity factors.

DEFENSIBILITY NOTE:
------------------
- Factors are computed from constituent returns (no lookahead)
- Daily aggregation uses resample('1D').sum() for 15m log returns
- Factor R² in regressions measures how much strategy returns
  are explained by common factors
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, List
from pathlib import Path

from . import config


def equal_weight_basket(returns_df: pd.DataFrame, tickers: List[str]) -> pd.Series:
    """
    Compute equal-weighted return of a basket of tickers.
    
    Args:
        returns_df: Return panel (tickers as columns)
        tickers: List of tickers to include
        
    Returns:
        Equal-weighted return series
    """
    tickers = [t for t in tickers if t in returns_df.columns]
    if not tickers:
        return pd.Series(index=returns_df.index, dtype=float)
    return returns_df[tickers].mean(axis=1)


def build_factor_df(
    close_df: pd.DataFrame,
    ret1_df: pd.DataFrame,
    dvol_df: Optional[pd.DataFrame],
    sector_map: Optional[Dict[str, str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build factor DataFrames at 15m and daily frequencies.
    
    Factors constructed:
    - MKT: Market factor (QQQ or equal-weight of all)
    - SEC_*: Sector basket factors
    - MOM: Winner-minus-loser momentum factor
    - VOL: High-vol minus low-vol factor
    - LIQ: Illiquidity factor (if dollar volume available)
    
    DEFENSIBILITY NOTE:
    ------------------
    All factors use only contemporaneous or past data:
    - Momentum uses trailing 20-bar returns
    - Volatility uses trailing 20-bar realized vol
    - Liquidity uses trailing 20-bar Amihud illiquidity
    
    Args:
        close_df: Close price panel
        ret1_df: 1-bar log return panel
        dvol_df: Dollar volume panel (optional)
        sector_map: Ticker -> sector mapping
        
    Returns:
        Tuple of (factor_15m, factor_1D) DataFrames
    """
    if sector_map is None:
        sector_map = config.SECTOR_MAP
        
    fac = pd.DataFrame(index=close_df.index)
    
    # 1) Market factor
    if 'QQQ' in ret1_df.columns:
        fac['MKT'] = ret1_df['QQQ']
    else:
        fac['MKT'] = ret1_df.mean(axis=1)
    
    # 2) Sector baskets
    sectors = {}
    for tk, sec in sector_map.items():
        sectors.setdefault(sec, []).append(tk)
    
    for sec, tks in sectors.items():
        fac[f'SEC_{sec}'] = equal_weight_basket(ret1_df, tks)
    
    # 3) Momentum factor: winner-minus-loser using 20-bar trailing returns
    mom_20 = np.log(close_df / close_df.shift(20))
    
    wins = []
    loss = []
    for ts in mom_20.index:
        r = mom_20.loc[ts].dropna()
        if len(r) < 4:
            wins.append(np.nan)
            loss.append(np.nan)
            continue
        q80 = r.quantile(0.8)
        q20 = r.quantile(0.2)
        g_long = r.index[r >= q80]
        g_short = r.index[r <= q20]
        wins.append(ret1_df.loc[ts, g_long].mean() if len(g_long) else np.nan)
        loss.append(ret1_df.loc[ts, g_short].mean() if len(g_short) else np.nan)
    
    wins = pd.Series(wins, index=mom_20.index)
    loss = pd.Series(loss, index=mom_20.index)
    fac['MOM'] = wins - loss
    
    # 4) Volatility factor: high realized vol minus low vol
    rv = ret1_df.rolling(20).std()
    
    vol_wins = []
    vol_loss = []
    for ts in rv.index:
        r = rv.loc[ts].dropna()
        if len(r) < 4:
            vol_wins.append(np.nan)
            vol_loss.append(np.nan)
            continue
        q80 = r.quantile(0.8)
        q20 = r.quantile(0.2)
        hi = r.index[r >= q80]
        lo = r.index[r <= q20]
        vol_wins.append(ret1_df.loc[ts, hi].mean() if len(hi) else np.nan)
        vol_loss.append(ret1_df.loc[ts, lo].mean() if len(lo) else np.nan)
    
    fac['VOL'] = pd.Series(vol_wins, index=rv.index) - pd.Series(vol_loss, index=rv.index)
    
    # 5) Liquidity factor: Amihud illiquidity high-minus-low
    if dvol_df is not None:
        illiq = (ret1_df.abs() / dvol_df.replace(0, np.nan)).rolling(20).mean()
        
        liq_wins = []
        liq_loss = []
        for ts in illiq.index:
            r = illiq.loc[ts].dropna()
            if len(r) < 4:
                liq_wins.append(np.nan)
                liq_loss.append(np.nan)
                continue
            q80 = r.quantile(0.8)
            q20 = r.quantile(0.2)
            hi = r.index[r >= q80]
            lo = r.index[r <= q20]
            liq_wins.append(ret1_df.loc[ts, hi].mean() if len(hi) else np.nan)
            liq_loss.append(ret1_df.loc[ts, lo].mean() if len(lo) else np.nan)
        
        fac['LIQ'] = pd.Series(liq_wins, index=illiq.index) - pd.Series(liq_loss, index=illiq.index)
    
    # Daily factor returns (aggregate 15m log returns)
    fac_daily = fac.resample('1D').sum()
    
    return fac, fac_daily


def save_factors(
    factor_15m: pd.DataFrame,
    factor_1D: pd.DataFrame,
    output_dir: Optional[Path] = None
) -> None:
    """
    Save factor DataFrames to parquet files.
    
    Args:
        factor_15m: 15-minute factor DataFrame
        factor_1D: Daily factor DataFrame
        output_dir: Output directory (default: config.INTERMEDIATE_DIR)
    """
    if output_dir is None:
        output_dir = config.INTERMEDIATE_DIR
        
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    factor_15m.to_parquet(output_dir / 'factor_15m.parquet')
    factor_1D.to_parquet(output_dir / 'factor_1D.parquet')
    
    print(f"Saved factors to {output_dir}")
    print(f"Factor columns: {list(factor_15m.columns)}")


def load_factors(input_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load factor DataFrames from parquet files.
    
    Args:
        input_dir: Input directory (default: config.INTERMEDIATE_DIR)
        
    Returns:
        Tuple of (factor_15m, factor_1D)
    """
    if input_dir is None:
        input_dir = config.INTERMEDIATE_DIR
        
    input_dir = Path(input_dir)
    
    factor_15m = pd.read_parquet(input_dir / 'factor_15m.parquet')
    factor_1D = pd.read_parquet(input_dir / 'factor_1D.parquet')
    
    return factor_15m, factor_1D

