"""
Data I/O Module
===============

Functions for loading OHLCV data and building data panels.
Handles CSV loading, timezone conversion, and panel alignment.

DEFENSIBILITY NOTE:
------------------
- All data is converted to America/New_York timezone consistently
- Duplicate timestamps are handled (keep last)
- Common date window is computed across all tickers for alignment
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import warnings

from . import config


def infer_ohlcv_cols(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Infer OHLCV column names from a DataFrame based on common naming patterns.
    
    Looks for columns ending in '_open', '_high', '_low', '_close', '_volume'
    and determines the ticker prefix.
    
    Args:
        df: DataFrame with OHLCV columns
        
    Returns:
        dict: Mapping with keys 'OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOL'
              VOL may be None if no volume column found
              
    Example:
        >>> cols = infer_ohlcv_cols(df)
        >>> close = df[cols['CLOSE']]
    """
    def _infer_prefix(cols):
        for c in cols:
            lc = c.lower()
            if lc.endswith('_open'):
                return c[:-5]
            if lc.endswith('_close'):
                return c[:-6]
        # Fallback: use first column's prefix
        return cols[0].split('_')[0] if '_' in cols[0] else cols[0]
    
    prefix = _infer_prefix(df.columns)
    
    OPEN = f"{prefix}_open"
    HIGH = f"{prefix}_high"
    LOW = f"{prefix}_low"
    CLOSE = f"{prefix}_close"
    VOL = f"{prefix}_volume" if f"{prefix}_volume" in df.columns else None
    
    return {'OPEN': OPEN, 'HIGH': HIGH, 'LOW': LOW, 'CLOSE': CLOSE, 'VOL': VOL}


def load_ohlcv(csv_path: str, timezone: str = 'America/New_York') -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """
    Load OHLCV data from CSV file with proper datetime handling.
    
    Args:
        csv_path: Path to CSV file
        timezone: Target timezone for data (default: America/New_York)
        
    Returns:
        Tuple of (DataFrame with DatetimeIndex, column mapping dict)
        
    Raises:
        ValueError: If no date/datetime column found
        
    Example:
        >>> df, cols = load_ohlcv('AAPL_15m_prices.csv')
        >>> close = df[cols['CLOSE']]
    """
    df = pd.read_csv(csv_path)
    
    # Find date column
    date_cols = [c for c in df.columns if c.lower() in ['date', 'datetime', 'timestamp']]
    if not date_cols:
        raise ValueError(f"{csv_path}: no date/datetime column found")
    
    # Parse datetime and set as index
    df.index = pd.to_datetime(df[date_cols[0]], utc=True, errors='coerce')
    df = df.drop(columns=[date_cols[0]]).sort_index()
    
    # Convert to target timezone
    df = df.tz_convert(timezone)
    
    # Infer column mapping
    cols = infer_ohlcv_cols(df)
    
    # Remove duplicates (keep last)
    df = df[~df.index.duplicated(keep='last')]
    
    return df, cols


def load_all_tickers(
    data_paths: Optional[Dict[str, str]] = None,
    verbose: bool = True,
    min_start_year: int = 2016,
    min_end_year: int = None,
    min_end_month: int = None
) -> Tuple[Dict[str, Tuple[pd.DataFrame, dict]], pd.Timestamp, pd.Timestamp]:
    """
    Load all ticker data and compute common date window.
    
    Args:
        data_paths: Dict mapping ticker -> csv path. If None, uses config.DATA_PATHS
        verbose: Print loading progress
        min_start_year: Minimum year that ticker data must start by (default: 2016)
                        Tickers with data starting after this year are skipped.
        min_end_year: Minimum year that ticker data must extend to (default: None)
                      Tickers ending before this year/month are skipped.
        min_end_month: Minimum month in min_end_year (default: None, meaning any month)
        
    Returns:
        Tuple of:
        - loaded: Dict of ticker -> (DataFrame, cols_dict)
        - common_min: Start of common window
        - common_max: End of common window
    """
    if data_paths is None:
        data_paths = config.DATA_PATHS
        
    loaded = {}
    mins, maxs = [], []
    skipped_late_start = []
    skipped_early_end = []
    
    for tk, path in data_paths.items():
        try:
            df, cols = load_ohlcv(path)
            
            # Check if data starts early enough
            start_year = df.index.min().year
            if start_year > min_start_year:
                skipped_late_start.append((tk, start_year))
                if verbose:
                    print(f"SKIP {tk}: data starts in {start_year} (need <= {min_start_year})")
                continue
            
            # Check if data ends late enough
            end_date = df.index.max()
            end_year = end_date.year
            end_month = end_date.month
            
            if min_end_year is not None:
                if end_year < min_end_year:
                    skipped_early_end.append((tk, end_year, end_month))
                    if verbose:
                        print(f"SKIP {tk}: data ends in {end_year}-{end_month:02d} (need >= {min_end_year}-{min_end_month or 1:02d})")
                    continue
                elif end_year == min_end_year and min_end_month is not None and end_month < min_end_month:
                    skipped_early_end.append((tk, end_year, end_month))
                    if verbose:
                        print(f"SKIP {tk}: data ends in {end_year}-{end_month:02d} (need >= {min_end_year}-{min_end_month:02d})")
                    continue
            
            loaded[tk] = (df, cols)
            mins.append(df.index.min())
            maxs.append(df.index.max())
            if verbose:
                print(f"{tk}: loaded {len(df):,} rows ({df.index.min().year}-{df.index.max().year})")
        except Exception as e:
            if verbose:
                print(f"SKIP {tk} -> {e}")
    
    if not loaded:
        raise RuntimeError("No data loaded — check your paths.")
    
    if verbose and skipped_late_start:
        print(f"\nSkipped {len(skipped_late_start)} tickers with late start dates")
    if verbose and skipped_early_end:
        print(f"Skipped {len(skipped_early_end)} tickers with early end dates")
    
    common_min = max(mins)
    common_max = min(maxs)
    
    return loaded, common_min, common_max


def clamp_to_window(
    loaded: Dict[str, Tuple[pd.DataFrame, dict]],
    start: pd.Timestamp,
    end: pd.Timestamp,
    verbose: bool = True
) -> Dict[str, Tuple[pd.DataFrame, dict]]:
    """
    Clamp all loaded data to a common date window.
    
    Args:
        loaded: Dict of ticker -> (DataFrame, cols_dict)
        start: Window start timestamp
        end: Window end timestamp
        verbose: Print progress
        
    Returns:
        Dict of ticker -> (clamped DataFrame, cols_dict)
        Tickers with no data in window are dropped
    """
    result = {}
    
    for tk in list(loaded.keys()):
        df, cols = loaded[tk]
        df_t = df.loc[(df.index >= start) & (df.index <= end)]
        
        if df_t.empty:
            if verbose:
                print(f"{tk}: empty after window clamp, dropping.")
        else:
            result[tk] = (df_t, cols)
            
    return result


def build_close_panel(loaded: Dict[str, Tuple[pd.DataFrame, dict]]) -> pd.DataFrame:
    """
    Build a panel DataFrame of close prices from loaded data.
    
    Args:
        loaded: Dict of ticker -> (DataFrame, cols_dict)
        
    Returns:
        DataFrame with DatetimeIndex and ticker columns
    """
    close_panel = {}
    
    for tk, (df, cols) in loaded.items():
        c = df[cols['CLOSE']].astype(float)
        close_panel[tk] = c
        
    return pd.DataFrame(close_panel).sort_index()


def build_open_panel(loaded: Dict[str, Tuple[pd.DataFrame, dict]]) -> pd.DataFrame:
    """
    Build a panel DataFrame of open prices from loaded data.
    
    DEFENSIBILITY NOTE:
    ------------------
    Open prices are essential for next-bar execution modeling.
    We enter at OPEN(t+1) to avoid same-bar lookahead bias.
    
    Args:
        loaded: Dict of ticker -> (DataFrame, cols_dict)
        
    Returns:
        DataFrame with DatetimeIndex and ticker columns
    """
    open_panel = {}
    
    for tk, (df, cols) in loaded.items():
        o = df[cols['OPEN']].astype(float)
        open_panel[tk] = o
        
    return pd.DataFrame(open_panel).sort_index()


def build_dollar_volume_panel(loaded: Dict[str, Tuple[pd.DataFrame, dict]]) -> Optional[pd.DataFrame]:
    """
    Build a panel of dollar volume (price * volume) from loaded data.
    
    Args:
        loaded: Dict of ticker -> (DataFrame, cols_dict)
        
    Returns:
        DataFrame with DatetimeIndex and ticker columns, or None if no volume data
    """
    dvol_panel = {}
    
    for tk, (df, cols) in loaded.items():
        if cols.get('VOL') is None or cols['VOL'] not in df.columns:
            continue
        c = df[cols['CLOSE']].astype(float)
        v = df[cols['VOL']].astype(float)
        dvol_panel[tk] = c * v
        
    if not dvol_panel:
        return None
        
    return pd.DataFrame(dvol_panel).sort_index()


def build_return_panel(close_df: pd.DataFrame, log: bool = True) -> pd.DataFrame:
    """
    Build a panel of returns from close prices.
    
    Args:
        close_df: Close price panel
        log: If True, compute log returns; else simple returns
        
    Returns:
        Return panel DataFrame
    """
    if log:
        return np.log(close_df / close_df.shift(1))
    else:
        return close_df.pct_change()


def save_panels(
    close_df: pd.DataFrame,
    ret1_df: pd.DataFrame,
    dvol_df: Optional[pd.DataFrame],
    open_df: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path] = None
) -> None:
    """
    Save panel DataFrames to parquet files.
    
    Args:
        close_df: Close price panel
        ret1_df: 1-bar return panel
        dvol_df: Dollar volume panel (optional)
        open_df: Open price panel (optional)
        output_dir: Output directory (default: config.INTERMEDIATE_DIR)
    """
    if output_dir is None:
        output_dir = config.INTERMEDIATE_DIR
        
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    def _safe_to_parquet(df: pd.DataFrame, path: Path) -> None:
        """Save DataFrame to parquet, falling back to pickle if parquet fails."""
        try:
            # Try parquet first
            df.to_parquet(path, engine='pyarrow')
        except Exception as e1:
            try:
                # Try with fastparquet if available
                df.to_parquet(path, engine='fastparquet')
            except Exception as e2:
                # Fall back to pickle
                pickle_path = path.with_suffix('.pkl')
                df.to_pickle(pickle_path)
                print(f"  Warning: Parquet failed, saved as pickle: {pickle_path}")
                return
    
    _safe_to_parquet(close_df, output_dir / 'close_df.parquet')
    _safe_to_parquet(ret1_df, output_dir / 'ret1_df.parquet')
    
    if dvol_df is not None:
        _safe_to_parquet(dvol_df, output_dir / 'dvol_df.parquet')
        
    if open_df is not None:
        _safe_to_parquet(open_df, output_dir / 'open_df.parquet')
        
    print(f"Saved panels to {output_dir}")


def load_panels(input_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """
    Load panel DataFrames from parquet or pickle files.
    
    Args:
        input_dir: Input directory (default: config.INTERMEDIATE_DIR)
        
    Returns:
        Dict with keys 'close_df', 'ret1_df', 'dvol_df', 'open_df'
        Missing panels will be None
    """
    if input_dir is None:
        input_dir = config.INTERMEDIATE_DIR
        
    input_dir = Path(input_dir)
    
    result = {}
    
    for name in ['close_df', 'ret1_df', 'dvol_df', 'open_df']:
        parquet_path = input_dir / f'{name}.parquet'
        pickle_path = input_dir / f'{name}.pkl'
        
        if parquet_path.exists():
            try:
                result[name] = pd.read_parquet(parquet_path)
            except Exception:
                # Try pickle as fallback
                if pickle_path.exists():
                    result[name] = pd.read_pickle(pickle_path)
                else:
                    result[name] = None
        elif pickle_path.exists():
            result[name] = pd.read_pickle(pickle_path)
        else:
            result[name] = None
            
    return result


def prepare_data_pipeline(
    data_paths: Optional[Dict[str, str]] = None,
    global_start: str = None,
    global_end: str = None,
    save: bool = True,
    verbose: bool = True,
    min_start_year: int = 2016,
    min_end_year: int = None,
    min_end_month: int = None
) -> Dict[str, pd.DataFrame]:
    """
    Full data preparation pipeline: load, clamp, build panels, save.
    
    Args:
        data_paths: Ticker -> path mapping
        global_start: Start date string
        global_end: End date string  
        save: Save panels to disk
        verbose: Print progress
        min_start_year: Minimum year that ticker data must start by (default: 2016)
        min_end_year: Minimum year that ticker data must extend to (default: None)
        min_end_month: Minimum month in min_end_year (default: None)
        
    Returns:
        Dict with 'close_df', 'ret1_df', 'dvol_df', 'open_df', 'loaded'
    """
    if global_start is None:
        global_start = config.GLOBAL_START_STR
    if global_end is None:
        global_end = config.GLOBAL_END_STR
        
    # Load all data (filtering out tickers that start too late or end too early)
    loaded, common_min, common_max = load_all_tickers(
        data_paths, verbose=verbose, min_start_year=min_start_year,
        min_end_year=min_end_year, min_end_month=min_end_month
    )
    
    if verbose:
        print(f'Common window across tickers: {common_min} → {common_max}')
    
    # Compute global window
    gs = pd.Timestamp(global_start).tz_localize(common_min.tz)
    ge = pd.Timestamp(global_end).tz_localize(common_min.tz)
    global_start_ts = max(common_min, gs)
    global_end_ts = min(common_max, ge)
    
    if verbose:
        print(f'Using global window: {global_start_ts} → {global_end_ts}')
    
    # Clamp to window
    loaded = clamp_to_window(loaded, global_start_ts, global_end_ts, verbose=verbose)
    
    # Build panels
    close_df = build_close_panel(loaded)
    open_df = build_open_panel(loaded)
    ret1_df = build_return_panel(close_df, log=True)
    dvol_df = build_dollar_volume_panel(loaded)
    
    # Save if requested
    if save:
        save_panels(close_df, ret1_df, dvol_df, open_df)
        
    return {
        'close_df': close_df,
        'open_df': open_df,
        'ret1_df': ret1_df,
        'dvol_df': dvol_df,
        'loaded': loaded,
        'global_start': global_start_ts,
        'global_end': global_end_ts,
    }

