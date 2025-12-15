"""
Portfolio Module
================

Portfolio construction with MVO, HRP, and rolling rebalance.

Implements:
- Ledoit-Wolf shrinkage mean-variance optimization
- Hierarchical Risk Parity (HRP)
- Equal-weight (1/N) baseline
- Rolling monthly rebalance

DEFENSIBILITY NOTE:
------------------
All portfolio optimization uses only past data:
- Covariance estimated on training window
- Weights applied to future (test) window
- No lookahead in weight computation
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import warnings

from sklearn.covariance import LedoitWolf

try:
    import scipy.cluster.hierarchy as sch
    from scipy.spatial.distance import squareform
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

from . import config


def ledoit_wolf_mvo(
    returns: pd.DataFrame,
    long_only: bool = True
) -> pd.Series:
    """
    Compute maximum Sharpe ratio weights using Ledoit-Wolf shrinkage.
    
    The unconstrained max-Sharpe portfolio is:
    w ∝ Σ^{-1} μ
    
    For long-only, we clip negative weights to zero and renormalize.
    
    Args:
        returns: Daily return DataFrame (strategies as columns)
        long_only: If True, enforce non-negative weights
        
    Returns:
        Series of weights (sums to 1.0)
    """
    if returns.empty or returns.shape[1] == 0:
        return pd.Series(dtype=float)
    
    # Estimate covariance with shrinkage
    lw = LedoitWolf().fit(returns.values)
    Sigma = lw.covariance_
    mu = returns.mean().values
    
    # Compute inverse covariance
    try:
        inv_Sigma = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        inv_Sigma = np.linalg.pinv(Sigma)
    
    # Raw weights
    w_raw = inv_Sigma @ mu
    
    if long_only:
        w_raw = np.maximum(w_raw, 0.0)
    
    # Normalize
    if w_raw.sum() == 0:
        w = np.ones_like(w_raw) / len(w_raw)
    else:
        w = w_raw / w_raw.sum()
    
    return pd.Series(w, index=returns.columns, name='weight_mvo')


def correl_distance(corr: np.ndarray) -> np.ndarray:
    """
    López de Prado correlation distance: d_ij = sqrt(0.5 * (1 - ρ_ij))
    
    Args:
        corr: Correlation matrix
        
    Returns:
        Distance matrix
    """
    return np.sqrt(0.5 * (1.0 - corr))


def get_quasi_diag(link: np.ndarray) -> List[int]:
    """
    Quasi-diagonalization to get the order of clustered items.
    
    Args:
        link: scipy linkage matrix
        
    Returns:
        List of indices representing order
    """
    link = link.astype(int)
    
    # Start with two children of the last merge
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]  # total number of original items
    
    while sort_ix.max() >= num_items:
        # Double space index to insert children in between
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        
        # Find entries which refer to merged clusters (>= num_items)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        
        # Left child
        sort_ix[i] = link[j, 0]
        
        # Right child
        df1 = pd.Series(link[j, 1], index=i + 1)
        
        # Combine and re-sort indices
        sort_ix = pd.concat([sort_ix, df1]).sort_index()
    
    return sort_ix.tolist()


def get_cluster_var(cov: np.ndarray, cluster_items: List[int]) -> float:
    """
    Cluster variance with inverse-variance weights within cluster.
    
    Args:
        cov: Full covariance matrix
        cluster_items: List of indices in this cluster
        
    Returns:
        Cluster variance
    """
    cov_sub = cov[np.ix_(cluster_items, cluster_items)]
    
    # Inverse-variance weights
    diag = np.diag(cov_sub)
    diag = np.maximum(diag, 1e-10)  # Avoid division by zero
    ivp = 1.0 / diag
    ivp = ivp / ivp.sum()
    
    var = ivp @ cov_sub @ ivp
    return float(var)


def hrp_allocation(cov: np.ndarray, ordered_indices: List[int]) -> np.ndarray:
    """
    Recursive bisection HRP allocation.
    
    Args:
        cov: Covariance matrix
        ordered_indices: List of indices from quasi-diagonalization
        
    Returns:
        Array of weights (sums to 1)
    """
    w = np.ones(len(ordered_indices))
    clusters = [ordered_indices.copy()]
    
    while clusters:
        cluster = clusters.pop(0)
        if len(cluster) <= 1:
            continue
        
        # Split cluster into two halves
        split = len(cluster) // 2
        c1 = cluster[:split]
        c2 = cluster[split:]
        
        clusters.extend([c1, c2])
        
        var1 = get_cluster_var(cov, c1)
        var2 = get_cluster_var(cov, c2)
        
        # Allocate inversely proportional to variance
        total_var = var1 + var2
        if total_var == 0:
            alpha1 = 0.5
        else:
            alpha1 = 1.0 - var1 / total_var
        alpha2 = 1.0 - alpha1
        
        # Apply to all items in each cluster
        for idx in c1:
            w[ordered_indices.index(idx)] *= alpha1
        for idx in c2:
            w[ordered_indices.index(idx)] *= alpha2
    
    return w / w.sum()


def compute_hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """
    Compute Hierarchical Risk Parity weights.
    
    Args:
        returns: Daily return DataFrame (strategies as columns)
        
    Returns:
        Series of weights (sums to 1.0)
    """
    if not HAVE_SCIPY:
        warnings.warn("scipy not available, falling back to equal weights")
        return pd.Series(1.0 / len(returns.columns), index=returns.columns)
    
    if returns.empty or returns.shape[1] < 2:
        if returns.shape[1] == 1:
            return pd.Series(1.0, index=returns.columns)
        return pd.Series(dtype=float)
    
    # Correlation and covariance
    corr = returns.corr().fillna(0).values
    cov = returns.cov().fillna(0).values
    
    # Ensure positive diagonal
    for i in range(cov.shape[0]):
        if cov[i, i] <= 0:
            cov[i, i] = 1e-8
    
    # Distance matrix
    dist = correl_distance(corr)
    dist_condensed = squareform(dist, checks=False)
    
    # Hierarchical clustering
    link = sch.linkage(dist_condensed, method='single')
    
    # Quasi-diagonalized order
    sort_ix = get_quasi_diag(link)
    cols_ordered = [returns.columns[i] for i in sort_ix]
    
    # HRP allocation
    cov_ordered = cov[np.ix_(sort_ix, sort_ix)]
    w_hrp = hrp_allocation(cov_ordered, list(range(len(sort_ix))))
    
    # Map back to original order
    weights = pd.Series(0.0, index=returns.columns)
    for i, col in enumerate(cols_ordered):
        weights[col] = w_hrp[i]
    
    return weights / weights.sum()


def compute_equal_weights(columns: pd.Index) -> pd.Series:
    """
    Compute equal (1/N) weights.
    
    Args:
        columns: Index of strategy names
        
    Returns:
        Series of equal weights
    """
    n = len(columns)
    return pd.Series(1.0 / n, index=columns, name='weight_eq')


def run_portfolio_construction(
    strategy_returns_train: pd.DataFrame,
    strategy_returns_test: pd.DataFrame,
    methods: List[str] = None
) -> Dict[str, pd.Series]:
    """
    Run portfolio construction using multiple methods.
    
    Args:
        strategy_returns_train: Training period returns
        strategy_returns_test: Test period returns
        methods: List of methods ('mvo', 'hrp', 'equal')
        
    Returns:
        Dict of method -> portfolio daily returns
    """
    if methods is None:
        methods = ['mvo', 'hrp', 'equal']
    
    results = {}
    weights = {}
    
    # Common columns
    common_cols = sorted(
        set(strategy_returns_train.columns) & 
        set(strategy_returns_test.columns)
    )
    
    train = strategy_returns_train[common_cols].dropna(how='all')
    test = strategy_returns_test[common_cols].fillna(0.0)
    
    if 'mvo' in methods:
        w_mvo = ledoit_wolf_mvo(train)
        weights['mvo'] = w_mvo
        results['mvo'] = (test @ w_mvo).rename('portfolio_mvo')
    
    if 'hrp' in methods:
        w_hrp = compute_hrp_weights(train)
        weights['hrp'] = w_hrp
        results['hrp'] = (test @ w_hrp).rename('portfolio_hrp')
    
    if 'equal' in methods:
        w_eq = compute_equal_weights(train.columns)
        weights['equal'] = w_eq
        results['equal'] = (test @ w_eq).rename('portfolio_eq')
    
    return results, weights


def rolling_portfolio_rebalance(
    strategy_returns: pd.DataFrame,
    window_train_months: int = None,
    test_months: int = None,
    methods: List[str] = None,
    max_tickers: int = None,
    max_strats_per_ticker: int = None,
    verbose: bool = True
) -> Tuple[Dict[str, pd.Series], Dict]:
    """
    Run rolling portfolio rebalance with monthly updates.
    
    Args:
        strategy_returns: Full period strategy returns
        window_train_months: Training window in months
        test_months: Test window in months
        methods: Portfolio methods to use
        max_tickers: Maximum tickers to include
        max_strats_per_ticker: Max strategies per ticker
        verbose: Print progress
        
    Returns:
        Tuple of (portfolio_returns_dict, weights_by_period)
    """
    if window_train_months is None:
        window_train_months = config.WINDOW_TRAIN_MONTHS
    if test_months is None:
        test_months = config.TEST_MONTHS
    if methods is None:
        methods = ['mvo', 'hrp', 'equal']
    if max_tickers is None:
        max_tickers = config.MAX_TICKERS
    if max_strats_per_ticker is None:
        max_strats_per_ticker = config.MAX_STRATS_PER_TICKER
    
    # Monthly starts
    month_starts = pd.date_range(
        start=strategy_returns.index.min().normalize(),
        end=strategy_returns.index.max().normalize(),
        freq='MS'
    )
    
    # Initialize result containers
    port_daily = {m: pd.Series(0.0, index=strategy_returns.index) for m in methods}
    weights_by_period = {m: {} for m in methods}
    
    for i in range(window_train_months, len(month_starts)):
        train_start = month_starts[i - window_train_months]
        train_end = month_starts[i] - pd.Timedelta(days=1)
        
        test_start = month_starts[i]
        if i + test_months < len(month_starts):
            test_end = month_starts[i + test_months] - pd.Timedelta(days=1)
        else:
            test_end = strategy_returns.index.max()
        
        train = strategy_returns.loc[train_start:train_end].dropna(how='all')
        test = strategy_returns.loc[test_start:test_end].dropna(how='all')
        
        if train.shape[0] < 60 or test.empty:
            continue
        
        # Prune strategies
        pruned_cols = _prune_strategies(
            train, max_tickers, max_strats_per_ticker
        )
        
        if not pruned_cols:
            continue
        
        train_pruned = train[pruned_cols]
        test_pruned = test[pruned_cols].fillna(0.0)
        
        # Compute weights for each method
        for method in methods:
            if method == 'mvo':
                w = ledoit_wolf_mvo(train_pruned)
            elif method == 'hrp':
                w = compute_hrp_weights(train_pruned)
            elif method == 'equal':
                w = compute_equal_weights(train_pruned.columns)
            else:
                continue
            
            if w.sum() > 0:
                w = w / w.sum()
            
            weights_by_period[method][test_start] = w
            
            # Apply weights
            port_returns = (test_pruned @ w) * config.LEVERAGE
            port_daily[method].loc[test_pruned.index] = port_returns.values
    
    # Trim leading zeros
    for method in methods:
        port_daily[method] = _trim_leading_zeros(port_daily[method])
    
    return port_daily, weights_by_period


def _prune_strategies(
    returns: pd.DataFrame,
    max_tickers: int,
    max_strats_per_ticker: int
) -> List[str]:
    """
    Prune strategies to top tickers and strategies per ticker.
    
    Uses MVO weights to rank tickers and strategies.
    
    Args:
        returns: Strategy returns
        max_tickers: Maximum number of tickers
        max_strats_per_ticker: Maximum strategies per ticker
        
    Returns:
        List of selected strategy names
    """
    # Get preliminary MVO weights
    w = ledoit_wolf_mvo(returns)
    
    # Aggregate to ticker level
    ticker_weights = {}
    for col, w_i in w.items():
        ticker = col.split('_')[0]
        ticker_weights[ticker] = ticker_weights.get(ticker, 0.0) + float(w_i)
    
    # Top tickers
    ticker_sorted = sorted(ticker_weights.items(), key=lambda x: x[1], reverse=True)
    keep_tickers = [tk for tk, _ in ticker_sorted[:max_tickers]]
    
    # Filter to keep tickers
    w_df = w.to_frame('w')
    w_df['ticker'] = w_df.index.to_series().str.split('_').str[0]
    w_df = w_df[w_df['ticker'].isin(keep_tickers)]
    
    if w_df.empty:
        return list(returns.columns[:max_tickers * max_strats_per_ticker])
    
    # Top strategies per ticker
    w_df['rank_in_ticker'] = w_df.groupby('ticker')['w'].rank(
        method='first', ascending=False
    )
    
    keep_strats = w_df.index[w_df['rank_in_ticker'] <= max_strats_per_ticker].tolist()
    
    return keep_strats


def _trim_leading_zeros(s: pd.Series) -> pd.Series:
    """Trim leading zeros from a series."""
    nz = s != 0.0
    if nz.any():
        return s.loc[nz.idxmax():]
    return s


def save_portfolio_weights(
    weights_by_period: Dict,
    method: str,
    output_dir: Path = None
) -> None:
    """
    Save portfolio weights to disk.
    
    Args:
        weights_by_period: Dict of period -> weights
        method: Portfolio method name
        output_dir: Output directory
    """
    if output_dir is None:
        output_dir = config.PORTFOLIOS_DIR
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert to DataFrame
    weights_df = pd.DataFrame(weights_by_period).T
    weights_df.to_parquet(output_dir / f'weights_{method}.parquet')
    
    print(f"Saved {method} weights to {output_dir}")


def load_portfolio_weights(
    method: str,
    input_dir: Path = None
) -> pd.DataFrame:
    """
    Load portfolio weights from disk.
    
    Args:
        method: Portfolio method name
        input_dir: Input directory
        
    Returns:
        DataFrame of weights (periods as rows, strategies as columns)
    """
    if input_dir is None:
        input_dir = config.PORTFOLIOS_DIR
    
    input_dir = Path(input_dir)
    
    return pd.read_parquet(input_dir / f'weights_{method}.parquet')

