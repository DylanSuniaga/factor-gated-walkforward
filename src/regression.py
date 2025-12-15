"""
Regression Module
=================

Factor regression analysis for strategy evaluation.

DEFENSIBILITY NOTE:
------------------
Factor regression is used to:
1. Measure alpha (excess return not explained by factors)
2. Measure beta exposure (sensitivity to market/sector factors)
3. Filter strategies with high factor R² (no unique edge)

The regression should use REALIZED returns from actual trades,
not label returns which assume unrealistic close-to-close execution.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Any
import warnings

from . import config


def factor_regression_daily(
    strategy_logrets_15m: pd.Series,
    factor_daily: pd.DataFrame,
    min_observations: int = 60
) -> Optional[Dict[str, Any]]:
    """
    Perform factor regression of strategy returns against factor returns.
    
    Converts 15m strategy log returns to daily simple returns, then
    regresses against daily factor returns to estimate alpha and betas.
    
    DEFENSIBILITY NOTE:
    ------------------
    This function should be called with REALIZED strategy returns
    from the execution module, not with label returns.
    
    Alpha interpretation:
    - Positive alpha = strategy generates excess returns above factors
    - Alpha t-stat > 2 = statistically significant at 5% level
    
    Beta interpretation:
    - Beta to MKT shows market exposure
    - Low absolute beta = more market-neutral
    
    R² interpretation:
    - High R² = returns mostly explained by factors (no unique edge)
    - Low R² = returns come from strategy-specific sources
    
    Args:
        strategy_logrets_15m: 15-minute log returns of the strategy
        factor_daily: Daily factor returns DataFrame
        min_observations: Minimum days required for regression
        
    Returns:
        Dict with:
        - alpha: Intercept (daily excess return)
        - alpha_t: t-statistic for alpha
        - betas: Series of factor betas
        - r2: R-squared
        - resid_std: Residual standard deviation
        Returns None if insufficient data
        
    Example:
        >>> from src.execution import get_logrets_from_eq_curve
        >>> logrets = get_logrets_from_eq_curve(equity_curve)
        >>> reg_result = factor_regression_daily(logrets, factor_1D)
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        warnings.warn("statsmodels not available, factor regression disabled")
        return None
    
    if strategy_logrets_15m.empty:
        return None
    
    # Aggregate 15m log returns to daily
    strat_daily = strategy_logrets_15m.resample('1D').sum()
    
    # Convert log returns to simple returns
    strat_daily = np.exp(strat_daily) - 1.0
    
    # Combine with factors
    df = pd.concat([
        strat_daily.rename('ret'),
        factor_daily
    ], axis=1, join='inner').dropna()
    
    if df.shape[0] < min_observations:
        return None
    
    # Regression
    y = df['ret']
    X = sm.add_constant(df.drop(columns=['ret']))
    
    try:
        model = sm.OLS(y, X).fit()
    except Exception:
        return None
    
    # Extract results
    result = {
        'alpha': model.params.get('const', np.nan),
        'alpha_t': model.tvalues.get('const', np.nan),
        'betas': model.params.drop(index='const', errors='ignore'),
        'r2': model.rsquared,
        'resid_std': np.std(model.resid),
        'n_obs': len(y),
    }
    
    return result


def compute_factor_exposures(
    strategy_returns: pd.Series,
    factor_returns: pd.DataFrame
) -> pd.Series:
    """
    Compute rolling factor exposures (betas) for a strategy.
    
    Args:
        strategy_returns: Strategy return series
        factor_returns: Factor return DataFrame
        
    Returns:
        Series of current factor exposures
    """
    # Simple correlation-based exposure
    common_idx = strategy_returns.index.intersection(factor_returns.index)
    strat = strategy_returns.loc[common_idx].dropna()
    
    exposures = {}
    for col in factor_returns.columns:
        factor = factor_returns[col].loc[common_idx].dropna()
        common = strat.index.intersection(factor.index)
        
        if len(common) < 30:
            exposures[col] = np.nan
        else:
            # Beta = Cov(strategy, factor) / Var(factor)
            cov = np.cov(strat.loc[common], factor.loc[common])
            exposures[col] = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else np.nan
    
    return pd.Series(exposures)


def check_strategy_gates(
    reg_result: Optional[Dict],
    sharpe_val: float,
    min_sharpe: float = None,
    max_mkt_beta: float = None,
    max_factor_r2: float = None
) -> Dict[str, bool]:
    """
    Check if a strategy passes selection gates.
    
    Args:
        reg_result: Result from factor_regression_daily()
        sharpe_val: Validation period Sharpe ratio
        min_sharpe: Minimum Sharpe threshold
        max_mkt_beta: Maximum absolute market beta
        max_factor_r2: Maximum factor R²
        
    Returns:
        Dict with gate results and overall pass/fail
    """
    if min_sharpe is None:
        min_sharpe = config.MIN_VAL_SHARPE
    if max_mkt_beta is None:
        max_mkt_beta = config.MAX_MKT_BETA
    if max_factor_r2 is None:
        max_factor_r2 = config.MAX_FACTOR_R2
    
    gates = {
        'sharpe_pass': sharpe_val >= min_sharpe if not np.isnan(sharpe_val) else False,
    }
    
    if reg_result is not None:
        alpha = reg_result.get('alpha', np.nan)
        betas = reg_result.get('betas', pd.Series())
        r2 = reg_result.get('r2', np.nan)
        
        beta_mkt = betas.get('MKT', np.nan) if isinstance(betas, pd.Series) else np.nan
        
        gates['alpha_positive'] = alpha > 0 if not np.isnan(alpha) else False
        gates['beta_in_range'] = abs(beta_mkt) <= max_mkt_beta if not np.isnan(beta_mkt) else False
        gates['r2_acceptable'] = r2 <= max_factor_r2 if not np.isnan(r2) else True
    else:
        gates['alpha_positive'] = False
        gates['beta_in_range'] = True
        gates['r2_acceptable'] = True
    
    gates['all_pass'] = all(gates.values())
    
    return gates


def annualize_alpha(daily_alpha: float, trading_days: int = 252) -> float:
    """
    Annualize daily alpha.
    
    Args:
        daily_alpha: Daily alpha (simple return)
        trading_days: Trading days per year
        
    Returns:
        Annualized alpha
    """
    return (1 + daily_alpha) ** trading_days - 1


def compute_residual_returns(
    strategy_returns: pd.Series,
    factor_returns: pd.DataFrame,
    betas: pd.Series
) -> pd.Series:
    """
    Compute residual returns after removing factor exposures.
    
    residual = strategy_return - sum(beta_i * factor_i)
    
    Args:
        strategy_returns: Strategy return series
        factor_returns: Factor return DataFrame
        betas: Factor betas from regression
        
    Returns:
        Residual return series
    """
    # Align all series
    common_idx = strategy_returns.index
    for col in factor_returns.columns:
        common_idx = common_idx.intersection(factor_returns[col].dropna().index)
    
    strat = strategy_returns.loc[common_idx]
    factors = factor_returns.loc[common_idx]
    
    # Compute expected return from factors
    factor_contribution = pd.Series(0.0, index=common_idx)
    for col in factors.columns:
        if col in betas.index and not np.isnan(betas[col]):
            factor_contribution += betas[col] * factors[col]
    
    # Residual
    residual = strat - factor_contribution
    
    return residual

