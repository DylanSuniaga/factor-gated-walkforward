"""
Reporting Module
================

LaTeX table generation and visualization utilities for the paper.

Generates publication-quality figures and tables for:
- Strategy selection results
- Portfolio performance comparison
- Cost stress-test results
- Factor regression summaries
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

from . import config
from . import backtest


def set_publication_style():
    """Set matplotlib style for publication-quality figures."""
    if not HAVE_MPL:
        return
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def plot_equity_curves(
    equity_curves: Dict[str, pd.Series],
    title: str = "Equity Curves",
    log_scale: bool = True,
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[Path] = None
) -> None:
    """
    Plot multiple equity curves on the same axes.
    
    Args:
        equity_curves: Dict of name -> equity curve
        title: Plot title
        log_scale: Use log scale for y-axis
        figsize: Figure size
        save_path: Path to save figure
    """
    if not HAVE_MPL:
        print("matplotlib not available")
        return
    
    set_publication_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for name, eq in equity_curves.items():
        ax.plot(eq.index, eq.values, label=name, linewidth=1.5)
    
    if log_scale:
        ax.set_yscale('log')
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Equity' + (' (log scale)' if log_scale else ''))
    ax.set_title(title)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Format x-axis dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_drawdown(
    eq: pd.Series,
    title: str = "Drawdown",
    figsize: Tuple[int, int] = (10, 4),
    save_path: Optional[Path] = None
) -> None:
    """
    Plot drawdown chart.
    
    Args:
        eq: Equity curve series
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
    """
    if not HAVE_MPL:
        return
    
    set_publication_style()
    
    dd = backtest.compute_drawdown_series(eq)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.fill_between(dd.index, dd.values, 0, alpha=0.5, color='red')
    ax.plot(dd.index, dd.values, color='darkred', linewidth=1)
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Drawdown')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # Format as percentage
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    plt.show()


def plot_cost_stress_test(
    cost_grid: List[float],
    sharpe_by_cost: Dict[str, List[float]],
    title: str = "Sharpe Ratio vs Transaction Cost",
    figsize: Tuple[int, int] = (8, 5),
    save_path: Optional[Path] = None
) -> None:
    """
    Plot Sharpe ratio across different cost levels.
    
    Args:
        cost_grid: List of cost levels in bps
        sharpe_by_cost: Dict of method -> list of Sharpe ratios
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
    """
    if not HAVE_MPL:
        return
    
    set_publication_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for method, sharpes in sharpe_by_cost.items():
        ax.plot(cost_grid, sharpes, marker='o', label=method, linewidth=2)
    
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    
    ax.set_xlabel('Round-trip Cost (bps)')
    ax.set_ylabel('Annualized Sharpe Ratio')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    plt.show()


def plot_rolling_sharpe(
    eq: pd.Series,
    window_bars: int = None,
    title: str = "Rolling Sharpe Ratio",
    figsize: Tuple[int, int] = (10, 4),
    save_path: Optional[Path] = None
) -> None:
    """
    Plot rolling Sharpe ratio.
    
    Args:
        eq: Equity curve series
        window_bars: Rolling window size
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
    """
    if not HAVE_MPL:
        return
    
    set_publication_style()
    
    rolling_sharpe = backtest.compute_rolling_sharpe(eq, window_bars)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(rolling_sharpe.index, rolling_sharpe.values, linewidth=1.5)
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax.axhline(1, color='green', linestyle=':', linewidth=1, alpha=0.7)
    ax.axhline(2, color='green', linestyle=':', linewidth=1, alpha=0.7)
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Rolling Sharpe Ratio')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    plt.show()


def plot_monthly_returns_heatmap(
    eq: pd.Series,
    title: str = "Monthly Returns Heatmap",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[Path] = None
) -> None:
    """
    Plot monthly returns as a heatmap.
    
    Args:
        eq: Equity curve series
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
    """
    if not HAVE_MPL:
        return
    
    set_publication_style()
    
    monthly = backtest.compute_monthly_returns(eq)
    
    # Reshape to year x month matrix
    monthly.index = pd.to_datetime(monthly.index)
    pivot = monthly.to_frame('ret')
    pivot['year'] = pivot.index.year
    pivot['month'] = pivot.index.month
    matrix = pivot.pivot(index='year', columns='month', values='ret')
    
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(matrix.values * 100, cmap='RdYlGn', aspect='auto', 
                   vmin=-10, vmax=10)
    
    # Labels
    ax.set_xticks(range(12))
    ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Return (%)')
    
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    plt.show()


# =============================================================================
# LATEX TABLE GENERATION
# =============================================================================

def generate_performance_table(
    results: pd.DataFrame,
    caption: str = "Portfolio Performance Summary",
    label: str = "tab:performance"
) -> str:
    """
    Generate LaTeX table of portfolio performance metrics.
    
    Args:
        results: DataFrame with performance metrics
        caption: Table caption
        label: LaTeX label
        
    Returns:
        LaTeX table string
    """
    # Format numerical columns
    formatted = results.copy()
    
    for col in ['total_return', 'CAGR', 'max_dd', 'vol_ann']:
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(lambda x: f'{x:.2%}')
    
    for col in ['ann_sharpe', 'calmar', 'sortino']:
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(lambda x: f'{x:.2f}')
    
    # Generate LaTeX
    latex = formatted.to_latex(
        index=True,
        escape=False,
        caption=caption,
        label=label,
        column_format='l' + 'r' * len(formatted.columns)
    )
    
    return latex


def generate_strategy_selection_table(
    strategies: pd.DataFrame,
    top_n: int = 20,
    sort_by: str = 'sharpe_val',
    caption: str = "Top Strategies by Validation Sharpe",
    label: str = "tab:strategies"
) -> str:
    """
    Generate LaTeX table of selected strategies.
    
    Args:
        strategies: DataFrame of strategy results
        top_n: Number of top strategies to include
        sort_by: Column to sort by
        caption: Table caption
        label: LaTeX label
        
    Returns:
        LaTeX table string
    """
    # Select columns
    cols = ['ticker', 'session', 'h', 'side', 'sharpe_val', 
            'alpha_val', 'beta_mkt_val', 'factor_r2_val']
    cols = [c for c in cols if c in strategies.columns]
    
    # Sort and take top N
    df = strategies.sort_values(sort_by, ascending=False).head(top_n)[cols]
    
    # Format
    for col in ['sharpe_val', 'alpha_val', 'beta_mkt_val', 'factor_r2_val']:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: f'{x:.3f}' if pd.notna(x) else 'N/A')
    
    latex = df.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label=label,
        float_format='%.3f'
    )
    
    return latex


def generate_cost_stress_table(
    cost_grid: List[float],
    results: Dict[str, Dict[str, float]],
    caption: str = "Performance Across Transaction Cost Levels",
    label: str = "tab:cost_stress"
) -> str:
    """
    Generate LaTeX table of cost stress test results.
    
    Args:
        cost_grid: List of cost levels in bps
        results: Dict of method -> {cost: sharpe}
        caption: Table caption
        label: LaTeX label
        
    Returns:
        LaTeX table string
    """
    # Build DataFrame
    data = []
    for method, cost_results in results.items():
        row = {'Method': method}
        for cost in cost_grid:
            row[f'{int(cost)} bps'] = cost_results.get(cost, np.nan)
        data.append(row)
    
    df = pd.DataFrame(data).set_index('Method')
    
    # Format
    df = df.applymap(lambda x: f'{x:.2f}' if pd.notna(x) else 'N/A')
    
    latex = df.to_latex(
        escape=False,
        caption=caption,
        label=label
    )
    
    return latex


def save_latex_table(
    latex_string: str,
    filename: str,
    output_dir: Path = None
) -> None:
    """
    Save LaTeX table to file.
    
    Args:
        latex_string: LaTeX table content
        filename: Output filename (without extension)
        output_dir: Output directory
    """
    if output_dir is None:
        output_dir = config.LATEX_DIR
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = output_dir / f'{filename}.tex'
    
    with open(filepath, 'w') as f:
        f.write(latex_string)
    
    print(f"Saved LaTeX table to {filepath}")


def generate_all_tables(
    fold_results: pd.DataFrame,
    portfolio_performance: pd.DataFrame,
    cost_stress_results: Optional[Dict] = None
) -> Dict[str, str]:
    """
    Generate all LaTeX tables for the paper.
    
    Args:
        fold_results: Strategy fold results DataFrame
        portfolio_performance: Portfolio performance DataFrame
        cost_stress_results: Cost stress test results (optional)
        
    Returns:
        Dict of table_name -> LaTeX string
    """
    tables = {}
    
    # Strategy selection table
    tables['top_strategies_sharpe'] = generate_strategy_selection_table(
        fold_results,
        top_n=20,
        sort_by='sharpe_val',
        caption="Top 20 Strategies by Validation Sharpe Ratio",
        label="tab:top_sharpe"
    )
    
    # Performance comparison table
    tables['portfolio_performance'] = generate_performance_table(
        portfolio_performance,
        caption="Portfolio Performance Comparison",
        label="tab:performance"
    )
    
    # Cost stress test table
    if cost_stress_results:
        tables['cost_stress'] = generate_cost_stress_table(
            config.COST_GRID_BPS,
            cost_stress_results,
            caption="Sharpe Ratio Sensitivity to Transaction Costs",
            label="tab:cost_stress"
        )
    
    return tables


def save_all_tables(tables: Dict[str, str], output_dir: Path = None) -> None:
    """
    Save all generated LaTeX tables to disk.
    
    Args:
        tables: Dict of table_name -> LaTeX string
        output_dir: Output directory
    """
    for name, latex in tables.items():
        save_latex_table(latex, name, output_dir)


def save_figure(
    fig,
    filename: str,
    output_dir: Path = None,
    formats: List[str] = None
) -> None:
    """
    Save matplotlib figure in multiple formats.
    
    Args:
        fig: matplotlib figure
        filename: Base filename (without extension)
        output_dir: Output directory
        formats: List of formats ('pdf', 'png', 'svg')
    """
    if output_dir is None:
        output_dir = config.FIGURES_DIR
    
    if formats is None:
        formats = ['pdf', 'png']
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for fmt in formats:
        filepath = output_dir / f'{filename}.{fmt}'
        fig.savefig(filepath, format=fmt, bbox_inches='tight', dpi=300)
        print(f"Saved figure to {filepath}")

