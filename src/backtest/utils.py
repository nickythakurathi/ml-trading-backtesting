import numpy as np
import pandas as pd


def sharpe_ratio(x: pd.Series) -> float:
    if x.std(ddof=1) == 0:
        return np.nan
    return float(x.mean() / x.std(ddof=1))


def annualize_sharpe(sharpe_per_period: float, periods_per_year: int) -> float:
    return float(sharpe_per_period * np.sqrt(periods_per_year))


def max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    dd = equity_curve / running_max - 1.0
    return float(dd.min()) if len(dd) else np.nan
