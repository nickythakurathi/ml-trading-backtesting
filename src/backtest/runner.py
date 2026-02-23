import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from .config import TARGET, ID_COL, DATE_COL, TOP_Q, BOT_Q, COST_BPS_GRID
from .portfolio import make_decile_weights, calc_turnover, compute_portfolio_return
from .utils import sharpe_ratio, annualize_sharpe, max_drawdown


def run_dataset(label: str, path: str):
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values([DATE_COL, ID_COL])

    y = df[TARGET].astype(float)
    X = df.drop(columns=[TARGET])

    feature_cols = [c for c in X.columns if c not in [ID_COL, DATE_COL]]
    X_feat = X[feature_cols]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0))
    ])

    years = df[DATE_COL].dt.year
    train_mask = years <= 2016
    test_mask = years >= 2017  # kept for parity with original run

    model.fit(X_feat[train_mask], y[train_mask])
    df["pred"] = model.predict(X_feat)

    backtest_rows = []
    w_prev = None

    for q, sub in df.groupby(DATE_COL):
        preds = sub.set_index(ID_COL)["pred"]
        realized = sub.set_index(ID_COL)[TARGET]

        w = make_decile_weights(preds, TOP_Q, BOT_Q)
        turn = calc_turnover(w, w_prev)
        port_ret = compute_portfolio_return(w, realized)

        backtest_rows.append({
            "qdate": q,
            "port_ret_gross": port_ret,
            "turnover": turn,
            "n_long": int((w > 0).sum()),
            "n_short": int((w < 0).sum()),
            "n_universe": int(len(w))
        })

        w_prev = w

    bt = pd.DataFrame(backtest_rows).sort_values("qdate")
    bt["equity_gross"] = (1.0 + bt["port_ret_gross"]).cumprod()
    bt["max_drawdown_gross"] = max_drawdown(bt["equity_gross"])

    summaries = []
    for cost_bps in COST_BPS_GRID:
        cost = (cost_bps / 10000.0) * bt["turnover"].fillna(0.0)
        bt[f"port_ret_net_{cost_bps}"] = bt["port_ret_gross"] - cost
        bt[f"equity_net_{cost_bps}"] = (1.0 + bt[f"port_ret_net_{cost_bps}"]).cumprod()

        sr_q = sharpe_ratio(bt[f"port_ret_net_{cost_bps}"])
        sr_ann = annualize_sharpe(sr_q, periods_per_year=4)

        summaries.append({
            "dataset": label,
            "cost_bps": cost_bps,
            "cumulative_return": float(bt[f"equity_net_{cost_bps}"].iloc[-1] - 1.0),
            "max_drawdown": max_drawdown(bt[f"equity_net_{cost_bps}"]),
            "avg_turnover": float(bt["turnover"].mean()),
            "sharpe_q": sr_q,
            "sharpe_ann": sr_ann,
            "n_quarters": int(bt.shape[0]),
            "start_q": str(bt["qdate"].min().date()),
            "end_q": str(bt["qdate"].max().date()),
            "n_features": int(len(feature_cols)),
            "n_rows": int(df.shape[0])
        })

    summary_df = pd.DataFrame(summaries)
    return bt, summary_df
