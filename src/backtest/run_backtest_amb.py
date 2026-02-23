import os
import matplotlib.pyplot as plt
import pandas as pd

from .config import DATASETS, OUT_DIR, FIG_DIR
from .runner import run_dataset


def main():
    all_summaries = []
    all_backtests = {}

    for label, path in DATASETS.items():
        print(f"\n=== Running: {label} ===")
        print(f"File: {path}")

        bt, summ = run_dataset(label, path)

        bt_out = os.path.join(OUT_DIR, f"{label}_ml_longshort_backtest_quarterly.csv")
        summ_out = os.path.join(OUT_DIR, f"{label}_ml_cost_sensitivity_summary.csv")
        bt.to_csv(bt_out, index=False)
        summ.to_csv(summ_out, index=False)
        print(f"Saved: {bt_out}")
        print(f"Saved: {summ_out}")

        all_summaries.append(summ)
        all_backtests[label] = bt

    all_perf = pd.concat(all_summaries, ignore_index=True)
    all_csv = os.path.join(OUT_DIR, "ALL_models_cost_sensitivity_comparison.csv")
    all_perf.to_csv(all_csv, index=False)
    print(f"\nSaved combined comparison: {all_csv}")

    comp10 = all_perf[all_perf["cost_bps"] == 10].sort_values("sharpe_ann", ascending=False)
    print("\n=== MODEL COMPARISON @ cost = 10 bps ===")
    print(comp10.to_string(index=False))

    print("\n=== Annualized Sharpe by cost (pivot) ===")
    print(all_perf.pivot(index="dataset", columns="cost_bps", values="sharpe_ann"))

    print("\n=== Cumulative Return by cost (pivot) ===")
    print(all_perf.pivot(index="dataset", columns="cost_bps", values="cumulative_return"))

    print("\n=== Max Drawdown by cost (pivot) ===")
    print(all_perf.pivot(index="dataset", columns="cost_bps", values="max_drawdown"))

    plt.figure()
    for label, bt in all_backtests.items():
        eq = (1.0 + (bt["port_ret_gross"] - (10/10000.0)*bt["turnover"].fillna(0.0))).cumprod()
        plt.plot(bt["qdate"], eq, label=label)
    plt.title("Equity Curves (Net of 10 bps per 1.0 turnover)")
    plt.xlabel("Quarter")
    plt.ylabel("Equity")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, "equity_curves.png"), dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    for label in DATASETS.keys():
        sub = all_perf[all_perf["dataset"] == label].sort_values("cost_bps")
        plt.plot(sub["cost_bps"], sub["sharpe_ann"], marker="o", label=label)
    plt.title("Cost Sensitivity: Annualized Sharpe vs Transaction Cost")
    plt.xlabel("Cost (bps per 1.0 turnover)")
    plt.ylabel("Annualized Sharpe")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, "sharpe_cost_sensitivity.png"), dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    for label in DATASETS.keys():
        sub = all_perf[all_perf["dataset"] == label].sort_values("cost_bps")
        plt.plot(sub["cost_bps"], sub["cumulative_return"], marker="o", label=label)
    plt.title("Cost Sensitivity: Cumulative Return vs Transaction Cost")
    plt.xlabel("Cost (bps per 1.0 turnover)")
    plt.ylabel("Cumulative Return")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(FIG_DIR, "cumret_cost_sensitivity.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved plots to figures/:")
    print(" - equity_curves.png")
    print(" - sharpe_cost_sensitivity.png")
    print(" - cumret_cost_sensitivity.png")


if __name__ == "__main__":
    main()
