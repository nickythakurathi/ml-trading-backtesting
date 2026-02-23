# ML Trading Backtesting: Quarterly Stock Return Prediction (2000–2024)

Author: Nicky Thakurathi

---

## Overview

This project implements a machine learning–based trading backtesting framework to evaluate whether firm-level accounting and market variables can predict next-quarter stock returns.

A unified Python pipeline is used to train predictive models, generate quarterly forecasts, construct long–short portfolios, and evaluate performance under realistic transaction costs.

Three datasets are compared:

- Model A: Accounting variables  
- Model M: Market variables  
- Model B: Combined accounting and market variables  

The objective is to assess both statistical predictability and economic viability.

---

## Objectives

- Evaluate out-of-sample stock return predictability using machine learning
- Compare accounting, market, and combined feature sets
- Measure the impact of turnover and transaction costs
- Perform robustness checks using cost sensitivity analysis
- Generate reproducible empirical results

---

## Project Structure

Week5-ML-Trading-Backtest/

- notebooks/        (Jupyter notebook and HTML report)  
- outputs/          (Generated CSV results)  
- figures/          (Generated plots)  
- src/              (Supporting code)  
- requirements.txt  (Python dependencies)  
- README.md

---

## Data Description

The analysis uses quarterly U.S. equity data with firm-level fundamentals and market variables.

Key columns:

- permno     — unique firm identifier  
- qdate      — quarter-end date  
- ret_q_next — next-quarter stock return (target)  

Raw CRSP/Compustat data are excluded due to licensing restrictions.

---

## Feature Sets

### Model A — Accounting Variables

roe, roa, npm, gpm, GProf  
de_ratio, debt_capital, cash_debt  
at_turn, inv_turn, invt_act, rect_act  
divyield  

### Model M — Market Variables

VOL, SHROUT, ret_q, sprtrn, DLRET  

### Model B — Combined Variables

Model A + Model M predictors.

---

## Modeling Pipeline

All datasets are evaluated using the same baseline pipeline:

- StandardScaler  
- Ridge Regression (alpha = 10)

Using a consistent model ensures fair comparison across feature sets.

---

## Backtesting Framework

### Walk-Forward Evaluation

The backtest follows an expanding-window design.

For each quarter:

1. Train on all previous data  
2. Predict current-quarter returns  
3. Form portfolios  
4. Record performance  

This prevents look-ahead bias.

### Portfolio Construction

Each quarter:

- Long: top 10% predicted returns  
- Short: bottom 10% predicted returns  
- Equal weights  

The portfolio is dollar-neutral.

### Turnover

Turnover is computed as:

0.5 × sum(|w_t − w_{t−1}|)

This measures trading intensity.

---

## Transaction Cost Modeling

Transaction costs are modeled as basis points per unit of turnover.

Evaluated levels:

- 0 bps  
- 10 bps  
- 25 bps  
- 50 bps  

Net Return = Gross Return − (Cost × Turnover)

---

## Performance Metrics

Reported metrics:

- Cumulative return  
- Maximum drawdown  
- Average turnover  
- Mean return  
- Volatility  
- Sharpe ratio  
- Sample coverage  

These provide statistical and economic evaluation.

---

## Results Summary

Main findings:

- Model B (Combined) performs best overall
- Model A is stable but moderate
- Model M shows very high turnover
- Market-only strategies degrade after costs
- Combining features improves robustness

At 10 bps cost, Model B achieves the highest Sharpe ratio and cumulative return.

Results align with prior research showing weak short-horizon predictability.

---

## Output Files

Generated outputs include:

Per dataset:

- *_ml_longshort_backtest_quarterly.csv  
- *_ml_cost_sensitivity_summary.csv  

Combined:

- ALL_models_cost_sensitivity_comparison.csv  

Figures:

- Equity curves  
- Sharpe comparison  
- Cumulative return comparison  
- Cost sensitivity plots  

Files are saved to the directory specified in the script.

---

## Installation

Install dependencies:

pip install pandas numpy matplotlib scikit-learn

or

pip install -r requirements.txt

---

## Usage

1. Check dataset paths in the script
2. Run the main script:

python your_script_name.py

or run the notebook.

3. Results and figures are generated automatically.

---

## Interpretation

Statistical predictability does not guarantee economic profitability.

High turnover makes strategies vulnerable to transaction costs.

Realistic backtesting is essential in quantitative finance research.

---

## Limitations and Future Work

Limitations:

- Single baseline ML model
- Simplified cost model
- No market impact modeling

Future work:

- Nonlinear models
- Alternative weighting schemes
- Dynamic cost modeling
- Risk optimization

---

## License

For academic and educational use only.
