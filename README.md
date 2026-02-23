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

## Why This Project Matters

This project demonstrates end-to-end quantitative research and implementation skills:

- Financial data handling and validation  
- Machine learning model development  
- Walk-forward backtesting without look-ahead bias  
- Transaction cost modeling  
- Performance evaluation and risk analysis  
- Reproducible workflow  

This reflects industry-standard practices in quantitative finance.

---

## Project Structure

Week5-ML-Trading-Backtest/

- notebooks/        Jupyter notebook  
- outputs/          Generated CSV results  
- figures/          Generated plots  
- src/              Backtesting modules  
- requirements.txt  Python dependencies  
- README.md

---

## Data Description

The analysis uses quarterly U.S. equity data.

Key columns:

- permno     — firm identifier  
- qdate      — quarter-end date  
- ret_q_next — next-quarter return  

Raw CRSP/Compustat data are excluded due to licensing restrictions.

---

## Feature Sets

### Model A — Accounting

roe, roa, npm, gpm, GProf  
de_ratio, debt_capital, cash_debt  
at_turn, inv_turn, invt_act, rect_act  
divyield  

### Model M — Market

VOL, SHROUT, ret_q, sprtrn, DLRET  

### Model B — Combined

Model A + Model M variables

---

## Modeling Pipeline

All datasets use:

- StandardScaler  
- Ridge Regression (alpha = 10)

---

## Backtesting Framework

### Walk-Forward Evaluation

For each quarter:

1. Train on past data  
2. Predict returns  
3. Form portfolios  
4. Measure performance  

Prevents look-ahead bias.

### Portfolio Construction

- Long: top 10% predictions  
- Short: bottom 10% predictions  
- Equal weight  

Dollar-neutral portfolio.

### Turnover

0.5 × sum(|w_t − w_{t−1}|)

---

## Transaction Costs

Evaluated at:

- 0 bps  
- 10 bps  
- 25 bps  
- 50 bps  

Net Return = Gross − Cost × Turnover

---

## Performance Metrics

- Cumulative return  
- Max drawdown  
- Turnover  
- Sharpe ratio  
- Volatility  

---

## Results Summary

- Combined model performs best  
- Accounting model is stable  
- Market model has high turnover  
- Costs reduce weak signals  
- Combined features improve robustness  

---

## Outputs

Generated files:

- Backtest CSVs  
- Cost summary CSVs  
- Comparison CSV  
- Plots  

Saved to output directory.

---

## Installation

pip install pandas numpy matplotlib scikit-learn

or

pip install -r requirements.txt

---

## Usage

python your_script_name.py

or run the notebook.

---

## Interpretation

Statistical predictability does not guarantee profitability.

Turnover and costs dominate performance.

---

## Limitations

- Single ML model  
- Simplified costs  
- No market impact  

---

## License

Academic and educational use only.