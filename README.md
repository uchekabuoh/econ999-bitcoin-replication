# Monetary Policy and Bitcoin Returns: Replication Package

Replication code and data for:

> Kabuoh, Uchechukwu Lawrence. *Monetary Policy and Bitcoin Returns: Evidence from Canada during the COVID-19 Pandemic.* Directed research project (ECON 999), Department of Economics, University of Alberta. First version June 2025; revised December 2026.

The paper asks whether Canadian interest rates affected Bitcoin returns between March 2020 and May 2023. It estimates ARIMA and ARMAX models on daily data and finds no significant effect of either the long-term real return bond yield or the overnight money market financing rate. Other crypto-asset prices and wallet-user growth, by contrast, are positively associated with returns.

## Contents

```
data/Data.dta                 Analysis dataset (605 daily observations, 109 variables)
python/replicate.py           Reproduces Table 1, ADF tests, Tables 2-4 and figures
tests/test_replication.py     Checks the Python output against the published numbers
stata/replicate.do            Same analysis in Stata (the software used for the paper)
output/                       Results produced by python/replicate.py (CSV, JSON, PNG)
paper/                        Paper (PDF and LaTeX source, figures)
requirements.txt              Python dependencies
```

## How to run

### Python on Windows (VS Code terminal)

Run every command from the repository root. Each command calls the virtual environment's Python directly, so you never need to activate it.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe python\replicate.py
.\.venv\Scripts\python.exe -m pytest -q
```

### Python on macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python python/replicate.py
.venv/bin/python -m pytest -q
```

`replicate.py` takes about 20 seconds and writes everything to `output/`. The tests run the script again and check it against the paper (8 tests).

### Stata

From the repository root, run `do stata/replicate.do`. The log goes to `output/stata_log.txt`. The do-file is a cleaned version of the original analysis script and uses the same commands that produced the published tables.

## What is reproduced

| Paper | Python output | Match |
|---|---|---|
| Table 1, summary statistics | `output/table1_summary_statistics.csv` | Exact (4 decimals) |
| ADF tests (Section 6.1) | `output/adf_tests.csv` | Exact (p = 0.4995 for log price) |
| Table 2, ARIMA(0,1,0) | `output/table2_arima010.csv` | Coefficient, its robust SE, σ and BIC exact; σ's SE differs |
| Table 3, ARIMA(1,1,1) | `output/table3_arima111.csv` | Coefficients and BIC exact; robust SEs of AR/MA terms differ (see below) |
| Table 4, ARMAX | `output/table4_armax.csv` | Coefficients to 3 significant digits; most SEs within 2% |
| Figures 1-3 | `output/figures/*.png` | Same series; redrawn in Python |

**Why some standard errors differ.** The AR and MA roots nearly cancel (−0.86 and 0.76 in Table 4), so the likelihood is almost flat in those directions. Python and Stata compute the robust (sandwich) covariance matrix with different numerical derivatives, and in a flat region that changes the AR, MA and σ standard errors noticeably. The regressor standard errors barely change. The published tables report Stata's values. One consequence: the Wikipedia coefficient has p = 0.098 in Stata and p = 0.105 in Python, so its single star depends on the software.

**Correction to the original analysis.** The original do-file included a regressor named `R2`, which the first version of the paper reported as the square of the bond yield. In `Data.dta`, however, `R2` is the Bank of Canada's overnight money market financing rate (the square of the yield is `R22`). Table 4 is reproduced exactly with the overnight rate and not with the squared yield, so the revised paper labels the row correctly. The coefficient is small and not significant either way, so the conclusions do not change.

## Data sources

| Variable (paper) | Column in `Data.dta` | Source and series | Use | Link |
|---|---|---|---|---|
| Bitcoin closing price, CAD | `BTCCAD` → `logp` | Yahoo Finance via `yfinance`, ticker BTC-CAD | Dependent variable (log return) | [yfinance](https://pypi.org/project/yfinance/) |
| Average price of other crypto-assets, CAD | `Avg_Price` | Yahoo Finance via `yfinance`: ADA, BCH, BNB, DOGE, ETH, HBAR, LINK, TRX, USDC, USDT, XLM, XRP (all -CAD) | Control (demand spillover) | [yfinance](https://pypi.org/project/yfinance/) |
| Real return bond yield, long-term (%) | `R9` → `R` | Bank of Canada, selected bond yields | Interest rate of interest | [Bank of Canada](https://www.bankofcanada.ca/rates/interest-rates/lookup-bond-yields/) |
| Overnight money market financing rate (%) | `R2` | Bank of Canada, money market rates | Direct policy-rate measure | [Bank of Canada](https://www.bankofcanada.ca/rates/interest-rates/) |
| My Wallet number of users | `MWNUS` → `logMW` | Nasdaq Data Link, Blockchain.com dataset (BCHAIN/MWNUS) | Control (adoption) | [Nasdaq Data Link](https://data.nasdaq.com/) |
| Total bitcoins in circulation | `TOTBC` → `logTOTBC` | Nasdaq Data Link, Blockchain.com dataset (BCHAIN/TOTBC) | Control (supply) | [Nasdaq Data Link](https://data.nasdaq.com/) |
| Wikipedia page views, "Bitcoin" | `Bitcoin` → `logwikv` | Wikimedia Pageviews Analysis, en.wikipedia.org | Control (attention) | [Pageviews](https://pageviews.wmcloud.org/) |
| USD-CAD exchange rate | `FXN` → `X = 1/FXN` | CAD per USD, inverted to USD per CAD | Control (macro conditions, currency translation) | [yfinance](https://pypi.org/project/yfinance/) |

The time index `T` counts calendar days from 1 March 2020 (T = 3 is 3 March 2020). The dataset keeps only the 605 days on which every series is published. A daily return needs the previous calendar day to be observed, so 434 returns enter estimation.

**Data terms.** Bank of Canada and Wikimedia data are generally available for reuse with attribution. Yahoo Finance and Nasdaq Data Link have their own terms of use. Check them before making this repository public. If redistribution is not allowed, keep `data/` out of the public repository and describe how to download the series.

## Methods: how each test and statistic is computed

- **Summary statistics (Table 1).** Mean and standard deviation (n − 1 denominator) over the 605 days. Skewness and kurtosis are the moment-based estimators Stata reports: m₃/m₂^(3/2) and m₄/m₂², where m_k is the k-th central moment. A normal distribution has kurtosis 3.
- **Augmented Dickey–Fuller test (Section 6.1).** Regress Δy_t on a constant and y_{t−1}, using only days where y_{t−1} is observed. The statistic is t = ρ̂ / se(ρ̂) under H₀: ρ = 0 (unit root). The p-value is MacKinnon's approximate p-value for the constant-only case, which is what Stata's `dfuller` reports. The same test is then applied to the first difference.
- **ARIMA and ARMAX estimation (Tables 2–4).** Regression with ARMA errors, y_t = b₀ + x_t′b + u_t with u_t = φu_{t−1} + ν_t + θν_{t−1}, estimated by exact maximum likelihood with the Kalman filter, which also handles missing days. Because the likelihood is flat, the Python code tries several starting values, keeps the highest likelihood, and polishes it with Nelder–Mead and BFGS.
- **Robust standard errors.** Huber–White sandwich (quasi-maximum likelihood) covariance, Stata's `vce(robust)`. It stays valid if the errors are not normal, which matters for fat-tailed crypto returns.
- **z-tests and significance stars.** z = b̂ / se(b̂), compared with the standard normal; stars at the 10%, 5% and 1% levels. The paper also forms a 95% confidence interval for the bond-yield coefficient, b̂ ± 1.96·se.
- **Schwarz Bayesian information criterion.** BIC = −2 ln L + k ln N, where k is the number of estimated parameters, including σ², and N = 434 is the number of observations used (Stata's `estat ic`). Lower is better. It chooses ARIMA(0,1,0) over ARIMA(1,1,1).
- **ACF and PACF (Figure 3).** Autocorrelations of daily log returns up to 40 lags, with ±1.96/√N bands.

## Citation

Kabuoh, U. L. (2026). *Monetary Policy and Bitcoin Returns: Evidence from Canada during the COVID-19 Pandemic.* Directed research project, University of Alberta. Replication package.

Contact: Uchechukwu Lawrence Kabuoh, lawrencekabuoh@gmail.com
