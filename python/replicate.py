"""
Replication code for:
  Kabuoh, U. L. "Monetary Policy and Bitcoin Returns: Evidence from Canada during the COVID-19 Pandemic."
  Directed research project (ECON 999), University of Alberta.

Reproduces Table 1 (summary statistics), the ADF unit-root tests, Tables 2-3 (ARIMA models),
Table 4 (ARMAX model) and the figures, from data/Data.dta.

Run from the repository root:
  Windows (VS Code terminal):  .\\.venv\\Scripts\\python.exe python\\replicate.py
  macOS / Linux:               .venv/bin/python python/replicate.py

Outputs are written to output/.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, pacf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Data.dta"
OUT = ROOT / "output"
FIG = OUT / "figures"

# Variables as they appear in the paper (Table 1 order) -> column in Data.dta
LEVELS = {
    "Real return bond yield, long-term (%)": "R",
    "Bitcoin price (log)": "logp",
    "Average price of other crypto-assets (CAD)": "Avg_Price",
    "My Wallet number of users (log)": "logMW",
    "Wikipedia page views (log)": "logwikv",
    "Bitcoin supply (log)": "logTOTBC",
    "USD-CAD (USD per CAD)": "X",
}

# Table 4 regressors (all enter in first differences), in the paper's order.
# NOTE: the original do-file used "R2", which in Data.dta is the Bank of Canada overnight money
# market financing rate (not the square of the bond yield). Table 4 is reproduced exactly with it.
ARMAX_REGRESSORS = {
    "Real return bond yield, long-term": "R",
    "Overnight money market financing rate": "R2",
    "Average price of other crypto-assets": "Avg_Price",
    "My Wallet number of users": "logMW",
    "Wikipedia page views": "logwikv",
    "Bitcoin supply": "logTOTBC",
    "USD-CAD": "X",
}


def load() -> pd.DataFrame:
    """Load the data and place it on a calendar-day index T (T=3 is 3 March 2020).

    Days on which any series is unpublished (weekends, holidays, other gaps) are missing rows,
    exactly as with `tsset T` in Stata. A first difference is defined only when the previous
    calendar day is observed, which is what Stata's D. operator does with gaps.
    """
    df = pd.read_stata(DATA)
    df["T"] = df["T"].astype(int)
    df = df.set_index("T").sort_index()
    return df.reindex(range(df.index.min(), df.index.max() + 1))


def diff(full: pd.DataFrame, col: str) -> pd.Series:
    return full[col] - full[col].shift(1)


# --------------------------------------------------------------------------- Table 1
def table1(full: pd.DataFrame) -> pd.DataFrame:
    obs = full.dropna(subset=["logp"])
    rows = []
    for label, col in LEVELS.items():
        s = obs[col].astype(float)
        rows.append({
            "Variable": label, "Obs": int(s.count()), "Mean": s.mean(), "Std. dev.": s.std(ddof=1),
            # Stata's summarize, detail reports the moment-based (biased) skewness and kurtosis
            "Skewness": ((s - s.mean()) ** 3).mean() / s.std(ddof=0) ** 3,
            "Kurtosis": ((s - s.mean()) ** 4).mean() / s.std(ddof=0) ** 4,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- ADF tests
def adf(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller test with a constant and no lagged differences (Stata `dfuller`).

    Regression:  Delta y_t = a + rho * y_{t-1} + e_t   (only where y_{t-1} is observed).
    Test statistic: t = rho_hat / se(rho_hat).  H0: rho = 0 (unit root).
    p-value: MacKinnon (1994, 2010) approximate p-value for the constant-only case.
    """
    d = pd.DataFrame({"dy": series - series.shift(1), "ly": series.shift(1)}).dropna()
    res = sm.OLS(d["dy"], sm.add_constant(d["ly"])).fit()
    t = float(res.tvalues["ly"])
    return {"t_stat": t, "p_value": float(mackinnonp(t, regression="c", N=1)), "n": int(len(d))}


# --------------------------------------------------------------------------- ARIMA / ARMAX
def fit_arma(y: pd.Series, X: pd.DataFrame | None, ar: int, ma: int) -> dict:
    """Regression with ARMA(ar, ma) errors, estimated by exact maximum likelihood (Kalman filter).

    Model:  y_t = b0 + x_t' b + u_t,   u_t = phi u_{t-1} + nu_t + theta nu_{t-1},  nu_t ~ N(0, s^2).
    This is Stata's `arima y x, ar(1) ma(1)`; with no x it is `arima`, arima(p,1,q) on the level.
    Missing days are handled by the Kalman filter, as in Stata.

    Standard errors: robust (Huber-White sandwich, quasi-maximum likelihood), Stata's vce(robust).
    z-statistics: z = b_hat / se(b_hat), compared with the standard normal.
    BIC: -2 lnL + k ln(N), where N is the number of observations actually used (Stata's estat ic).
    Because the AR and MA roots nearly cancel, the likelihood is flat; several starting values are
    tried and the fit with the highest log likelihood is kept.
    """
    y = y.copy()
    Xc = pd.DataFrame({"Constant": np.ones(len(y))}, index=y.index)
    if X is not None:
        Xc = pd.concat([X, Xc], axis=1)
    bad = Xc.isna().any(axis=1)
    y[bad] = np.nan
    Xc = Xc.fillna(0.0)
    n_used = int(y.notna().sum())

    model = SARIMAX(y, exog=Xc, order=(ar, 0, ma), trend="n")
    starts = [None]
    if ar or ma:
        base = model.start_params.copy()
        for phi in (-0.8, 0.0, 0.8):
            for theta in (-0.7, 0.0, 0.7):
                s = base.copy()
                k = Xc.shape[1]
                if ar:
                    s[k] = phi
                if ma:
                    s[k + ar] = theta
                starts.append(s)
    best = None
    for s in starts:
        try:
            r = model.fit(start_params=s, disp=False, maxiter=5000, method="lbfgs")
        except Exception:
            continue
        if best is None or r.llf > best.llf + 1e-9:
            best = r
    # Polish the best fit: Nelder-Mead then BFGS with tight tolerances (the surface is flat).
    for method, kw in (("nm", dict(maxiter=20000, xtol=1e-10, ftol=1e-12)), ("bfgs", dict(maxiter=5000, gtol=1e-10))):
        r = model.fit(start_params=best.params.values, disp=False, method=method, **kw)
        if r.llf > best.llf:
            best = r
    best = model.smooth(best.params.values, cov_type="robust")
    k = len(best.params)
    params = best.params.rename({"ar.L1": "AR(1)", "ma.L1": "MA(1)"})
    bse = best.bse.rename({"ar.L1": "AR(1)", "ma.L1": "MA(1)"})
    sigma = float(np.sqrt(params["sigma2"]))
    sigma_se = float(bse["sigma2"] / (2 * sigma))  # delta method
    params = params.drop("sigma2")
    bse = bse.drop("sigma2")
    z = params / bse
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(np.abs(z)))
    return {
        "params": params.to_dict(), "se": bse.to_dict(), "p": dict(zip(params.index, p)),
        "sigma": sigma, "sigma_se": sigma_se, "llf": float(best.llf), "n": n_used,
        "bic": float(-2 * best.llf + k * np.log(n_used)),
    }


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def coef_table(res: dict, labels: dict | None = None) -> pd.DataFrame:
    rows = []
    for name, b in res["params"].items():
        rows.append({"Variable": (labels or {}).get(name, name), "Estimate": b, "Std. error": res["se"][name],
                     "p-value": res["p"][name], "Sig.": stars(res["p"][name])})
    rows.append({"Variable": "sigma", "Estimate": res["sigma"], "Std. error": res["sigma_se"],
                 "p-value": np.nan, "Sig.": ""})
    rows.append({"Variable": "BIC", "Estimate": res["bic"], "Std. error": np.nan, "p-value": np.nan, "Sig.": ""})
    rows.append({"Variable": "Observations used", "Estimate": res["n"], "Std. error": np.nan,
                 "p-value": np.nan, "Sig.": ""})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def figures(full: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    series = {"bond_yield": ("R", "Real return bond yield (%)"), "bitcoin_price": ("logp", "Bitcoin price (log CAD)"),
              "avg_crypto_price": ("Avg_Price", "Avg. price, other crypto (CAD)"),
              "mywallet_users": ("logMW", "My Wallet users (log)"), "wikipedia_views": ("logwikv", "Wikipedia views (log)"),
              "bitcoin_supply": ("logTOTBC", "Bitcoin supply (log)"), "usd_cad": ("X", "USD-CAD (USD per CAD)")}
    for fname, (col, label) in series.items():
        s = full[col].dropna()
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.plot(s.index, s.values, lw=0.8, color="#1f3a6b")
        ax.set_xlabel("T (calendar days from 1 March 2020)")
        ax.set_ylabel(label)
        fig.tight_layout()
        fig.savefig(FIG / f"{fname}.png", dpi=200)
        plt.close(fig)

    r = diff(full, "logp")
    lags = 40
    a = acf(r, nlags=lags, missing="conservative")
    pa = pacf(r.dropna().values, nlags=lags)
    n = r.notna().sum()
    for fname, vals, title in (("acf_returns", a, "Autocorrelations of Bitcoin log returns"),
                               ("pacf_returns", pa, "Partial autocorrelations of Bitcoin log returns")):
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ax.vlines(range(1, lags + 1), 0, vals[1:], color="#1f3a6b")
        ax.plot(range(1, lags + 1), vals[1:], "o", ms=3, color="#1f3a6b")
        band = 1.96 / np.sqrt(n)
        ax.axhspan(-band, band, color="0.85", zorder=0)
        ax.axhline(0, color="0.3", lw=0.6)
        ax.set_xlabel("Lag")
        ax.set_ylabel(title)
        fig.tight_layout()
        fig.savefig(FIG / f"{fname}.png", dpi=200)
        plt.close(fig)


# --------------------------------------------------------------------------- main
def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    full = load()

    t1 = table1(full)
    t1.to_csv(OUT / "table1_summary_statistics.csv", index=False)

    full["dlogp"] = diff(full, "logp")
    adf_rows = {"log Bitcoin price": adf(full["logp"]), "Bitcoin log return": adf(full["dlogp"])}
    pd.DataFrame(adf_rows).T.to_csv(OUT / "adf_tests.csv")

    y = full["dlogp"]
    arima010 = fit_arma(y, None, 0, 0)
    arima111 = fit_arma(y, None, 1, 1)
    X = pd.DataFrame({label: diff(full, col) for label, col in ARMAX_REGRESSORS.items()})
    armax = fit_arma(y, X, 1, 1)

    coef_table(arima010).to_csv(OUT / "table2_arima010.csv", index=False)
    coef_table(arima111).to_csv(OUT / "table3_arima111.csv", index=False)
    coef_table(armax).to_csv(OUT / "table4_armax.csv", index=False)

    figures(full)

    results = {"table1": t1.to_dict(orient="records"), "adf": adf_rows,
               "arima010": arima010, "arima111": arima111, "armax": armax}
    with open(OUT / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    return results


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 140)
    print("Table 1\n", pd.DataFrame(res["table1"]).round(4).to_string(index=False))
    print("\nADF tests\n", pd.DataFrame(res["adf"]).T.round(4).to_string())
    for key, title in (("arima010", "Table 2: ARIMA(0,1,0)"), ("arima111", "Table 3: ARIMA(1,1,1)"),
                       ("armax", "Table 4: ARMAX")):
        print(f"\n{title}\n", coef_table(res[key]).round(6).to_string(index=False))
    print(f"\nOutputs written to {OUT}")
