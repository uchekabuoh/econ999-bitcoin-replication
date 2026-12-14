"""Checks that python/replicate.py reproduces the published results.

Run from the repository root:
  Windows (VS Code terminal):  .\\.venv\\Scripts\\python.exe -m pytest -q
  macOS / Linux:               .venv/bin/python -m pytest -q

Published values are taken from the paper (Stata output). Point estimates are compared with a
relative tolerance; the Bitcoin supply coefficient is compared with an absolute tolerance because
the likelihood is almost flat in that direction (its standard error is about 220).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import replicate  # noqa: E402


@pytest.fixture(scope="module")
def res():
    return replicate.run()


# ---------------------------------------------------------------- Table 1 (exact to 4 decimals)
TABLE1 = {  # variable: (mean, sd, skewness, kurtosis)
    "Real return bond yield, long-term (%)": (0.4801955, 0.5797661, 0.4490611, 1.720265),
    "Bitcoin price (log)": (10.3793, 0.5967693, -0.4400089, 2.167055),
    "Average price of other crypto-assets (CAD)": (252.5916, 152.8706, 0.4817601, 2.402125),
    "My Wallet number of users (log)": (18.08202, 0.2015641, -0.8863429, 2.289787),
    "Wikipedia page views (log)": (9.171611, 0.542385, 0.807847, 2.925493),
    "Bitcoin supply (log)": (16.75128, 0.0167135, -0.0287629, 1.852253),
    "USD-CAD (USD per CAD)": (0.767712, 0.0300222, -0.2028277, 2.231732),
}


def test_table1(res):
    rows = {r["Variable"]: r for r in res["table1"]}
    for var, (mean, sd, sk, ku) in TABLE1.items():
        r = rows[var]
        assert r["Obs"] == 605
        assert r["Mean"] == pytest.approx(mean, abs=1e-4)
        assert r["Std. dev."] == pytest.approx(sd, abs=1e-4)
        assert r["Skewness"] == pytest.approx(sk, abs=1e-3)
        assert r["Kurtosis"] == pytest.approx(ku, abs=1e-3)


def test_adf(res):
    assert res["adf"]["log Bitcoin price"]["p_value"] == pytest.approx(0.4995, abs=1e-3)
    assert res["adf"]["Bitcoin log return"]["p_value"] < 0.001


def test_estimation_sample(res):
    for key in ("arima010", "arima111", "armax"):
        assert res[key]["n"] == 434


def test_table2_arima010(res):
    r = res["arima010"]
    assert r["params"]["Constant"] == pytest.approx(0.0017753, rel=0.01)
    assert r["se"]["Constant"] == pytest.approx(0.0021385, rel=0.01)
    assert r["sigma"] == pytest.approx(0.0444986, rel=0.001)
    assert r["bic"] == pytest.approx(-1457.689, abs=0.01)


def test_table3_arima111(res):
    r = res["arima111"]
    assert r["params"]["AR(1)"] == pytest.approx(-0.8032268, rel=0.005)
    assert r["params"]["MA(1)"] == pytest.approx(0.6744074, rel=0.005)
    assert r["params"]["Constant"] == pytest.approx(0.0016015, rel=0.01)
    assert r["bic"] == pytest.approx(-1456.298, abs=0.01)


def test_bic_prefers_random_walk(res):
    assert res["arima010"]["bic"] < res["arima111"]["bic"]


TABLE4 = {
    "Real return bond yield, long-term": -0.0551852,
    "Overnight money market financing rate": 0.0137353,
    "Average price of other crypto-assets": 0.0018613,
    "My Wallet number of users": 5.76464,
    "Wikipedia page views": 0.0233204,
    "USD-CAD": -0.117734,
    "AR(1)": -0.8614227,
    "MA(1)": 0.7551431,
}


def test_table4_armax(res):
    p = res["armax"]["params"]
    for var, b in TABLE4.items():
        assert p[var] == pytest.approx(b, rel=0.01), var
    assert p["Bitcoin supply"] == pytest.approx(-4.276705, abs=1.0)
    assert res["armax"]["sigma"] == pytest.approx(0.0319338, rel=0.001)


def test_table4_inference(res):
    """Significance pattern for the coefficients the paper interprets."""
    pv = res["armax"]["p"]
    assert pv["Average price of other crypto-assets"] < 0.01
    assert pv["My Wallet number of users"] < 0.05
    assert pv["Real return bond yield, long-term"] > 0.10
    assert pv["Overnight money market financing rate"] > 0.10
