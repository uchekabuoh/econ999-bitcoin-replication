* =============================================================================
* replicate.do
* Kabuoh, U. L. "Monetary Policy and Bitcoin Returns: Evidence from Canada during
* the COVID-19 Pandemic." Directed research project (ECON 999), University of Alberta.
*
* Reproduces Table 1, the ADF tests, Tables 2-4 and the figures from data/Data.dta.
* Run from the repository root:   do stata/replicate.do
* Output: output/stata_log.txt and output/figures/*.png
* =============================================================================

version 16
clear all
set more off
capture mkdir "output"
capture mkdir "output/figures"
capture log close
log using "output/stata_log.txt", text replace

use "data/Data.dta", clear

* --- Time index ---------------------------------------------------------------
* T counts calendar days from 1 March 2020 (T = 3 is 3 March 2020). Days on which
* any series is unpublished are absent, so D. is missing after a gap.
tsset T

* --- Analysis variables ----------------------------------------------------------
* Rebuilt here from the raw series so every step is visible.
capture drop R logp logMW logwikv logTOTBC X ONR
gen double R        = R9            // real return benchmark bond yield, long term (%)
gen double ONR      = R2            // overnight money market financing rate (%)
gen double logp     = log(BTCCAD)   // Bitcoin closing price, CAD
gen double logMW    = log(MWNUS)    // My Wallet number of users
gen double logwikv  = log(Bitcoin)  // Wikipedia page views, "Bitcoin"
gen double logTOTBC = log(TOTBC)    // total bitcoins in circulation
gen double X        = 1/FXN         // USD per CAD
label var R        "Real return bond yield, long-term (%)"
label var ONR      "Overnight money market financing rate (%)"
label var logp     "Bitcoin price (log CAD)"
label var Avg_Price "Average price of other crypto-assets (CAD)"
label var logMW    "My Wallet number of users (log)"
label var logwikv  "Wikipedia page views (log)"
label var logTOTBC "Bitcoin supply (log)"
label var X        "USD-CAD (USD per CAD)"

* --- Table 1: summary statistics ----------------------------------------------
tabstat R logp Avg_Price logMW logwikv logTOTBC X, ///
    statistics(n mean sd skewness kurtosis) columns(statistics) format(%10.4f)

* --- Unit-root tests (Section 6.1) --------------------------------------------
dfuller logp          // p = 0.4995: cannot reject a unit root
dfuller D.logp        // p < 0.001: returns are stationary

* --- Figures 1-2: series ---------------------------------------------------------
foreach v in R logp Avg_Price logMW logwikv logTOTBC X {
    tsline `v'
    graph export "output/figures/`v'.png", replace width(1600)
}

* --- Figure 3: ACF and PACF of log returns -------------------------------------
ac D.logp, lags(40)
graph export "output/figures/acf_returns.png", replace width(1600)
pac D.logp, lags(40)
graph export "output/figures/pacf_returns.png", replace width(1600)

* --- Table 2: ARIMA(0,1,0) -------------------------------------------------------
arima logp, arima(0,1,0) vce(robust)
estat ic

* --- Table 3: ARIMA(1,1,1) -------------------------------------------------------
arima logp, arima(1,1,1) vce(robust)
estat ic

* --- Table 4: ARMAX ----------------------------------------------------------------
* All variables in first differences; ARMA(1,1) errors; robust standard errors.
* (The original do-file wrote the overnight rate as "R2"; it is renamed ONR here.)
arima D.logp D.(Avg_Price logMW logwikv logTOTBC X R ONR), ar(1) ma(1) vce(robust)
estat ic

log close
