# What drives spot bitcoin ETF flows? Hong Kong vs US

Question: do investors in spot bitcoin ETFs chase past price moves, and is Hong Kong different from the US?

Model (OLS, Newey-West standard errors):
flow_t = a + b0·ret_t + Σ b_k·ret_{t-k} + Σ c_k·flow_{t-k} + e_t,  k = 1..3

## Steps
1. `pip install pandas numpy statsmodels matplotlib yfinance beautifulsoup4 curl_cffi`
2. `python get_btc_price.py` → data/btc_price.csv
3. `python fetch_us_flows.py` → data/us_flows.csv (Farside Investors, daily "Total", US$ m)
4. Save SoSoValue's "Total HK BTC Spot ETF History Data" export as data/hk_flows_raw.csv. Its inflow column is headed USD but is in BTC.
5. `python prepare_data.py` → data/hk_flows.csv (converted to US$ m), data/hk_aum.csv, data/us_aum.csv
6. `python analysis.py` → output/regression_table.csv and output/flows_vs_returns.png
7. `python analysis_aum.py` → output/regression_table_aum.csv and output/return_chasing_aum.png (flows as % of previous-day AUM, sub-periods, robustness)

The data files are not included, because the figures belong to the sources below. The steps above rebuild them.

## Sources
- US flows: Farside Investors.
- HK flows and AUM: SoSoValue (sosovalue.com/assets/etf/hk-btc-spot).
- US AUM: data provided by SoSoValue, via The Commoner Bitcoin ETF Tracker by TFTC (tftc.io/bitcoin-etf-flows). `estimated=1` marks days with no published figure.
- BTC price: Yahoo Finance.

## Reading the result
- b1 > 0 and significant: flows follow yesterday's price rise (return chasing).
- Compare b1 between US and HK using analysis_aum.py. In US$ the two are not comparable, because Hong Kong is under 1% of the US in size.

## Research note
[One-page note (PDF)](output/note_draft.pdf)
