"""
Build the Hong Kong flow file and both AUM files.

In:   data/hk_flows_raw.csv   SoSoValue's "Total HK BTC Spot ETF History Data" export
      TFTC_URL                US total net assets (data provided by SoSoValue)
Out:  data/hk_flows.csv       date, flow_usd_m
      data/hk_aum.csv, data/us_aum.csv   date, aum_usd_m, estimated

Run:  python prepare_data.py
"""
import json
import os
import urllib.request
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TFTC_URL = "https://www.tftc.io/bitcoin-etf-flows/data.json"
# Raw file shows +1,487.52 BTC, but BTC held in the same file barely moves: left blank.
HK_BAD_DAYS = ["2025-07-28"]


def hong_kong():
    d = pd.read_csv(os.path.join(DATA, "hk_flows_raw.csv"), dtype=str)
    d.columns = ["date", "btc", "held", "traded", "tna"]
    d["date"] = pd.to_datetime(d["date"], format="%Y/%m/%d")
    d = d.set_index("date").sort_index()
    d = d.apply(lambda c: pd.to_numeric(c.str.replace(",", ""), errors="coerce"))
    # The inflow column is headed "USD" but is in BTC. Convert at the fund's own BTC price.
    flow = (d["btc"] * d["tna"] / d["held"] / 1e6).where(d["btc"] != 0, 0.0).round(2) + 0.0
    flow[pd.to_datetime(HK_BAD_DAYS)] = np.nan
    flow.rename("flow_usd_m").to_csv(os.path.join(DATA, "hk_flows.csv"))
    stale = d["held"].isna()  # "Not updated": AUM is incomplete, carry the last value forward
    aum = (d["tna"] / 1e6).mask(stale).ffill().round(2)
    pd.DataFrame({"aum_usd_m": aum, "estimated": stale.astype(int)}).to_csv(
        os.path.join(DATA, "hk_aum.csv"))
    print(f"HK: {len(d)} days, {int(flow.isna().sum())} blank flow, {int(stale.sum())} AUM carried forward")


def united_states():
    with urllib.request.urlopen(TFTC_URL, timeout=60) as r:
        days = json.load(r)["days"]
    d = pd.DataFrame(days).drop(columns="perEtfUsd", errors="ignore")
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()
    aum, price = d["totalNetAssetsUsd"].astype(float), d["btcCloseUsd"]
    # No published AUM before May 2025: roll BTC held back using daily flows.
    bought = (d["netFlowUsd"] / price).cumsum()
    start = (aum / price - bought).dropna().iloc[:10].median()
    est = (start + bought) * price
    pd.DataFrame({"aum_usd_m": (aum.fillna(est) / 1e6).round(1),
                  "estimated": aum.isna().astype(int)}).to_csv(os.path.join(DATA, "us_aum.csv"))
    print(f"US: {len(d)} days, {int(aum.isna().sum())} AUM estimated")


if __name__ == "__main__":
    hong_kong()
    united_states()
