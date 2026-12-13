"""
What drives spot bitcoin ETF flows? Hong Kong vs US.

Inputs (put CSVs in ./data):
  us_flows.csv   columns: date, flow_usd_m   (daily total net flow, US$ m; Farside Investors "Total" column)
  hk_flows.csv   columns: date, flow_usd_m   (daily total net flow, US$ m; e.g. CoinGlass Hong Kong ETF page)
  btc_price.csv  columns: date, close        (BTC-USD daily close; e.g. yfinance)

Run:  python analysis.py
Out:  ./output/regression_table.csv, ./output/flows_vs_returns.png, printed summary
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
LAGS = 3  # how many days of past returns / flows to include


def load(name, col):
    df = pd.read_csv(os.path.join(DATA, name), parse_dates=["date"])
    return df.set_index("date")[col].sort_index()


def parse_farside(x):
    """Farside writes outflows as (123.4); convert to -123.4."""
    if isinstance(x, str):
        x = x.replace(",", "").strip()
        if x.startswith("("):
            return -float(x.strip("()"))
        return float(x) if x not in ("", "-") else np.nan
    return x


def build(flows, price):
    df = pd.DataFrame({"flow": flows.map(parse_farside)})
    # BTC return (%) since the previous ETF trading day, so weekends are included
    px = price.reindex(df.index, method="ffill")
    df["ret"] = np.log(px).diff() * 100
    for k in range(1, LAGS + 1):
        df[f"ret_lag{k}"] = df["ret"].shift(k)
        df[f"flow_lag{k}"] = df["flow"].shift(k)
    return df.dropna()


def regress(df, label):
    X = sm.add_constant(df.drop(columns="flow"))
    model = sm.OLS(df["flow"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})  # Newey-West SEs
    print(f"\n===== {label}: n={int(model.nobs)}, R2={model.rsquared:.3f} =====")
    print(model.summary().tables[1])
    t = pd.DataFrame({"coef": model.params, "t": model.tvalues, "p": model.pvalues})
    t.insert(0, "market", label)
    return t


def main():
    price = load("btc_price.csv", "close")
    tables, frames = [], {}
    for label, f in [("US", "us_flows.csv"), ("HK", "hk_flows.csv")]:
        path = os.path.join(DATA, f)
        if not os.path.exists(path):
            print(f"skip {label}: {f} not found")
            continue
        df = build(load(f, "flow_usd_m"), price)
        frames[label] = df
        tables.append(regress(df, label))
    pd.concat(tables).round(3).to_csv(os.path.join(OUT, "regression_table.csv"))

    fig, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 4), squeeze=False)
    for ax, (label, df) in zip(axes[0], frames.items()):
        ax.scatter(df["ret_lag1"], df["flow"], s=8, alpha=0.5)
        b = np.polyfit(df["ret_lag1"], df["flow"], 1)
        xs = np.linspace(df["ret_lag1"].min(), df["ret_lag1"].max(), 50)
        ax.plot(xs, np.polyval(b, xs), color="crimson")
        ax.set(title=f"{label}: flow vs previous-day BTC return",
               xlabel="BTC return, previous day (%)", ylabel="Net flow (US$ m)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "flows_vs_returns.png"), dpi=200)
    print("\nSaved output/regression_table.csv and output/flows_vs_returns.png")


if __name__ == "__main__":
    main()
