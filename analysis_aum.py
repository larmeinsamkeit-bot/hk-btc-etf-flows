"""
Same model as analysis.py, but flows are a % of the previous trading day's AUM,
so the US and Hong Kong coefficients are on the same scale.

Inputs (./data): us_flows.csv, hk_flows.csv, btc_price.csv,
                 us_aum.csv, hk_aum.csv   columns: date, aum_usd_m, estimated
  us_aum.csv: total net assets, data provided by SoSoValue, via The Commoner
    Bitcoin ETF Tracker by TFTC (tftc.io/bitcoin-etf-flows). estimated=1 means
    no published figure: BTC held rolled back with daily flows x BTC price.
  hk_aum.csv: Total Net Assets from hk_flows_raw.csv. estimated=1 means the
    source was "Not updated", so the previous day's value is carried forward.

Run:  python analysis_aum.py
Out:  ./output/regression_table_aum.csv, ./output/return_chasing_aum.png, printed summary
"""
import os
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import DATA, OUT, build, load, parse_farside


def flow_share(market):
    flows = load(f"{market}_flows.csv", "flow_usd_m").map(parse_farside)
    aum = load(f"{market}_aum.csv", "aum_usd_m").reindex(flows.index)
    return flows / aum.shift(1) * 100


def fit(df):
    X = sm.add_constant(df.drop(columns="flow"))
    return sm.OLS(df["flow"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


def gap_test(us, hk):
    """Stack both markets, let every coefficient differ, cluster by date."""
    df = pd.concat([us.assign(hk=0), hk.assign(hk=1)])
    X = sm.add_constant(df.drop(columns=["flow", "hk"]))
    X = pd.concat([X, X.mul(df["hk"].values, axis=0).add_suffix("_x_hk")], axis=1)
    m = sm.OLS(df["flow"].values, X.values).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df.index)[0]})
    i = list(X.columns).index("ret_lag1_x_hk")
    return m.params[i], m.pvalues[i]


def summary(name, us, hk):
    """One line per check: ret_lag1 in each market and the gap between them."""
    a, b = fit(us), fit(hk)
    _, p = gap_test(us, hk)
    k = "ret_lag1"
    print(f"{name:34s} US {a.params[k]:7.4f} (p={a.pvalues[k]:.3f})   "
          f"HK {b.params[k]:7.4f} (p={b.pvalues[k]:.3f}, n={int(b.nobs)})   gap p={p:.3f}")


def big_moves(market, price, size=2):
    """Average flow (US$ m) the day after BTC moves by at least `size` percent."""
    df = build(load(f"{market}_flows.csv", "flow_usd_m"), price)
    up, down = df[df["ret_lag1"] >= size]["flow"], df[df["ret_lag1"] <= -size]["flow"]
    print(f"{market.upper()}: after a rise {up.mean():.1f} (n={len(up)}), "
          f"after a fall {down.mean():.1f} (n={len(down)})")


def plot(table):
    """Estimate and 95% interval for ret_lag1, by period and market."""
    rows = table.loc["ret_lag1"]
    names = {"full": "Full period\nfrom 30 Apr 2024", "first year": "First year\nto 6 May 2025",
             "later": "Later\nfrom 7 May 2025"}
    style = {"US": ("#257de0", "o", -0.13), "HK": ("#f47230", "s", 0.13)}
    label = {"US": "US", "HK": "Hong Kong"}
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.axvline(0, color="#8a8a8a", lw=1, zorder=1)
    for market, (color, marker, dy) in style.items():
        for y, w in enumerate(names):
            r = rows[(rows["market"] == market) & (rows["window"] == w)].iloc[0]
            ax.plot([r["ci_low"], r["ci_high"]], [y + dy] * 2, color=color, lw=2,
                    solid_capstyle="round", zorder=2)
            ax.plot(r["coef"], y + dy, marker, color=color, ms=9, mec="white", mew=1.5,
                    zorder=3, label=label[market] if y == 0 else None)
            ax.annotate(f"{r['coef']:.3f}".replace("-", "−"), (r["ci_high"], y + dy),
                        xytext=(7, 0), textcoords="offset points", va="center", fontsize=9,
                        color="#191919", bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names.values(), color="#191919")
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel("Extra flow after a 1% BTC rise the previous day (% of AUM), with 95% interval",
                  color="#666666")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor="#191919")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "return_chasing_aum.png"), dpi=200)
    plt.close(fig)


def main():
    price = load("btc_price.csv", "close")
    share = {m: flow_share(m) for m in ("us", "hk")}
    full = {m: build(f, price)["2024-04-30":] for m, f in share.items()}
    windows = {
        "full": ("2024-04-30", None),
        "first year": ("2024-04-30", "2025-05-06"),
        "later": ("2025-05-07", None),  # US AUM is published, not estimated, from here
    }
    tables = []
    for name, (start, end) in windows.items():
        cut = {m: df[start:end] for m, df in full.items()}
        print(f"\n===== {name} ({start} to {end or 'latest'}): flow as % of previous-day AUM =====")
        for m, df in cut.items():
            r = fit(df)
            ci = r.conf_int()
            t = pd.DataFrame({"coef": r.params, "t": r.tvalues, "p": r.pvalues,
                              "ci_low": ci[0], "ci_high": ci[1]})
            print(f"\n{m.upper()}: n={int(r.nobs)}, R2={r.rsquared:.3f}")
            print(t.round(4).to_string())
            t.insert(0, "market", m.upper())
            t.insert(0, "window", name)
            tables.append(t)
    table = pd.concat(tables)
    table.round(4).to_csv(os.path.join(OUT, "regression_table_aum.csv"))
    plot(table)

    print("\n===== ret_lag1 under different choices =====")
    for name, (start, end) in windows.items():
        summary(name, full["us"][start:end], full["hk"][start:end])
    summary("skip HK's first month", full["us"]["2024-06":], full["hk"]["2024-06":])
    # limits exclude the launch-day row, which is seed capital in Hong Kong
    clipped = {m: build(f.clip(*f["2024-05":].quantile([0.01, 0.99])), price)["2024-04-30":]
               for m, f in share.items()}
    summary("flows clipped at 1st/99th pct", clipped["us"], clipped["hk"])
    print("\n===== average flow the day after a BTC move of 2% or more, US$ m =====")
    for m in ("us", "hk"):
        big_moves(m, price)
    print("\nSaved output/regression_table_aum.csv and output/return_chasing_aum.png")


if __name__ == "__main__":
    main()
