import os, sys
import pandas as pd
from bs4 import BeautifulSoup
from curl_cffi import requests

URL = "https://farside.co.uk/bitcoin-etf-flow-all-data/"

def parse(html):
    rows = []
    for tr in BeautifulSoup(html, "html.parser").find_all("tr"):
        # recursive=False: the page has a stray unclosed <tr> that wraps the whole table
        cells = [c.get_text(strip=True) for c in tr.find_all(["td", "th"], recursive=False)]
        if len(cells) < 2:
            continue
        date = pd.to_datetime(cells[0], format="%d %b %Y", errors="coerce")
        if pd.isna(date):
            continue
        total = cells[-1].replace(",", "")
        if total in ("", "-"):
            continue
        try:
            value = float(total.strip("()"))
        except ValueError:
            continue
        rows.append((date.date(), -value if total.startswith("(") else value))
    return pd.DataFrame(rows, columns=["date", "flow_usd_m"]).drop_duplicates("date").sort_values("date")

r = requests.get(URL, impersonate="chrome", timeout=30)
if r.status_code != 200:
    sys.exit(f"Farside returned HTTP {r.status_code}")
df = parse(r.text)
if df.empty:
    sys.exit("Got the page but found no daily rows")
os.makedirs("data", exist_ok=True)
df.to_csv("data/us_flows.csv", index=False)
print(f"saved {len(df)} rows, {df['date'].iloc[0]} to {df['date'].iloc[-1]}")
