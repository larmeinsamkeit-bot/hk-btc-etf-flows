"""Download BTC-USD daily closes into data/btc_price.csv (needs: pip install yfinance)."""
import os
import yfinance as yf

os.makedirs("data", exist_ok=True)
close = yf.download("BTC-USD", start="2024-01-01", progress=False, auto_adjust=True)["Close"].squeeze()
close.rename("close").rename_axis("date").reset_index().to_csv("data/btc_price.csv", index=False)
print("saved", len(close), "rows")
