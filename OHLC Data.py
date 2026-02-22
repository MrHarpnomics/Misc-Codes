"""
Fetch full OHLC data for candlestick charts
"""
import requests
import pandas as pd

API_KEY = "yKbeqIdjo6Arn4AHlKwL9MocclSV8AXS"
TICKERS = ["SPY", "GLD", "TLT"]
START = "2024-01-01"
END = "2025-01-28"

def fetch_ohlc(ticker):
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{START}/{END}?apiKey={API_KEY}&limit=5000"
    response = requests.get(url)
    data = response.json()
    
    if "results" not in data:
        print(f"ERROR fetching {ticker}: {data}")
        return None
    
    print(f"{ticker}: {len(data['results'])} bars")
    
    df = pd.DataFrame(data["results"])
    df["date"] = pd.to_datetime(df["t"], unit="ms").dt.date
    df = df[["date", "o", "h", "l", "c", "v"]]
    df.columns = ["date", "open", "high", "low", "close", "volume"]
    df = df.set_index("date")
    return df

# Fetch all
ohlc = {}
for t in TICKERS:
    df = fetch_ohlc(t)
    if df is None:
        exit()
    ohlc[t] = df

# Save each ticker
for t in TICKERS:
    ohlc[t].to_csv(f"{t}_ohlc.csv")
    print(f"Saved: {t}_ohlc.csv")