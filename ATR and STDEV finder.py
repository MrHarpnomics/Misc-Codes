import yfinance as yf
import pandas as pd
import numpy as np

# Parameters
ticker = "AAPL"
atr_period = 14
lookback_days = 126  # ~6 months of trading days

# Download historical data
df = yf.download(ticker, period="1y", interval="1d")

# Calculate True Range (TR)
df['H-L'] = df['High'] - df['Low']
df['H-PC'] = abs(df['High'] - df['Close'].shift(1))
df['L-PC'] = abs(df['Low'] - df['Close'].shift(1))
df['TR'] = df[['H-L', 'H-PC', 'L-PC']].max(axis=1)

# Calculate ATR
df['ATR'] = df['TR'].rolling(window=atr_period).mean()

# Get last 6 months of ATR values
atr_6m = df['ATR'].dropna().tail(lookback_days)

# Standard deviation of ATR
atr_std_dev = atr_6m.std()

print(f"ATR Standard Deviation (last 6 months): {atr_std_dev:.4f}")
