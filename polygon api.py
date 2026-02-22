"""
HMM Model Training - Run once to save model
Based on your preferred configuration
"""
import pandas as pd
import numpy as np
import yfinance as yf
import pickle
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

TICKERS = ["SPY", "GLD", "TLT"]
START = "1990-01-01"
END = "2026-01-28"

# ------------------------------
# Fetch and prepare data
# ------------------------------
print("Fetching data...")
data = {}
for t in TICKERS:
    df = yf.download(t, start=START, end=END, progress=False)
    df.columns = [col[0].lower() if isinstance(col, tuple) else col.lower() for col in df.columns]
    data[t] = df
    print(f"  {t}: {len(df)} days")

common = data["SPY"].index
for t in TICKERS[1:]:
    common = common.intersection(data[t].index)
for t in TICKERS:
    data[t] = data[t].loc[common]

print(f"Aligned: {len(common)} days")

# ------------------------------
# Compute features
# ------------------------------
print("\nComputing features...")
features = pd.DataFrame(index=common)

for t in TICKERS:
    close = data[t]["close"]
    features[f"{t}_ret"] = np.log(close / close.shift(1))
    features[f"{t}_vol"] = features[f"{t}_ret"].rolling(20).std() * np.sqrt(252)
    ma = close.rolling(20).mean()
    std = close.rolling(20).std()
    features[f"{t}_zscore"] = (close - ma) / std

features["corr_SPY_TLT"] = features["SPY_ret"].rolling(20).corr(features["TLT_ret"])
features["corr_SPY_GLD"] = features["SPY_ret"].rolling(20).corr(features["GLD_ret"])
features["corr_GLD_TLT"] = features["GLD_ret"].rolling(20).corr(features["TLT_ret"])

feature_cols = list(features.columns)
features = features.dropna()

print(f"  {len(features)} observations, {len(feature_cols)} features")

# ------------------------------
# Fit model
# ------------------------------
print("\nFitting HMM...")
scaler = StandardScaler()
X = scaler.fit_transform(features)

model = GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, random_state=42)
model.fit(X)

# Identify regime roles by SPY return
features["regime"] = model.predict(X)
regime_stats = {}
for r in range(3):
    mask = features["regime"] == r
    regime_stats[r] = features.loc[mask, "SPY_ret"].mean()

sorted_regimes = sorted(regime_stats.keys(), key=lambda x: regime_stats[x], reverse=True)
regime_map = {
    sorted_regimes[0]: "RISK_ON",
    sorted_regimes[1]: "NEUTRAL", 
    sorted_regimes[2]: "RISK_OFF"
}

print("\nRegime mapping:")
for r, name in regime_map.items():
    print(f"  Regime {r} = {name} (SPY ret: {regime_stats[r]*100:+.2f}%/day)")

# ------------------------------
# Save everything
# ------------------------------
save_data = {
    "model": model,
    "scaler": scaler,
    "feature_cols": feature_cols,
    "regime_map": regime_map,
    "regime_stats": regime_stats
}

with open("hmm_model.pkl", "wb") as f:
    pickle.dump(save_data, f)

print("\n" + "="*50)
print("Saved: hmm_model.pkl")
print("="*50)
print("\nRun 'daily_signal.py' each day to get current regime.")