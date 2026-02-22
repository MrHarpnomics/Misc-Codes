"""
XAU/USD BREAKOUT BACKTESTER v1.0
Statistical validation suite with Monte Carlo simulation

Target: Find statistically significant edge in gold breakouts
Timeframe: 5M bars, 2 years history
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============== CONFIG ==============
API_KEY = "yKbeqIdjo6Arn4AHlKwL9MocclSV8AXS"
TICKER = "C:XAUUSD"
TIMEFRAME = 5  # minutes

# Trading parameters
SPREAD_COST = 0.30  # $/oz round trip
STOP_LOSS_ATR_MULT = 1.5  # Stop = 1.5x ATR
TAKE_PROFIT_PCT = 0.5  # Target 0.5% move (we'll also test 1%)
MAX_BARS_IN_TRADE = 10  # Exit if target not hit in 10 bars

# Signal parameters (relaxed for more signals)
BB_SQUEEZE_PERCENTILE = 25  # BB width in bottom 25%
ATR_EXPANSION_MULT = 1.3    # ATR expanding 1.3x
RANGE_BREAKOUT_BARS = 20    # N-bar breakout

# Monte Carlo
MC_SIMULATIONS = 10000

# ============== DATA FETCH ==============
def fetch_gold_data_chunked(days_total=730):
    """
    Fetch 2 years of 5M data in chunks (Polygon limit ~50k bars per request)
    """
    all_data = []
    chunk_days = 30  # ~8,640 bars per chunk at 5M
    
    end_date = datetime.now()
    current_end = end_date
    
    print(f"Fetching {days_total} days of {TICKER} 5M data...")
    print("This may take a minute...\n")
    
    days_fetched = 0
    request_count = 0
    
    while days_fetched < days_total:
        chunk_start = current_end - timedelta(days=chunk_days)
        
        url = f"https://api.polygon.io/v2/aggs/ticker/{TICKER}/range/{TIMEFRAME}/minute/{chunk_start.strftime('%Y-%m-%d')}/{current_end.strftime('%Y-%m-%d')}"
        params = {"apiKey": API_KEY, "limit": 50000, "sort": "asc"}
        
        try:
            resp = requests.get(url, params=params, timeout=30)
            data = resp.json()
            
            if "results" in data and len(data["results"]) > 0:
                all_data.extend(data["results"])
                print(f"  Chunk {request_count+1}: {len(data['results'])} bars ({chunk_start.strftime('%Y-%m-%d')} to {current_end.strftime('%Y-%m-%d')})")
            
        except Exception as e:
            print(f"  Warning: Chunk failed - {e}")
        
        current_end = chunk_start - timedelta(days=1)
        days_fetched += chunk_days
        request_count += 1
        
        # Rate limit protection
        if request_count >= 5:
            import time
            time.sleep(1)
            request_count = 0
    
    if not all_data:
        print("ERROR: No data retrieved")
        return None
    
    # Convert to DataFrame
    df = pd.DataFrame(all_data)
    df["timestamp"] = pd.to_datetime(df["t"], unit="ms")
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(subset=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    print(f"\nTotal: {len(df)} bars from {df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]}")
    return df

# ============== INDICATORS ==============
def calculate_indicators(df):
    """Calculate all indicators needed for signals"""
    
    # Bollinger Bands
    period = 20
    df["bb_mid"] = df["close"].rolling(period).mean()
    df["bb_std"] = df["close"].rolling(period).std()
    df["bb_upper"] = df["bb_mid"] + 2 * df["bb_std"]
    df["bb_lower"] = df["bb_mid"] - 2 * df["bb_std"]
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"] * 100
    
    # BB Width percentile (rolling 100-bar window)
    df["bb_width_pct"] = df["bb_width"].rolling(100).apply(
        lambda x: stats.percentileofscore(x, x.iloc[-1]), raw=False
    )
    
    # ATR
    df["tr"] = np.maximum(
        df["high"] - df["low"],
        np.maximum(
            abs(df["high"] - df["close"].shift(1)),
            abs(df["low"] - df["close"].shift(1))
        )
    )
    df["atr"] = df["tr"].rolling(14).mean()
    df["atr_ma"] = df["atr"].rolling(50).mean()
    df["atr_ratio"] = df["atr"] / df["atr_ma"]
    
    # Range breakout
    df["range_high"] = df["high"].rolling(RANGE_BREAKOUT_BARS).max().shift(1)
    df["range_low"] = df["low"].rolling(RANGE_BREAKOUT_BARS).min().shift(1)
    df["breakout_up"] = df["close"] > df["range_high"]
    df["breakout_down"] = df["close"] < df["range_low"]
    
    return df

# ============== SIGNAL GENERATION ==============
def generate_signals(df):
    """
    Signal logic:
    - BB squeeze (width in bottom percentile) on PREVIOUS bar
    - ATR expansion OR range breakout on CURRENT bar
    """
    signals = []
    
    for i in range(101, len(df) - MAX_BARS_IN_TRADE - 1):
        prev = df.iloc[i-1]
        curr = df.iloc[i]
        
        # Was in squeeze?
        squeeze = prev["bb_width_pct"] < BB_SQUEEZE_PERCENTILE
        
        # Expansion/breakout happening?
        atr_expand = curr["atr_ratio"] > ATR_EXPANSION_MULT
        breakout_up = curr["breakout_up"]
        breakout_down = curr["breakout_down"]
        
        # LONG: Squeeze + (ATR expand OR breakout up)
        if squeeze and (atr_expand or breakout_up) and not breakout_down:
            signals.append({
                "idx": i,
                "timestamp": curr["timestamp"],
                "direction": 1,  # Long
                "entry_price": curr["close"],
                "atr": curr["atr"],
                "squeeze_pct": prev["bb_width_pct"],
                "atr_ratio": curr["atr_ratio"]
            })
        
        # SHORT: Squeeze + (ATR expand OR breakout down)
        elif squeeze and (atr_expand or breakout_down) and not breakout_up:
            signals.append({
                "idx": i,
                "timestamp": curr["timestamp"],
                "direction": -1,  # Short
                "entry_price": curr["close"],
                "atr": curr["atr"],
                "squeeze_pct": prev["bb_width_pct"],
                "atr_ratio": curr["atr_ratio"]
            })
    
    return signals

# ============== BACKTEST ENGINE ==============
def backtest_signals(df, signals, take_profit_pct=TAKE_PROFIT_PCT):
    """
    Simulate trades with:
    - ATR-based stop loss
    - Percentage-based take profit
    - Max bars timeout
    - Spread costs
    """
    trades = []
    
    for sig in signals:
        idx = sig["idx"]
        entry = sig["entry_price"]
        direction = sig["direction"]
        atr = sig["atr"]
        
        # Calculate levels
        stop_distance = STOP_LOSS_ATR_MULT * atr
        tp_distance = entry * (take_profit_pct / 100)
        
        if direction == 1:  # Long
            stop_loss = entry - stop_distance
            take_profit = entry + tp_distance
        else:  # Short
            stop_loss = entry + stop_distance
            take_profit = entry - tp_distance
        
        # Simulate trade
        exit_price = None
        exit_reason = None
        bars_held = 0
        
        for j in range(1, MAX_BARS_IN_TRADE + 1):
            if idx + j >= len(df):
                break
            
            bar = df.iloc[idx + j]
            bars_held = j
            
            if direction == 1:  # Long
                # Check stop loss (hit low)
                if bar["low"] <= stop_loss:
                    exit_price = stop_loss
                    exit_reason = "stop_loss"
                    break
                # Check take profit (hit high)
                if bar["high"] >= take_profit:
                    exit_price = take_profit
                    exit_reason = "take_profit"
                    break
            else:  # Short
                # Check stop loss (hit high)
                if bar["high"] >= stop_loss:
                    exit_price = stop_loss
                    exit_reason = "stop_loss"
                    break
                # Check take profit (hit low)
                if bar["low"] <= take_profit:
                    exit_price = take_profit
                    exit_reason = "take_profit"
                    break
        
        # Timeout exit
        if exit_price is None:
            exit_price = df.iloc[idx + bars_held]["close"]
            exit_reason = "timeout"
        
        # Calculate P&L
        if direction == 1:
            pnl_points = exit_price - entry
        else:
            pnl_points = entry - exit_price
        
        pnl_points -= SPREAD_COST  # Subtract spread
        pnl_pct = (pnl_points / entry) * 100
        
        trades.append({
            "timestamp": sig["timestamp"],
            "direction": "LONG" if direction == 1 else "SHORT",
            "entry": entry,
            "exit": exit_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "pnl_points": pnl_points,
            "pnl_pct": pnl_pct,
            "exit_reason": exit_reason,
            "bars_held": bars_held,
            "squeeze_pct": sig["squeeze_pct"],
            "atr_ratio": sig["atr_ratio"]
        })
    
    return trades

# ============== STATISTICS ==============
def calculate_statistics(trades):
    """Calculate comprehensive trading statistics"""
    
    if not trades:
        return None
    
    df_trades = pd.DataFrame(trades)
    
    # Basic stats
    total_trades = len(trades)
    winners = df_trades[df_trades["pnl_pct"] > 0]
    losers = df_trades[df_trades["pnl_pct"] <= 0]
    
    win_rate = len(winners) / total_trades * 100
    
    avg_win = winners["pnl_pct"].mean() if len(winners) > 0 else 0
    avg_loss = abs(losers["pnl_pct"].mean()) if len(losers) > 0 else 0
    
    # Profit factor
    gross_profit = winners["pnl_pct"].sum() if len(winners) > 0 else 0
    gross_loss = abs(losers["pnl_pct"].sum()) if len(losers) > 0 else 1
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Expectancy
    expectancy = df_trades["pnl_pct"].mean()
    
    # Sharpe Ratio (annualized)
    # Assuming ~252 trading days, ~23 hours/day for forex, 12 bars/hour at 5M
    # So ~69,552 bars/year. If we have N trades over M bars, annualize accordingly.
    returns = df_trades["pnl_pct"].values
    if len(returns) > 1 and returns.std() > 0:
        # Trades per year estimate (rough)
        trades_per_year = total_trades * (252 * 24 * 12 / len(df_trades))  # Normalize
        sharpe = (returns.mean() / returns.std()) * np.sqrt(min(trades_per_year, 252))
    else:
        sharpe = 0
    
    # Max Drawdown
    cumulative = np.cumsum(returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    max_drawdown = drawdown.max()
    
    # T-statistic (is mean significantly different from 0?)
    if len(returns) > 1:
        t_stat, p_value = stats.ttest_1samp(returns, 0)
    else:
        t_stat, p_value = 0, 1
    
    # Exit reason breakdown
    exit_reasons = df_trades["exit_reason"].value_counts().to_dict()
    
    # Direction breakdown
    longs = df_trades[df_trades["direction"] == "LONG"]
    shorts = df_trades[df_trades["direction"] == "SHORT"]
    
    long_wr = len(longs[longs["pnl_pct"] > 0]) / len(longs) * 100 if len(longs) > 0 else 0
    short_wr = len(shorts[shorts["pnl_pct"] > 0]) / len(shorts) * 100 if len(shorts) > 0 else 0
    
    return {
        "total_trades": total_trades,
        "win_rate": win_rate,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "profit_factor": profit_factor,
        "expectancy_pct": expectancy,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_drawdown,
        "t_statistic": t_stat,
        "p_value": p_value,
        "exit_reasons": exit_reasons,
        "long_trades": len(longs),
        "short_trades": len(shorts),
        "long_win_rate": long_wr,
        "short_win_rate": short_wr,
        "total_return_pct": df_trades["pnl_pct"].sum()
    }

# ============== MONTE CARLO SIMULATION ==============
def monte_carlo_simulation(trades, n_simulations=MC_SIMULATIONS):
    """
    Shuffle trade order to see range of possible outcomes.
    Returns confidence intervals for final equity, max drawdown.
    """
    if len(trades) < 10:
        return None
    
    returns = [t["pnl_pct"] for t in trades]
    
    final_equities = []
    max_drawdowns = []
    
    for _ in range(n_simulations):
        # Shuffle returns
        shuffled = np.random.permutation(returns)
        
        # Calculate equity curve
        equity = np.cumsum(shuffled)
        final_equities.append(equity[-1])
        
        # Calculate max drawdown
        running_max = np.maximum.accumulate(equity)
        drawdown = running_max - equity
        max_drawdowns.append(drawdown.max())
    
    return {
        "equity_5th": np.percentile(final_equities, 5),
        "equity_25th": np.percentile(final_equities, 25),
        "equity_50th": np.percentile(final_equities, 50),
        "equity_75th": np.percentile(final_equities, 75),
        "equity_95th": np.percentile(final_equities, 95),
        "dd_5th": np.percentile(max_drawdowns, 5),
        "dd_50th": np.percentile(max_drawdowns, 50),
        "dd_95th": np.percentile(max_drawdowns, 95),
        "prob_profit": np.mean([e > 0 for e in final_equities]) * 100,
        "prob_loss_10pct": np.mean([e < -10 for e in final_equities]) * 100
    }

# ============== MAIN ==============
def run_backtest():
    print("=" * 70)
    print("XAU/USD BREAKOUT BACKTESTER v1.0")
    print("Statistical Validation Suite")
    print("=" * 70)
    
    # Fetch data
    df = fetch_gold_data_chunked(days_total=730)  # 2 years
    if df is None or len(df) < 1000:
        print("Insufficient data. Exiting.")
        return
    
    # Calculate indicators
    print("\nCalculating indicators...")
    df = calculate_indicators(df)
    df = df.dropna().reset_index(drop=True)
    print(f"Usable bars after indicators: {len(df)}")
    
    # Generate signals
    print("\nGenerating signals...")
    signals = generate_signals(df)
    print(f"Raw signals found: {len(signals)}")
    
    if len(signals) < 10:
        print("Not enough signals for statistical analysis. Try relaxing parameters.")
        return
    
    # Run backtest for both TP targets
    for tp_pct in [0.5, 1.0]:
        print("\n" + "=" * 70)
        print(f"BACKTEST RESULTS - Take Profit: {tp_pct}%")
        print("=" * 70)
        
        trades = backtest_signals(df, signals, take_profit_pct=tp_pct)
        stats_dict = calculate_statistics(trades)
        
        if stats_dict is None:
            print("No trades executed.")
            continue
        
        # Print statistics
        print(f"\n{'METRIC':<30} {'VALUE':>15}")
        print("-" * 47)
        print(f"{'Total Trades':<30} {stats_dict['total_trades']:>15}")
        print(f"{'Win Rate':<30} {stats_dict['win_rate']:>14.1f}%")
        print(f"{'Avg Win':<30} {stats_dict['avg_win_pct']:>14.3f}%")
        print(f"{'Avg Loss':<30} {stats_dict['avg_loss_pct']:>14.3f}%")
        print(f"{'Profit Factor':<30} {stats_dict['profit_factor']:>15.2f}")
        print(f"{'Expectancy/Trade':<30} {stats_dict['expectancy_pct']:>14.3f}%")
        print(f"{'Sharpe Ratio (annualized)':<30} {stats_dict['sharpe_ratio']:>15.2f}")
        print(f"{'Max Drawdown':<30} {stats_dict['max_drawdown_pct']:>14.2f}%")
        print(f"{'Total Return':<30} {stats_dict['total_return_pct']:>14.2f}%")
        
        print(f"\n{'STATISTICAL SIGNIFICANCE':<30}")
        print("-" * 47)
        print(f"{'T-Statistic':<30} {stats_dict['t_statistic']:>15.3f}")
        print(f"{'P-Value':<30} {stats_dict['p_value']:>15.4f}")
        
        sig_level = "***" if stats_dict['p_value'] < 0.01 else "**" if stats_dict['p_value'] < 0.05 else "*" if stats_dict['p_value'] < 0.10 else "NS"
        print(f"{'Significance':<30} {sig_level:>15}")
        print("(*** p<0.01, ** p<0.05, * p<0.10, NS = not significant)")
        
        print(f"\n{'EXIT REASONS':<30}")
        print("-" * 47)
        for reason, count in stats_dict['exit_reasons'].items():
            pct = count / stats_dict['total_trades'] * 100
            print(f"  {reason:<28} {count:>6} ({pct:>5.1f}%)")
        
        print(f"\n{'DIRECTION BREAKDOWN':<30}")
        print("-" * 47)
        print(f"  {'Long trades':<28} {stats_dict['long_trades']:>6} (WR: {stats_dict['long_win_rate']:.1f}%)")
        print(f"  {'Short trades':<28} {stats_dict['short_trades']:>6} (WR: {stats_dict['short_win_rate']:.1f}%)")
        
        # Monte Carlo
        print(f"\n{'MONTE CARLO SIMULATION':<30} ({MC_SIMULATIONS:,} runs)")
        print("-" * 47)
        
        mc = monte_carlo_simulation(trades)
        if mc:
            print(f"  {'Final Equity 5th percentile':<35} {mc['equity_5th']:>8.2f}%")
            print(f"  {'Final Equity 50th percentile':<35} {mc['equity_50th']:>8.2f}%")
            print(f"  {'Final Equity 95th percentile':<35} {mc['equity_95th']:>8.2f}%")
            print(f"  {'Max Drawdown 50th percentile':<35} {mc['dd_50th']:>8.2f}%")
            print(f"  {'Max Drawdown 95th (worst)':<35} {mc['dd_95th']:>8.2f}%")
            print(f"  {'Probability of Profit':<35} {mc['prob_profit']:>8.1f}%")
            print(f"  {'Probability of >10% Loss':<35} {mc['prob_loss_10pct']:>8.1f}%")
    
    # Final verdict
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    
    if stats_dict['p_value'] < 0.05 and stats_dict['sharpe_ratio'] > 1.0:
        print("✓ EDGE DETECTED - Statistically significant with Sharpe > 1.0")
        print("  Consider live testing with small size.")
    elif stats_dict['p_value'] < 0.10 and stats_dict['expectancy_pct'] > 0:
        print("~ MARGINAL EDGE - Positive expectancy but weak significance")
        print("  Need more data or parameter tuning.")
    else:
        print("✗ NO CLEAR EDGE - Results not statistically significant")
        print("  Strategy needs fundamental rework or different parameters.")
    
    return df, trades, stats_dict

if __name__ == "__main__":
    results = run_backtest()