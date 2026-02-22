"""
═══════════════════════════════════════════════════════════════════════════════════
  XAU/USD VWAP MEAN REVERSION SYSTEM v8.0
═══════════════════════════════════════════════════════════════════════════════════

STRATEGY:
  • VWAP as institutional anchor (session-based)
  • ATR bands for adaptive entry zones
  • ADX regime filter - only trade when NOT trending
  • Candlestick confirmation (engulfing, wicks)
  • Target: VWAP reversion with partial runner

TIMEFRAME: 15-minute bars
HOLDING: 1-3 sessions (same day to 2 days)

KEY INSIGHT: Gold mean-reverts inside ranges and after emotional extensions.
             We trade overreaction → snapback to VWAP / value.
             We do NOT fight strong trends.

Based on institutional VWAP defense dynamics
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
class Config:
    # API
    API_KEY = "yKbeqIdjo6Arn4AHlKwL9MocclSV8AXS"
    TICKER = "C:XAUUSD"
    
    # Timeframe
    BAR_MINUTES = 15  # 15-minute bars
    
    # VWAP Bands
    ATR_PERIOD = 14
    BAND_MULT = 1.5  # VWAP ± 1.5 * ATR
    
    # Regime Filter
    ADX_PERIOD = 14
    ADX_THRESHOLD = 25  # Only trade when ADX < 25 (ranging market)
    
    # Entry Confirmation
    MIN_WICK_RATIO = 0.5  # Wick must be 50% of candle range for wick signal
    
    # Exit
    STOP_ATR_MULT = 0.8  # Stop at 0.8 * ATR beyond entry
    PARTIAL_EXIT_PCT = 0.7  # Take 70% at VWAP
    RUNNER_ATR_MULT = 0.5  # Let 30% run to VWAP ± 0.5 ATR
    
    # Risk Management
    MAX_TRADES_PER_SESSION = 2
    MAX_CONSECUTIVE_LOSSES = 2
    MAX_HOLDING_BARS = 48  # ~12 hours max hold (48 * 15min)
    
    # Costs
    SPREAD_COST = 0.30
    
    # Data Quality
    MAX_BAR_MOVE_PCT = 3.0
    MAX_DEVIATION_FROM_MA = 8.0
    
    # Simulations
    MC_SIMULATIONS = 10000
    BLOCK_SIZE = 5


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════════
def fetch_data(days: int = 365, verbose: bool = True) -> pd.DataFrame:
    """Fetch XAU/USD data at configured timeframe"""
    all_data = []
    chunk_days = 30
    end_date = datetime.now()
    current_end = end_date
    days_fetched = 0
    
    if verbose:
        print(f"  Fetching {days} days of {Config.TICKER} {Config.BAR_MINUTES}-min data...")
    
    while days_fetched < days:
        chunk_start = current_end - timedelta(days=chunk_days)
        url = f"https://api.polygon.io/v2/aggs/ticker/{Config.TICKER}/range/{Config.BAR_MINUTES}/minute/{chunk_start.strftime('%Y-%m-%d')}/{current_end.strftime('%Y-%m-%d')}"
        
        try:
            resp = requests.get(url, params={"apiKey": Config.API_KEY, "limit": 50000, "sort": "asc"}, timeout=30)
            data = resp.json()
            if "results" in data:
                all_data.extend(data["results"])
                if verbose:
                    print(f"    {len(data['results']):,} bars")
        except Exception as e:
            if verbose:
                print(f"    Error: {e}")
        
        current_end = chunk_start - timedelta(days=1)
        days_fetched += chunk_days
    
    if not all_data:
        return None
    
    df = pd.DataFrame(all_data)
    df["timestamp"] = pd.to_datetime(df["t"], unit="ms")
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    
    if verbose:
        print(f"  Total: {len(df):,} bars ({df['timestamp'].iloc[0].date()} to {df['timestamp'].iloc[-1].date()})")
    
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# DATA QUALITY
# ═══════════════════════════════════════════════════════════════════════════════
def clean_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Remove bad data points"""
    if df is None or len(df) < 100:
        return df
    
    prices = df['close'].values
    bad_indices = []
    
    for i in range(20, len(prices)):
        # Single bar move check
        bar_move = abs(prices[i] - prices[i-1]) / prices[i-1] * 100
        if bar_move > Config.MAX_BAR_MOVE_PCT:
            bad_indices.append(i)
            continue
        
        # MA deviation check
        ma = np.mean(prices[i-20:i])
        deviation = abs(prices[i] - ma) / ma * 100
        if deviation > Config.MAX_DEVIATION_FROM_MA:
            bad_indices.append(i)
    
    if bad_indices and verbose:
        print(f"  DATA QUALITY: Removed {len(bad_indices)} bad bars")
    
    if bad_indices:
        df = df.drop(df.index[bad_indices]).reset_index(drop=True)
    
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# INDICATORS
# ═══════════════════════════════════════════════════════════════════════════════
def calc_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Calculate Average True Range"""
    n = len(close)
    tr = np.zeros(n)
    atr = np.zeros(n)
    
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i-1])
        lc = abs(low[i] - close[i-1])
        tr[i] = max(hl, hc, lc)
    
    # EMA-style ATR
    atr[period-1] = np.mean(tr[:period])
    mult = 2 / (period + 1)
    for i in range(period, n):
        atr[i] = tr[i] * mult + atr[i-1] * (1 - mult)
    
    return atr


def calc_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Calculate Average Directional Index"""
    n = len(close)
    
    # True Range
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
    
    # Directional Movement
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    
    for i in range(1, n):
        up_move = high[i] - high[i-1]
        down_move = low[i-1] - low[i]
        
        if up_move > down_move and up_move > 0:
            plus_dm[i] = up_move
        if down_move > up_move and down_move > 0:
            minus_dm[i] = down_move
    
    # Smoothed values
    atr_smooth = np.zeros(n)
    plus_dm_smooth = np.zeros(n)
    minus_dm_smooth = np.zeros(n)
    
    atr_smooth[period] = np.sum(tr[1:period+1])
    plus_dm_smooth[period] = np.sum(plus_dm[1:period+1])
    minus_dm_smooth[period] = np.sum(minus_dm[1:period+1])
    
    for i in range(period+1, n):
        atr_smooth[i] = atr_smooth[i-1] - atr_smooth[i-1]/period + tr[i]
        plus_dm_smooth[i] = plus_dm_smooth[i-1] - plus_dm_smooth[i-1]/period + plus_dm[i]
        minus_dm_smooth[i] = minus_dm_smooth[i-1] - minus_dm_smooth[i-1]/period + minus_dm[i]
    
    # DI+ and DI-
    plus_di = np.zeros(n)
    minus_di = np.zeros(n)
    
    for i in range(period, n):
        if atr_smooth[i] > 0:
            plus_di[i] = 100 * plus_dm_smooth[i] / atr_smooth[i]
            minus_di[i] = 100 * minus_dm_smooth[i] / atr_smooth[i]
    
    # DX and ADX
    dx = np.zeros(n)
    adx = np.zeros(n)
    
    for i in range(period, n):
        di_sum = plus_di[i] + minus_di[i]
        if di_sum > 0:
            dx[i] = 100 * abs(plus_di[i] - minus_di[i]) / di_sum
    
    # Smooth ADX
    adx[2*period-1] = np.mean(dx[period:2*period])
    for i in range(2*period, n):
        adx[i] = (adx[i-1] * (period - 1) + dx[i]) / period
    
    return adx


def calc_session_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate session-anchored VWAP (reset at each new trading day)"""
    df = df.copy()
    df['date'] = df['timestamp'].dt.date
    df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
    df['tp_volume'] = df['typical_price'] * df['volume']
    
    # Cumulative sum within each session
    df['cum_tp_vol'] = df.groupby('date')['tp_volume'].cumsum()
    df['cum_vol'] = df.groupby('date')['volume'].cumsum()
    
    # VWAP
    df['vwap'] = df['cum_tp_vol'] / df['cum_vol'].replace(0, np.nan)
    df['vwap'] = df['vwap'].fillna(df['close'])
    
    return df


def detect_candle_pattern(o: float, h: float, l: float, c: float, prev_o: float, prev_c: float) -> str:
    """Detect bullish/bearish patterns"""
    body = abs(c - o)
    full_range = h - l
    
    if full_range == 0:
        return "doji"
    
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    
    # Bullish engulfing
    if c > o and prev_c < prev_o:  # Current bullish, previous bearish
        if c > prev_o and o < prev_c:  # Current engulfs previous
            return "bullish_engulfing"
    
    # Bearish engulfing
    if c < o and prev_c > prev_o:  # Current bearish, previous bullish
        if c < prev_o and o > prev_c:  # Current engulfs previous
            return "bearish_engulfing"
    
    # Long lower wick (hammer-like)
    if lower_wick > body * Config.MIN_WICK_RATIO and lower_wick > upper_wick * 1.5:
        return "long_lower_wick"
    
    # Long upper wick (shooting star-like)
    if upper_wick > body * Config.MIN_WICK_RATIO and upper_wick > lower_wick * 1.5:
        return "long_upper_wick"
    
    return "none"


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATION
# ═══════════════════════════════════════════════════════════════════════════════
def generate_signals(df: pd.DataFrame) -> list:
    """Generate trading signals based on VWAP bands + ADX filter"""
    
    # Calculate indicators
    df = calc_session_vwap(df)
    
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    open_ = df['open'].values
    
    atr = calc_atr(high, low, close, Config.ATR_PERIOD)
    adx = calc_adx(high, low, close, Config.ADX_PERIOD)
    vwap = df['vwap'].values
    
    # Calculate bands
    upper_band = vwap + Config.BAND_MULT * atr
    lower_band = vwap - Config.BAND_MULT * atr
    
    signals = []
    n = len(df)
    
    # Track session trades
    current_date = None
    session_trades = 0
    consecutive_losses = 0
    
    start_idx = max(Config.ATR_PERIOD * 2, 30)
    
    for i in range(start_idx, n - Config.MAX_HOLDING_BARS):
        bar_date = df.iloc[i]['timestamp'].date()
        
        # Reset session counter
        if bar_date != current_date:
            current_date = bar_date
            session_trades = 0
        
        # Skip if max trades reached for session
        if session_trades >= Config.MAX_TRADES_PER_SESSION:
            continue
        
        # Skip if too many consecutive losses
        if consecutive_losses >= Config.MAX_CONSECUTIVE_LOSSES:
            # Reset on new session
            if bar_date != current_date:
                consecutive_losses = 0
            else:
                continue
        
        # REGIME FILTER - only trade when ADX < threshold (ranging market)
        if adx[i] >= Config.ADX_THRESHOLD:
            continue
        
        # Skip if ATR is too small (dead market)
        if atr[i] < 1.0:
            continue
        
        price = close[i]
        
        # Detect candle pattern
        pattern = detect_candle_pattern(
            open_[i], high[i], low[i], close[i],
            open_[i-1], close[i-1]
        )
        
        # LONG SIGNAL: Price touches lower band + confirmation
        if low[i] <= lower_band[i]:
            if pattern in ["bullish_engulfing", "long_lower_wick", "doji"]:
                signals.append({
                    'idx': i,
                    'timestamp': df.iloc[i]['timestamp'],
                    'direction': 'LONG',
                    'entry_price': close[i],
                    'vwap': vwap[i],
                    'atr': atr[i],
                    'adx': adx[i],
                    'lower_band': lower_band[i],
                    'upper_band': upper_band[i],
                    'pattern': pattern,
                    'stop_price': close[i] - Config.STOP_ATR_MULT * atr[i],
                    'target_price': vwap[i],
                    'runner_target': vwap[i] + Config.RUNNER_ATR_MULT * atr[i]
                })
                session_trades += 1
        
        # SHORT SIGNAL: Price touches upper band + confirmation
        elif high[i] >= upper_band[i]:
            if pattern in ["bearish_engulfing", "long_upper_wick", "doji"]:
                signals.append({
                    'idx': i,
                    'timestamp': df.iloc[i]['timestamp'],
                    'direction': 'SHORT',
                    'entry_price': close[i],
                    'vwap': vwap[i],
                    'atr': atr[i],
                    'adx': adx[i],
                    'lower_band': lower_band[i],
                    'upper_band': upper_band[i],
                    'pattern': pattern,
                    'stop_price': close[i] + Config.STOP_ATR_MULT * atr[i],
                    'target_price': vwap[i],
                    'runner_target': vwap[i] - Config.RUNNER_ATR_MULT * atr[i]
                })
                session_trades += 1
    
    return signals


# ═══════════════════════════════════════════════════════════════════════════════
# BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════
def backtest(df: pd.DataFrame, signals: list) -> list:
    """Execute backtest with partial exits"""
    trades = []
    
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    timestamps = df['timestamp'].values
    
    for sig in signals:
        idx = sig['idx']
        direction = sig['direction']
        entry = sig['entry_price']
        stop = sig['stop_price']
        target = sig['target_price']
        runner_target = sig['runner_target']
        atr = sig['atr']
        
        exit_price = None
        exit_reason = None
        exit_idx = None
        partial_taken = False
        partial_pnl = 0
        
        for j in range(1, Config.MAX_HOLDING_BARS + 1):
            if idx + j >= len(df):
                break
            
            bar_high = high[idx + j]
            bar_low = low[idx + j]
            bar_close = close[idx + j]
            
            if direction == 'LONG':
                # Check stop loss
                if bar_low <= stop:
                    exit_price = stop
                    exit_reason = "stop_loss"
                    exit_idx = idx + j
                    break
                
                # Check partial target (VWAP)
                if not partial_taken and bar_high >= target:
                    partial_pnl = (target - entry) * Config.PARTIAL_EXIT_PCT
                    partial_taken = True
                
                # Check runner target
                if partial_taken and bar_high >= runner_target:
                    exit_price = runner_target
                    exit_reason = "runner_target"
                    exit_idx = idx + j
                    break
                
                # If partial taken, use tighter stop
                if partial_taken:
                    trailing_stop = target - 0.3 * atr
                    if bar_low <= trailing_stop:
                        exit_price = trailing_stop
                        exit_reason = "trailing_stop"
                        exit_idx = idx + j
                        break
            
            else:  # SHORT
                # Check stop loss
                if bar_high >= stop:
                    exit_price = stop
                    exit_reason = "stop_loss"
                    exit_idx = idx + j
                    break
                
                # Check partial target (VWAP)
                if not partial_taken and bar_low <= target:
                    partial_pnl = (entry - target) * Config.PARTIAL_EXIT_PCT
                    partial_taken = True
                
                # Check runner target
                if partial_taken and bar_low <= runner_target:
                    exit_price = runner_target
                    exit_reason = "runner_target"
                    exit_idx = idx + j
                    break
                
                # If partial taken, use tighter stop
                if partial_taken:
                    trailing_stop = target + 0.3 * atr
                    if bar_high >= trailing_stop:
                        exit_price = trailing_stop
                        exit_reason = "trailing_stop"
                        exit_idx = idx + j
                        break
        
        # Timeout exit
        if exit_price is None:
            exit_idx = min(idx + Config.MAX_HOLDING_BARS, len(df) - 1)
            exit_price = close[exit_idx]
            exit_reason = "timeout"
        
        # Calculate P&L
        if direction == 'LONG':
            if partial_taken:
                remaining_pnl = (exit_price - entry) * (1 - Config.PARTIAL_EXIT_PCT)
                total_pnl = partial_pnl + remaining_pnl - Config.SPREAD_COST
            else:
                total_pnl = (exit_price - entry) - Config.SPREAD_COST
        else:  # SHORT
            if partial_taken:
                remaining_pnl = (entry - exit_price) * (1 - Config.PARTIAL_EXIT_PCT)
                total_pnl = partial_pnl + remaining_pnl - Config.SPREAD_COST
            else:
                total_pnl = (entry - exit_price) - Config.SPREAD_COST
        
        pnl_pct = (total_pnl / entry) * 100
        bars_held = exit_idx - idx if exit_idx else 0
        
        trades.append({
            'trade_num': len(trades) + 1,
            'entry_time': sig['timestamp'],
            'exit_time': timestamps[exit_idx] if exit_idx else None,
            'direction': direction,
            'entry': entry,
            'exit': exit_price,
            'stop': stop,
            'target': target,
            'vwap': sig['vwap'],
            'atr': atr,
            'adx': sig['adx'],
            'pattern': sig['pattern'],
            'pnl_dollars': total_pnl,
            'pnl_pct': pnl_pct,
            'exit_reason': exit_reason,
            'bars_held': bars_held,
            'hold_minutes': bars_held * Config.BAR_MINUTES,
            'partial_taken': partial_taken,
            'result': 'WIN' if pnl_pct > 0 else 'LOSS'
        })
    
    return trades


# ═══════════════════════════════════════════════════════════════════════════════
# TRADE LOG
# ═══════════════════════════════════════════════════════════════════════════════
def print_trade_log(trades: list):
    """Print detailed trade log"""
    if not trades:
        print("  No trades to display.")
        return
    
    print("\n" + "=" * 160)
    print("  TRADE LOG")
    print("=" * 160)
    
    print(f"{'#':>4} | {'DIR':^5} | {'ENTRY DATE':^16} | {'EXIT DATE':^16} | {'ENTRY':>9} | {'EXIT':>9} | {'P&L $':>9} | {'P&L %':>8} | {'RESULT':^6} | {'EXIT REASON':^14} | {'PATTERN':^18} | {'ADX':>5}")
    print("-" * 160)
    
    running_pnl = 0
    wins = 0
    losses = 0
    
    for t in trades:
        running_pnl += t['pnl_pct']
        if t['pnl_pct'] > 0:
            wins += 1
        else:
            losses += 1
        
        entry_dt = pd.Timestamp(t['entry_time']).strftime('%Y-%m-%d %H:%M') if t['entry_time'] is not None else 'N/A'
        exit_dt = pd.Timestamp(t['exit_time']).strftime('%Y-%m-%d %H:%M') if t['exit_time'] is not None else 'N/A'
        
        print(f"{t['trade_num']:>4} | {t['direction']:^5} | {entry_dt:^16} | {exit_dt:^16} | ${t['entry']:>8.2f} | ${t['exit']:>8.2f} | {t['pnl_dollars']:>+9.2f} | {t['pnl_pct']:>+7.3f}% | {t['result']:^6} | {t['exit_reason']:^14} | {t['pattern']:^18} | {t['adx']:>5.1f}")
        
        if t['trade_num'] % 25 == 0 and t['trade_num'] < len(trades):
            print("-" * 160)
            print(f"     | {'':^5} | {'--- SUBTOTAL ---':^16} | {'':<16} | {'':>9} | {'':>9} | {'':>9} | {running_pnl:>+7.2f}% | {wins}W/{losses}L |")
            print("-" * 160)
    
    print("=" * 160)
    print(f"  TOTAL: {len(trades)} trades | {wins} wins / {losses} losses | Win Rate: {(wins/len(trades)*100):.1f}% | Total P&L: {running_pnl:+.2f}%")
    print("=" * 160)
    
    # Exit breakdown
    print("\n  EXIT REASON BREAKDOWN:")
    print("  " + "-" * 60)
    
    exit_stats = {}
    for t in trades:
        reason = t['exit_reason']
        if reason not in exit_stats:
            exit_stats[reason] = {'count': 0, 'wins': 0, 'total_pnl': 0}
        exit_stats[reason]['count'] += 1
        exit_stats[reason]['total_pnl'] += t['pnl_pct']
        if t['pnl_pct'] > 0:
            exit_stats[reason]['wins'] += 1
    
    for reason, data in sorted(exit_stats.items(), key=lambda x: -x[1]['count']):
        wr = (data['wins'] / data['count'] * 100) if data['count'] > 0 else 0
        print(f"  {reason:<15} | {data['count']:>4} trades | WR: {wr:>5.1f}% | Total P&L: {data['total_pnl']:>+8.2f}%")
    
    # Pattern breakdown
    print("\n  PATTERN BREAKDOWN:")
    print("  " + "-" * 60)
    
    pattern_stats = {}
    for t in trades:
        pattern = t['pattern']
        if pattern not in pattern_stats:
            pattern_stats[pattern] = {'count': 0, 'wins': 0, 'total_pnl': 0}
        pattern_stats[pattern]['count'] += 1
        pattern_stats[pattern]['total_pnl'] += t['pnl_pct']
        if t['pnl_pct'] > 0:
            pattern_stats[pattern]['wins'] += 1
    
    for pattern, data in sorted(pattern_stats.items(), key=lambda x: -x[1]['count']):
        wr = (data['wins'] / data['count'] * 100) if data['count'] > 0 else 0
        print(f"  {pattern:<18} | {data['count']:>4} trades | WR: {wr:>5.1f}% | Total P&L: {data['total_pnl']:>+8.2f}%")
    
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════
def calc_stats(trades: list, total_days: int) -> dict:
    """Calculate comprehensive statistics"""
    if not trades or len(trades) < 2:
        return None
    
    returns = np.array([t['pnl_pct'] for t in trades])
    n = len(returns)
    
    winners = returns[returns > 0]
    losers = returns[returns <= 0]
    
    win_rate = len(winners) / n * 100
    avg_win = np.mean(winners) if len(winners) > 0 else 0
    avg_loss = abs(np.mean(losers)) if len(losers) > 0 else 0
    
    gross_profit = np.sum(winners) if len(winners) > 0 else 0
    gross_loss = abs(np.sum(losers)) if len(losers) > 0 else 1
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    
    years = total_days / 365.0
    trades_per_year = n / years if years > 0 else n
    trades_per_month = n / (total_days / 30) if total_days > 0 else n
    sharpe = (np.mean(returns) / np.std(returns)) * np.sqrt(trades_per_year) if np.std(returns) > 0 else 0
    
    # PSR
    if n > 4 and np.std(returns) > 0:
        skew = stats.skew(returns)
        kurt = stats.kurtosis(returns)
        sr = np.mean(returns) / np.std(returns)
        psr_denom = np.sqrt((1 + 0.5 * sr**2 - skew * sr + (kurt - 3) / 4 * sr**2) / n)
        psr = stats.norm.cdf(sr / psr_denom) if psr_denom > 0 else 0.5
    else:
        psr, skew, kurt = 0.5, 0, 3
    
    # VaR
    var_95 = np.percentile(returns, 5)
    var_99 = np.percentile(returns, 1)
    cvar_95 = np.mean(returns[returns <= var_95]) if np.any(returns <= var_95) else var_95
    
    # Drawdown
    equity = np.cumsum(returns)
    running_max = np.maximum.accumulate(equity)
    max_dd = np.max(running_max - equity)
    calmar = np.sum(returns) / max_dd if max_dd > 0 else np.inf
    
    # T-test
    t_stat, p_value = stats.ttest_1samp(returns, 0)
    
    # Win/loss ratio
    win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else np.inf
    
    # Expectancy per trade
    expectancy = np.mean(returns)
    
    exit_reasons = {}
    for t in trades:
        r = t['exit_reason']
        exit_reasons[r] = exit_reasons.get(r, 0) + 1
    
    return {
        'n_trades': n,
        'trades_per_month': trades_per_month,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'win_loss_ratio': win_loss_ratio,
        'profit_factor': profit_factor,
        'expectancy': expectancy,
        'total_return': np.sum(returns),
        'sharpe': sharpe,
        'psr': psr,
        'skewness': skew,
        'kurtosis': kurt,
        'var_95': var_95,
        'var_99': var_99,
        'cvar_95': cvar_95,
        'max_drawdown': max_dd,
        'calmar': calmar,
        't_stat': t_stat,
        'p_value': p_value,
        'exit_reasons': exit_reasons,
        'returns': returns
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MONTE CARLO
# ═══════════════════════════════════════════════════════════════════════════════
def monte_carlo(returns: np.ndarray, n_sim: int = Config.MC_SIMULATIONS) -> dict:
    """Bootstrap Monte Carlo"""
    n = len(returns)
    final_eq, sharpes = [], []
    
    for _ in range(n_sim):
        sampled = np.random.choice(returns, size=n, replace=True)
        final_eq.append(np.sum(sampled))
        if np.std(sampled) > 0:
            sharpes.append(np.mean(sampled) / np.std(sampled) * np.sqrt(n))
    
    return {
        'equity_5': np.percentile(final_eq, 5),
        'equity_50': np.percentile(final_eq, 50),
        'equity_95': np.percentile(final_eq, 95),
        'sharpe_50': np.percentile(sharpes, 50),
        'prob_profit': np.mean([e > 0 for e in final_eq]) * 100,
        'prob_sharpe_1': np.mean([s > 1 for s in sharpes]) * 100,
        'prob_sharpe_2': np.mean([s > 2 for s in sharpes]) * 100,
        'final_equity': final_eq,
        'sharpes': sharpes
    }


def block_bootstrap(returns: np.ndarray, n_sim: int = Config.MC_SIMULATIONS, block_size: int = Config.BLOCK_SIZE) -> dict:
    """Block bootstrap preserving autocorrelation"""
    n = len(returns)
    n_blocks = max(1, n // block_size)
    final_eq, sharpes = [], []
    
    for _ in range(n_sim):
        sampled = []
        for _ in range(n_blocks):
            start = np.random.randint(0, max(1, n - block_size + 1))
            sampled.extend(returns[start:start + block_size])
        sampled = np.array(sampled[:n])
        final_eq.append(np.sum(sampled))
        if np.std(sampled) > 0:
            sharpes.append(np.mean(sampled) / np.std(sampled) * np.sqrt(n))
    
    return {
        'equity_5': np.percentile(final_eq, 5),
        'equity_50': np.percentile(final_eq, 50),
        'equity_95': np.percentile(final_eq, 95),
        'prob_profit': np.mean([e > 0 for e in final_eq]) * 100,
        'prob_sharpe_1': np.mean([s > 1 for s in sharpes]) * 100
    }


def permutation_test(returns: np.ndarray, n_sim: int = 10000) -> dict:
    """Permutation test for statistical significance"""
    observed_mean = np.mean(returns)
    observed_sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0
    
    count_mean = 0
    count_sharpe = 0
    
    for _ in range(n_sim):
        shuffled = np.random.permutation(returns)
        # Randomly flip signs to test if positive returns are real
        signs = np.random.choice([-1, 1], size=len(returns))
        null_returns = returns * signs
        
        null_mean = np.mean(null_returns)
        null_sharpe = np.mean(null_returns) / np.std(null_returns) if np.std(null_returns) > 0 else 0
        
        if null_mean >= observed_mean:
            count_mean += 1
        if null_sharpe >= observed_sharpe:
            count_sharpe += 1
    
    return {
        'p_value_mean': count_mean / n_sim,
        'p_value_sharpe': count_sharpe / n_sim,
        'observed_mean': observed_mean,
        'observed_sharpe': observed_sharpe
    }


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════
def create_dashboard(df, trades, stats_data, mc, mc_block, perm) -> plt.Figure:
    """Create visualization dashboard"""
    
    fig = plt.figure(figsize=(24, 16))
    fig.patch.set_facecolor('white')
    fig.suptitle('XAU/USD VWAP Mean Reversion System v8.0', fontsize=18, fontweight='bold', y=0.995)
    
    gs = GridSpec(4, 4, figure=fig, hspace=0.35, wspace=0.25)
    returns = stats_data['returns']
    
    # ROW 1: Equity + Summary
    ax1 = fig.add_subplot(gs[0, :3])
    equity = np.cumsum(returns)
    ax1.plot(range(len(equity)), equity, 'green', linewidth=2)
    ax1.fill_between(range(len(equity)), equity, alpha=0.3, color='green')
    ax1.axhline(y=mc['equity_5'], color='red', linestyle='--', alpha=0.5, label=f'MC 5th: {mc["equity_5"]:.1f}%')
    ax1.axhline(y=mc['equity_95'], color='blue', linestyle='--', alpha=0.5, label=f'MC 95th: {mc["equity_95"]:.1f}%')
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax1.set_title('Equity Curve', fontsize=12)
    ax1.set_xlabel('Trade #')
    ax1.set_ylabel('Cumulative Return (%)')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # Summary
    ax_s = fig.add_subplot(gs[0, 3])
    ax_s.axis('off')
    sig_mark = "*" if stats_data['p_value'] < 0.05 else ""
    perm_mark = "*" if perm['p_value_sharpe'] < 0.05 else ""
    
    txt = f"""
============================
   PERFORMANCE
============================
Trades:        {stats_data['n_trades']}
Trades/Month:  {stats_data['trades_per_month']:.1f}
Win Rate:      {stats_data['win_rate']:.1f}%
Profit Factor: {stats_data['profit_factor']:.2f}
Win/Loss:      {stats_data['win_loss_ratio']:.2f}
Total Return:  {stats_data['total_return']:.2f}%

============================
   RISK METRICS
============================
Sharpe:        {stats_data['sharpe']:.2f}
PSR:           {stats_data['psr']:.3f}
Calmar:        {stats_data['calmar']:.2f}
Max DD:        {stats_data['max_drawdown']:.2f}%
VaR (95%):     {stats_data['var_95']:.3f}%

============================
   SIGNIFICANCE
============================
t-Stat:        {stats_data['t_stat']:.3f}
p-Value:       {stats_data['p_value']:.4f} {sig_mark}
Perm p-Value:  {perm['p_value_sharpe']:.4f} {perm_mark}

============================
   MONTE CARLO
============================
P(Profit):     {mc['prob_profit']:.1f}%
P(SR>1):       {mc['prob_sharpe_1']:.1f}%
P(SR>2):       {mc['prob_sharpe_2']:.1f}%
"""
    ax_s.text(0.02, 0.98, txt, transform=ax_s.transAxes, fontsize=9, verticalalignment='top',
              fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='#E8F4FD', alpha=0.9))
    
    # ROW 2: Distribution + MC
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.hist(returns, bins=40, density=True, alpha=0.7, color='steelblue', edgecolor='black')
    ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax2.axvline(x=np.mean(returns), color='green', linestyle='-', linewidth=2, label=f'Mean: {np.mean(returns):.3f}%')
    ax2.set_title('Return Distribution', fontsize=12)
    ax2.set_xlabel('Return (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.hist(mc['sharpes'], bins=60, density=True, alpha=0.7, color='purple', edgecolor='black')
    ax3.axvline(x=1, color='orange', linestyle='--', label='SR=1')
    ax3.axvline(x=2, color='red', linestyle='--', label='SR=2')
    ax3.axvline(x=stats_data['sharpe'], color='green', linewidth=2, label=f'Actual: {stats_data["sharpe"]:.2f}')
    ax3.set_title(f'MC Sharpe Distribution\nP(SR>2)={mc["prob_sharpe_2"]:.0f}%', fontsize=10)
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    ax4 = fig.add_subplot(gs[1, 3])
    ax4.hist(mc['final_equity'], bins=60, density=True, alpha=0.7, color='teal', edgecolor='black')
    ax4.axvline(x=0, color='red', linestyle='--')
    ax4.axvline(x=mc['equity_50'], color='green', linewidth=2, label=f'Median: {mc["equity_50"]:.1f}%')
    ax4.set_title(f'MC Final Equity\nP(Profit)={mc["prob_profit"]:.0f}%', fontsize=10)
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # ROW 3: Exit analysis + Direction
    ax5 = fig.add_subplot(gs[2, 0])
    exit_r = stats_data['exit_reasons']
    colors_map = {'runner_target': '#2ecc71', 'trailing_stop': '#3498db', 'timeout': '#f1c40f', 'stop_loss': '#e74c3c'}
    colors = [colors_map.get(l, 'gray') for l in exit_r.keys()]
    ax5.pie(list(exit_r.values()), labels=list(exit_r.keys()), autopct='%1.1f%%', colors=colors, startangle=90)
    ax5.set_title('Exit Reasons', fontsize=10)
    
    ax6 = fig.add_subplot(gs[2, 1])
    long_trades = [t for t in trades if t['direction'] == 'LONG']
    short_trades = [t for t in trades if t['direction'] == 'SHORT']
    long_wr = len([t for t in long_trades if t['pnl_pct'] > 0]) / len(long_trades) * 100 if long_trades else 0
    short_wr = len([t for t in short_trades if t['pnl_pct'] > 0]) / len(short_trades) * 100 if short_trades else 0
    bars = ax6.bar(['LONG', 'SHORT'], [long_wr, short_wr], color=['green', 'red'], edgecolor='black')
    ax6.axhline(y=50, color='gray', linestyle='--')
    ax6.set_title(f'Win Rate by Direction\nLong: {len(long_trades)} | Short: {len(short_trades)}', fontsize=10)
    ax6.set_ylim(0, 100)
    ax6.set_ylabel('Win Rate %')
    ax6.grid(True, alpha=0.3)
    
    # Drawdown
    ax7 = fig.add_subplot(gs[2, 2:])
    eq = np.cumsum(returns)
    rm = np.maximum.accumulate(eq)
    dd = rm - eq
    ax7.fill_between(range(len(dd)), 0, -dd, color='red', alpha=0.5)
    ax7.axhline(y=-stats_data['max_drawdown'], color='darkred', linestyle='--', label=f'Max DD: {stats_data["max_drawdown"]:.2f}%')
    ax7.set_title('Drawdown', fontsize=10)
    ax7.set_xlabel('Trade #')
    ax7.set_ylabel('Drawdown %')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # ROW 4: Monthly returns + Pattern analysis
    ax8 = fig.add_subplot(gs[3, :2])
    # Group by month
    monthly = {}
    for t in trades:
        month = pd.Timestamp(t['entry_time']).strftime('%Y-%m')
        if month not in monthly:
            monthly[month] = 0
        monthly[month] += t['pnl_pct']
    
    months = list(monthly.keys())
    pnls = list(monthly.values())
    colors = ['green' if p > 0 else 'red' for p in pnls]
    ax8.bar(months, pnls, color=colors, edgecolor='black')
    ax8.axhline(y=0, color='black', linestyle='-')
    ax8.set_title('Monthly P&L', fontsize=10)
    ax8.set_ylabel('Return %')
    ax8.tick_params(axis='x', rotation=45)
    ax8.grid(True, alpha=0.3)
    
    # Pattern performance
    ax9 = fig.add_subplot(gs[3, 2:])
    pattern_stats = {}
    for t in trades:
        p = t['pattern']
        if p not in pattern_stats:
            pattern_stats[p] = {'wins': 0, 'count': 0, 'pnl': 0}
        pattern_stats[p]['count'] += 1
        pattern_stats[p]['pnl'] += t['pnl_pct']
        if t['pnl_pct'] > 0:
            pattern_stats[p]['wins'] += 1
    
    patterns = list(pattern_stats.keys())
    win_rates = [pattern_stats[p]['wins']/pattern_stats[p]['count']*100 for p in patterns]
    counts = [pattern_stats[p]['count'] for p in patterns]
    
    bars = ax9.bar(patterns, win_rates, color='steelblue', edgecolor='black')
    ax9.axhline(y=50, color='red', linestyle='--')
    for bar, c in zip(bars, counts):
        ax9.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'n={c}', ha='center', fontsize=8)
    ax9.set_title('Win Rate by Pattern', fontsize=10)
    ax9.set_ylim(0, 100)
    ax9.set_ylabel('Win Rate %')
    ax9.tick_params(axis='x', rotation=15)
    ax9.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def run_backtest(show_trades: bool = True, save_chart: bool = True):
    """Run full backtest"""
    print("\n" + "=" * 80)
    print("  VWAP MEAN REVERSION BACKTEST v8.0")
    print("=" * 80)
    
    print("\n[1/7] FETCHING DATA...")
    df = fetch_data(days=365)
    if df is None or len(df) < 1000:
        print("  ERROR: Insufficient data")
        return None
    
    print("\n[2/7] CLEANING DATA...")
    df = clean_data(df)
    total_days = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]).days
    print(f"  Clean data: {len(df):,} bars over {total_days} days")
    
    print("\n[3/7] GENERATING SIGNALS...")
    signals = generate_signals(df)
    print(f"  Found {len(signals)} signals")
    
    if len(signals) < 5:
        print("  ERROR: Not enough signals")
        return None
    
    print("\n[4/7] BACKTESTING...")
    trades = backtest(df, signals)
    print(f"  Executed {len(trades)} trades")
    
    if len(trades) < 5:
        print("  ERROR: Not enough trades")
        return None
    
    if show_trades:
        print("\n[5/7] TRADE LOG...")
        print_trade_log(trades)
    
    print("\n[6/7] CALCULATING STATISTICS...")
    stats_data = calc_stats(trades, total_days)
    
    print(f"""
+-------------------------------------------------------------+
|                    BACKTEST RESULTS                         |
+-------------------------------------------------------------+
|  Trades:           {stats_data['n_trades']:<8}                            |
|  Trades/Month:     {stats_data['trades_per_month']:.1f}                               |
|  Win Rate:         {stats_data['win_rate']:.1f}%                                 |
|  Avg Win:          {stats_data['avg_win']:.3f}%                              |
|  Avg Loss:         {stats_data['avg_loss']:.3f}%                              |
|  Win/Loss Ratio:   {stats_data['win_loss_ratio']:.2f}                                 |
|  Profit Factor:    {stats_data['profit_factor']:.2f}                                 |
|  Total Return:     {stats_data['total_return']:.2f}%                               |
+-------------------------------------------------------------+
|  Sharpe:           {stats_data['sharpe']:.2f}                                 |
|  PSR:              {stats_data['psr']:.3f}                                |
|  Calmar:           {stats_data['calmar']:.2f}                                 |
|  Max Drawdown:     {stats_data['max_drawdown']:.2f}%                               |
+-------------------------------------------------------------+
|  VaR (95%):        {stats_data['var_95']:.3f}%                              |
|  VaR (99%):        {stats_data['var_99']:.3f}%                              |
|  CVaR (95%):       {stats_data['cvar_95']:.3f}%                              |
+-------------------------------------------------------------+
|  t-Statistic:      {stats_data['t_stat']:.3f}                                |
|  p-Value:          {stats_data['p_value']:.4f}                               |
+-------------------------------------------------------------+
""")
    
    print("[7/7] RUNNING SIMULATIONS...")
    mc = monte_carlo(stats_data['returns'])
    mc_block = block_bootstrap(stats_data['returns'])
    perm = permutation_test(stats_data['returns'])
    
    print(f"  MC Bootstrap:     P(Profit)={mc['prob_profit']:.1f}%, P(SR>1)={mc['prob_sharpe_1']:.1f}%, P(SR>2)={mc['prob_sharpe_2']:.1f}%")
    print(f"  Block Bootstrap:  P(Profit)={mc_block['prob_profit']:.1f}%")
    print(f"  Permutation Test: p-value={perm['p_value_sharpe']:.4f}")
    
    if save_chart:
        print("\n  Generating visualization...")
        fig = create_dashboard(df, trades, stats_data, mc, mc_block, perm)
        path = os.path.join(os.path.expanduser('~'), 'Downloads', 'gold_vwap_v8.png')
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {path}")
        try:
            plt.show()
        except:
            pass
    
    # VERDICT
    print("\n" + "=" * 80)
    print("  VERDICT")
    print("=" * 80)
    
    checks = [
        (stats_data['sharpe'] > 1.0, f"Sharpe > 1.0: {stats_data['sharpe']:.2f}"),
        (stats_data['sharpe'] > 2.0, f"Sharpe > 2.0: {stats_data['sharpe']:.2f}"),
        (stats_data['profit_factor'] > 1.3, f"Profit Factor > 1.3: {stats_data['profit_factor']:.2f}"),
        (mc['prob_profit'] > 80, f"MC P(Profit) > 80%: {mc['prob_profit']:.1f}%"),
        (mc['prob_sharpe_2'] > 30, f"MC P(SR>2) > 30%: {mc['prob_sharpe_2']:.1f}%"),
        (stats_data['max_drawdown'] < 10, f"Max DD < 10%: {stats_data['max_drawdown']:.2f}%"),
        (perm['p_value_sharpe'] < 0.05, f"Perm p-value < 0.05: {perm['p_value_sharpe']:.4f}"),
        (stats_data['win_rate'] > 55, f"Win Rate > 55%: {stats_data['win_rate']:.1f}%"),
    ]
    
    passed = sum(1 for c, _ in checks if c)
    for check, text in checks:
        print(f"  [{'PASS' if check else 'FAIL'}] {text}")
    
    print(f"\n  Score: {passed}/8")
    if passed >= 6:
        print("  *** STRATEGY VALIDATED - PRODUCTION READY ***")
    elif passed >= 4:
        print("  ** PROMISING EDGE - NEEDS REFINEMENT **")
    else:
        print("  * INSUFFICIENT EDGE *")
    
    return {'df': df, 'trades': trades, 'stats': stats_data, 'mc': mc, 'perm': perm}


def main():
    print("""
================================================================================

  ██╗   ██╗██╗    ██╗ █████╗ ██████╗     ███╗   ███╗██████╗ 
  ██║   ██║██║    ██║██╔══██╗██╔══██╗    ████╗ ████║██╔══██╗
  ██║   ██║██║ █╗ ██║███████║██████╔╝    ██╔████╔██║██████╔╝
  ╚██╗ ██╔╝██║███╗██║██╔══██║██╔═══╝     ██║╚██╔╝██║██╔══██╗
   ╚████╔╝ ╚███╔███╔╝██║  ██║██║         ██║ ╚═╝ ██║██║  ██║
    ╚═══╝   ╚══╝╚══╝ ╚═╝  ╚═╝╚═╝         ╚═╝     ╚═╝╚═╝  ╚═╝

              XAU/USD VWAP MEAN REVERSION v8.0
              
  Strategy:
    - Session-anchored VWAP as institutional mean
    - ATR bands for adaptive entry zones  
    - ADX < 25 regime filter (ranging markets only)
    - Candlestick confirmation (engulfing, wicks)
    - Partial exit at VWAP, runner to VWAP ± 0.5 ATR
    
================================================================================

  Press Enter to run backtest...
""")
    input()
    run_backtest()


if __name__ == "__main__":
    main()
