"""
═══════════════════════════════════════════════════════════════════════════════════
  XAU/USD MEAN REVERSION TRADING SYSTEM v7.1
═══════════════════════════════════════════════════════════════════════════════════

COMPLETE SYSTEM:
  • Full backtest with all metrics (VaR, Sharpe, PSR, Monte Carlo, GBM)
  • Live signal generator with real-time monitoring
  • Trade alerts with entry/stop/target levels
  • Confidence scoring based on historical performance
  • Console alerts + optional sound notifications
  • TRADE LOG - Full trade-by-trade breakdown in terminal

MODES:
  1. BACKTEST  - Run full historical analysis with visualizations
  2. SCAN      - Single scan for current signal
  3. MONITOR   - Continuous monitoring with alerts
  4. FULL      - Backtest + continuous monitoring

Based on López de Prado's HFT research
Strategy: Long-only mean reversion on oversold gold (Z < -2.5)
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
from scipy.stats import norm as normal_dist
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
import sys
import time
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
    
    # Strategy Parameters
    OU_LOOKBACK = 100
    ZSCORE_ENTRY = -2.5
    ZSCORE_PARTIAL_EXIT = -1.0
    ZSCORE_FULL_EXIT = 0.0
    MIN_HALF_LIFE = 3
    MAX_HALF_LIFE = 40
    MAX_HOLDING_MULT = 3.0
    STOP_ZSCORE_MULT = 1.5
    
    # Costs
    SPREAD_COST = 0.30
    
    # Simulations
    MC_SIMULATIONS = 10000
    BLOCK_SIZE = 7
    GBM_PATHS = 500
    
    # Scanner
    SCAN_INTERVAL_SECONDS = 300
    ALERT_COOLDOWN_MINUTES = 30


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════════
def fetch_data(days: int = 730, verbose: bool = True) -> pd.DataFrame:
    """Fetch XAU/USD 5-minute data"""
    all_data = []
    chunk_days = 30
    end_date = datetime.now()
    current_end = end_date
    days_fetched = 0
    
    if verbose:
        print(f"  Fetching {days} days of {Config.TICKER} data...")
    
    while days_fetched < days:
        chunk_start = current_end - timedelta(days=chunk_days)
        url = f"https://api.polygon.io/v2/aggs/ticker/{Config.TICKER}/range/5/minute/{chunk_start.strftime('%Y-%m-%d')}/{current_end.strftime('%Y-%m-%d')}"
        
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


def fetch_recent(bars: int = 500) -> pd.DataFrame:
    """Fetch recent data for live scanning"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=int(bars / 200) + 3)
    
    url = f"https://api.polygon.io/v2/aggs/ticker/{Config.TICKER}/range/5/minute/{start_date.strftime('%Y-%m-%d')}/{end_date.strftime('%Y-%m-%d')}"
    
    try:
        resp = requests.get(url, params={"apiKey": Config.API_KEY, "limit": 50000, "sort": "asc"}, timeout=30)
        data = resp.json()
        
        if "results" not in data:
            return None
        
        df = pd.DataFrame(data["results"])
        df["timestamp"] = pd.to_datetime(df["t"], unit="ms")
        df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        df = df[["timestamp", "open", "high", "low", "close", "volume"]]
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        
        return df.tail(bars).reset_index(drop=True)
    except:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# ORNSTEIN-UHLENBECK PROCESS
# ═══════════════════════════════════════════════════════════════════════════════
def fit_ou(prices: np.ndarray) -> dict:
    """Fit OU mean reversion model"""
    if len(prices) < 20:
        return None
    
    log_p = np.log(prices)
    X, Y = log_p[:-1], log_p[1:]
    n = len(X)
    
    X_mean, Y_mean = np.mean(X), np.mean(Y)
    cov_xy = np.sum((X - X_mean) * (Y - Y_mean)) / n
    var_x = np.sum((X - X_mean) ** 2) / n
    
    if var_x < 1e-10:
        return None
    
    b = cov_xy / var_x
    a = Y_mean - b * X_mean
    
    if b <= 0.01 or b >= 0.99:
        return None
    
    theta = -np.log(b)
    mu = a / (1 - b)
    half_life = np.log(2) / theta
    entry_std = np.std(log_p)
    
    return {
        'theta': theta,
        'mu': mu,
        'mu_price': np.exp(mu),
        'half_life': half_life,
        'entry_std': entry_std,
        'b': b
    }


def calc_zscore(price: float, mu_log: float, std: float) -> float:
    """Calculate z-score"""
    if std < 1e-10:
        return 0
    return (np.log(price) - mu_log) / std


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATION & BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════
def generate_signals(df: pd.DataFrame) -> list:
    """Generate trading signals"""
    signals = []
    prices = df['close'].values
    n = len(prices)
    max_hold = int(Config.MAX_HALF_LIFE * Config.MAX_HOLDING_MULT)
    
    for i in range(Config.OU_LOOKBACK + 10, n - max_hold):
        window = prices[i - Config.OU_LOOKBACK:i]
        ou = fit_ou(window)
        
        if ou is None:
            continue
        if ou['half_life'] < Config.MIN_HALF_LIFE or ou['half_life'] > Config.MAX_HALF_LIFE:
            continue
        
        z = calc_zscore(prices[i], ou['mu'], ou['entry_std'])
        
        if z < Config.ZSCORE_ENTRY:
            signals.append({
                'idx': i,
                'timestamp': df.iloc[i]['timestamp'],
                'entry_price': prices[i],
                'zscore': z,
                'half_life': ou['half_life'],
                'mu_log': ou['mu'],
                'mu_price': ou['mu_price'],
                'entry_std': ou['entry_std']
            })
    
    return signals


def backtest(df: pd.DataFrame, signals: list) -> list:
    """Execute backtest"""
    trades = []
    prices = df['close'].values
    timestamps = df['timestamp'].values
    
    for sig in signals:
        idx = sig['idx']
        entry = sig['entry_price']
        entry_z = sig['zscore']
        mu_log = sig['mu_log']
        half_life = sig['half_life']
        entry_std = sig['entry_std']
        
        max_hold = min(int(Config.MAX_HOLDING_MULT * half_life), int(Config.MAX_HALF_LIFE * Config.MAX_HOLDING_MULT))
        stop_z = entry_z * Config.STOP_ZSCORE_MULT
        
        exit_price = None
        exit_reason = None
        exit_idx = None
        bars_held = 0
        partial_taken = False
        partial_pnl = 0
        exit_z = None
        
        for j in range(1, max_hold + 1):
            if idx + j >= len(df):
                break
            
            current_price = prices[idx + j]
            bars_held = j
            current_z = calc_zscore(current_price, mu_log, entry_std)
            
            if current_z < stop_z:
                exit_price = current_price
                exit_reason = "stop_loss"
                exit_idx = idx + j
                exit_z = current_z
                break
            
            if not partial_taken and current_z >= Config.ZSCORE_PARTIAL_EXIT:
                partial_pnl = (current_price - entry) * 0.5
                partial_taken = True
            
            if current_z >= Config.ZSCORE_FULL_EXIT:
                exit_price = current_price
                exit_reason = "mean_reversion"
                exit_idx = idx + j
                exit_z = current_z
                break
        
        if exit_price is None and idx + bars_held < len(df):
            exit_price = prices[idx + bars_held]
            exit_reason = "timeout"
            exit_idx = idx + bars_held
            exit_z = calc_zscore(exit_price, mu_log, entry_std)
        
        if exit_price is None:
            continue
        
        if partial_taken:
            total_pnl = partial_pnl + (exit_price - entry) * 0.5 - Config.SPREAD_COST
        else:
            total_pnl = (exit_price - entry) - Config.SPREAD_COST
        
        pnl_pct = (total_pnl / entry) * 100
        
        trades.append({
            'trade_num': len(trades) + 1,
            'entry_time': sig['timestamp'],
            'exit_time': timestamps[exit_idx] if exit_idx else None,
            'idx': idx,
            'exit_idx': exit_idx,
            'entry': entry,
            'exit': exit_price,
            'pnl_dollars': total_pnl,
            'pnl_pct': pnl_pct,
            'exit_reason': exit_reason,
            'bars_held': bars_held,
            'hold_minutes': bars_held * 5,
            'half_life': half_life,
            'entry_zscore': sig['zscore'],
            'exit_zscore': exit_z,
            'target_price': sig['mu_price'],
            'partial_taken': partial_taken,
            'result': 'WIN' if pnl_pct > 0 else 'LOSS'
        })
    
    return trades


# ═══════════════════════════════════════════════════════════════════════════════
# TRADE LOG
# ═══════════════════════════════════════════════════════════════════════════════
def print_trade_log(trades: list):
    """Print detailed trade log to terminal"""
    if not trades:
        print("  No trades to display.")
        return
    
    print("\n" + "═" * 140)
    print("  TRADE LOG - All Executed Trades")
    print("═" * 140)
    
    # Header
    print(f"{'#':>4} │ {'ENTRY DATE':^16} │ {'EXIT DATE':^16} │ {'ENTRY':>10} │ {'EXIT':>10} │ {'P&L $':>9} │ {'P&L %':>8} │ {'RESULT':^6} │ {'EXIT REASON':^14} │ {'BARS':>5} │ {'Z-IN':>6} │ {'Z-OUT':>6}")
    print("─" * 140)
    
    running_pnl = 0
    wins = 0
    losses = 0
    
    for t in trades:
        running_pnl += t['pnl_pct']
        if t['pnl_pct'] > 0:
            wins += 1
            result_color = "WIN"
        else:
            losses += 1
            result_color = "LOSS"
        
        entry_dt = t['entry_time'].strftime('%Y-%m-%d %H:%M') if t['entry_time'] else 'N/A'
        exit_dt = t['exit_time'].strftime('%Y-%m-%d %H:%M') if t['exit_time'] else 'N/A'
        
        print(f"{t['trade_num']:>4} │ {entry_dt:^16} │ {exit_dt:^16} │ ${t['entry']:>9.2f} │ ${t['exit']:>9.2f} │ {t['pnl_dollars']:>+9.2f} │ {t['pnl_pct']:>+7.3f}% │ {result_color:^6} │ {t['exit_reason']:^14} │ {t['bars_held']:>5} │ {t['entry_zscore']:>+6.2f} │ {t['exit_zscore']:>+6.2f}")
        
        # Print separator every 25 trades for readability
        if t['trade_num'] % 25 == 0 and t['trade_num'] < len(trades):
            print("─" * 140)
            print(f"     │ {'--- SUBTOTAL ---':^16} │ {' ':^16} │ {' ':^10} │ {' ':^10} │ {' ':^9} │ {running_pnl:>+7.2f}% │ {wins}W/{losses}L │ {' ':^14} │ {' ':^5} │ {' ':^6} │ {' ':^6}")
            print("─" * 140)
    
    # Summary
    print("═" * 140)
    print(f"  TOTAL: {len(trades)} trades │ {wins} wins / {losses} losses │ Win Rate: {(wins/len(trades)*100):.1f}% │ Total P&L: {running_pnl:+.2f}%")
    print("═" * 140)
    
    # Additional breakdown
    print("\n  EXIT REASON BREAKDOWN:")
    print("  " + "─" * 50)
    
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
        print(f"  {reason:<15} │ {data['count']:>4} trades │ WR: {wr:>5.1f}% │ Total P&L: {data['total_pnl']:>+8.2f}%")
    
    print("  " + "─" * 50)
    
    # Best and worst trades
    best_trade = max(trades, key=lambda x: x['pnl_pct'])
    worst_trade = min(trades, key=lambda x: x['pnl_pct'])
    
    print(f"\n  BEST TRADE:  #{best_trade['trade_num']} on {best_trade['entry_time'].strftime('%Y-%m-%d %H:%M')} │ {best_trade['pnl_pct']:+.3f}% │ Entry Z: {best_trade['entry_zscore']:.2f}")
    print(f"  WORST TRADE: #{worst_trade['trade_num']} on {worst_trade['entry_time'].strftime('%Y-%m-%d %H:%M')} │ {worst_trade['pnl_pct']:+.3f}% │ Entry Z: {worst_trade['entry_zscore']:.2f}")
    
    # Streaks
    max_win_streak = 0
    max_loss_streak = 0
    current_win = 0
    current_loss = 0
    
    for t in trades:
        if t['pnl_pct'] > 0:
            current_win += 1
            current_loss = 0
            max_win_streak = max(max_win_streak, current_win)
        else:
            current_loss += 1
            current_win = 0
            max_loss_streak = max(max_loss_streak, current_loss)
    
    print(f"\n  MAX WIN STREAK:  {max_win_streak} trades")
    print(f"  MAX LOSS STREAK: {max_loss_streak} trades")
    
    # Average hold times
    avg_hold_win = np.mean([t['hold_minutes'] for t in trades if t['pnl_pct'] > 0]) if wins > 0 else 0
    avg_hold_loss = np.mean([t['hold_minutes'] for t in trades if t['pnl_pct'] <= 0]) if losses > 0 else 0
    
    print(f"\n  AVG HOLD (winners):  {avg_hold_win:.0f} min ({avg_hold_win/5:.1f} bars)")
    print(f"  AVG HOLD (losers):   {avg_hold_loss:.0f} min ({avg_hold_loss/5:.1f} bars)")
    
    print("\n")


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
    
    exit_reasons = {}
    for t in trades:
        r = t['exit_reason']
        exit_reasons[r] = exit_reasons.get(r, 0) + 1
    
    return {
        'n_trades': n,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'expectancy': np.mean(returns),
        'total_return': np.sum(returns),
        'sharpe': sharpe,
        'trades_per_year': trades_per_year,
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
        'drift': np.mean(returns),
        'volatility': np.std(returns),
        'exit_reasons': exit_reasons,
        'returns': returns
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MONTE CARLO & GBM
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
        'final_equity': final_eq,
        'sharpes': sharpes
    }


def block_bootstrap(returns: np.ndarray, n_sim: int = Config.MC_SIMULATIONS, block_size: int = Config.BLOCK_SIZE) -> dict:
    """Block bootstrap"""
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
        'sharpe_50': np.percentile(sharpes, 50),
        'prob_profit': np.mean([e > 0 for e in final_eq]) * 100,
        'prob_sharpe_1': np.mean([s > 1 for s in sharpes]) * 100,
        'final_equity': final_eq,
        'sharpes': sharpes,
        'block_size': block_size
    }


def gbm_sim(drift: float, vol: float, n_trades: int, n_paths: int = Config.GBM_PATHS) -> dict:
    """GBM simulation"""
    paths = np.zeros((n_paths, n_trades + 1))
    paths[:, 0] = 100
    
    mu, sigma = drift / 100, vol / 100
    
    for i in range(n_paths):
        for t in range(1, n_trades + 1):
            z = np.random.standard_normal()
            paths[i, t] = paths[i, t-1] * np.exp((mu - 0.5 * sigma**2) + sigma * z)
    
    final = paths[:, -1]
    
    return {
        'paths': paths,
        'drift': drift,
        'volatility': vol,
        'final_50': np.percentile(final, 50),
        'prob_profit': np.mean(final > 100) * 100,
        'expected_final': np.mean(final)
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE SIGNAL SCANNER
# ═══════════════════════════════════════════════════════════════════════════════
class SignalScanner:
    """Live signal scanner with alerts"""
    
    def __init__(self, historical_trades: list = None):
        self.historical_trades = historical_trades or []
        self.last_alert_time = None
        self.last_alert_price = None
    
    def scan(self) -> dict:
        """Scan for current signal"""
        df = fetch_recent(bars=500)
        
        if df is None or len(df) < Config.OU_LOOKBACK + 10:
            return {'error': 'Failed to fetch data', 'has_signal': False}
        
        prices = df['close'].values
        current_price = prices[-1]
        current_time = df.iloc[-1]['timestamp']
        
        # Fit OU
        window = prices[-Config.OU_LOOKBACK:]
        ou = fit_ou(window)
        
        if ou is None:
            return {
                'has_signal': False,
                'reason': 'OU fit failed',
                'current_price': current_price,
                'timestamp': current_time
            }
        
        z = calc_zscore(current_price, ou['mu'], ou['entry_std'])
        
        # Calculate levels
        stop_price = np.exp(ou['mu'] + z * Config.STOP_ZSCORE_MULT * ou['entry_std'])
        target_price = ou['mu_price']
        
        risk = abs(current_price - stop_price)
        reward = abs(target_price - current_price)
        rr_ratio = reward / risk if risk > 0 else 0
        
        # Historical win rate at similar Z
        similar_trades = [t for t in self.historical_trades 
                         if z - 0.5 <= t.get('entry_zscore', 0) <= z + 0.5]
        if similar_trades:
            hist_wr = len([t for t in similar_trades if t['pnl_pct'] > 0]) / len(similar_trades) * 100
        else:
            hist_wr = 50
        
        # Check signal
        has_signal = (z < Config.ZSCORE_ENTRY and 
                      Config.MIN_HALF_LIFE <= ou['half_life'] <= Config.MAX_HALF_LIFE)
        
        # Confidence
        confidence = 0
        if has_signal:
            z_factor = min(abs(z) / 4, 1) * 30
            hl_factor = 20 if 5 <= ou['half_life'] <= 20 else 10
            wr_factor = (hist_wr - 50)
            confidence = max(0, min(100, 50 + z_factor + hl_factor + wr_factor))
        
        return {
            'has_signal': has_signal,
            'timestamp': current_time,
            'current_price': current_price,
            'zscore': z,
            'half_life': ou['half_life'],
            'mu_price': target_price,
            'theta': ou['theta'],
            'stop_price': stop_price,
            'target_price': target_price,
            'risk_reward': rr_ratio,
            'confidence': confidence,
            'historical_wr': hist_wr,
            'expected_bars': int(ou['half_life'] * 2),
            'expected_minutes': int(ou['half_life'] * 2 * 5),
            'risk_dollars': risk,
            'reward_dollars': reward
        }
    
    def should_alert(self, signal: dict) -> bool:
        """Check if we should send alert (cooldown logic)"""
        if not signal.get('has_signal'):
            return False
        
        now = datetime.now()
        
        if self.last_alert_time:
            minutes_since = (now - self.last_alert_time).total_seconds() / 60
            if minutes_since < Config.ALERT_COOLDOWN_MINUTES:
                return False
        
        return True
    
    def alert(self, signal: dict):
        """Display alert"""
        self.last_alert_time = datetime.now()
        self.last_alert_price = signal['current_price']
        
        print("\n" + "=" * 80)
        print(f"""
  TRADE SIGNAL ALERT - LONG XAU/USD
  Time:       {signal['timestamp']}

  ENTRY:   ${signal['current_price']:>10.2f}
  STOP:    ${signal['stop_price']:>10.2f}  (Risk: ${signal['risk_dollars']:.2f})
  TARGET:  ${signal['target_price']:>10.2f}  (Reward: ${signal['reward_dollars']:.2f})
  R:R:     {signal['risk_reward']:>10.2f}

  Z-Score:       {signal['zscore']:>8.2f}
  Half-Life:     {signal['half_life']:>8.1f} bars ({signal['expected_minutes']} min expected hold)
  Confidence:    {signal['confidence']:>8.0f}%
  Historical WR: {signal['historical_wr']:>8.1f}% (at similar Z)
""")
        print("=" * 80 + "\n")
        
        # Try to play sound (Windows)
        try:
            import winsound
            winsound.Beep(1000, 500)
            winsound.Beep(1500, 500)
        except:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════
def create_dashboard(df, trades, stats, mc, mc_block, gbm, current) -> plt.Figure:
    """Create visualization dashboard"""
    
    fig = plt.figure(figsize=(24, 18))
    fig.patch.set_facecolor('white')
    fig.suptitle('XAU/USD Mean Reversion Trading System v7.1', fontsize=18, fontweight='bold', y=0.995)
    
    gs = GridSpec(5, 4, figure=fig, hspace=0.35, wspace=0.25, height_ratios=[1.2, 1, 1, 1, 0.8])
    returns = stats['returns']
    
    # ROW 1: Price + Summary
    ax1 = fig.add_subplot(gs[0, :3])
    prices = df['close'].values
    timestamps = df['timestamp'].values
    
    ax1.plot(timestamps, prices, 'steelblue', linewidth=0.8, alpha=0.8)
    
    entry_idx = [t['idx'] for t in trades]
    colors = ['green' if t['pnl_pct'] > 0 else 'red' for t in trades]
    ax1.scatter([timestamps[i] for i in entry_idx], [prices[i] for i in entry_idx], c=colors, s=25, alpha=0.7, zorder=5)
    ax1.axhline(y=prices[-1], color='orange', linestyle='--', alpha=0.7, label=f'Current: ${prices[-1]:.2f}')
    
    ax1.set_title('Gold Price with Trade Entries', fontsize=12)
    ax1.set_ylabel('Price ($)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Summary
    ax_s = fig.add_subplot(gs[0, 3])
    ax_s.axis('off')
    sig_mark = "*" if stats['p_value'] < 0.05 else "o"
    
    txt = f"""
==========================
   PERFORMANCE
==========================
Trades:        {stats['n_trades']}
Win Rate:      {stats['win_rate']:.1f}%
Profit Factor: {stats['profit_factor']:.2f}
Total Return:  {stats['total_return']:.2f}%

==========================
   RISK METRICS
==========================
Sharpe:        {stats['sharpe']:.2f}
PSR:           {stats['psr']:.3f}
Calmar:        {stats['calmar']:.2f}
Max DD:        {stats['max_drawdown']:.2f}%

==========================
   VALUE AT RISK
==========================
VaR (95%):     {stats['var_95']:.3f}%
VaR (99%):     {stats['var_99']:.3f}%
CVaR (95%):    {stats['cvar_95']:.3f}%

==========================
   STATISTICS
==========================
t-Stat:        {stats['t_stat']:.3f}
p-Value:       {stats['p_value']:.4f} {sig_mark}
Drift:         {stats['drift']:.4f}%
Vol:           {stats['volatility']:.4f}%
"""
    ax_s.text(0.02, 0.98, txt, transform=ax_s.transAxes, fontsize=9, verticalalignment='top',
              fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='#E8F4FD', alpha=0.9))
    
    # ROW 2: Equity + Distribution
    ax2 = fig.add_subplot(gs[1, :2])
    equity = np.cumsum(returns)
    ax2.plot(range(len(equity)), equity, 'green', linewidth=2)
    ax2.fill_between(range(len(equity)), equity, alpha=0.3, color='green')
    ax2.axhline(y=mc['equity_5'], color='red', linestyle='--', alpha=0.5, label=f'MC 5th: {mc["equity_5"]:.1f}%')
    ax2.axhline(y=mc['equity_95'], color='blue', linestyle='--', alpha=0.5, label=f'MC 95th: {mc["equity_95"]:.1f}%')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.set_title('Equity Curve', fontsize=12)
    ax2.set_xlabel('Trade #')
    ax2.set_ylabel('Cumulative Return (%)')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    ax3 = fig.add_subplot(gs[1, 2:])
    ax3.hist(returns, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
    x_r = np.linspace(min(returns), max(returns), 100)
    ax3.plot(x_r, normal_dist.pdf(x_r, stats['drift'], stats['volatility']), 'r-', linewidth=2)
    ax3.axvline(x=stats['var_95'], color='orange', linestyle='--', linewidth=2, label=f'VaR 95%: {stats["var_95"]:.2f}%')
    ax3.axvline(x=stats['var_99'], color='red', linestyle='--', linewidth=2, label=f'VaR 99%: {stats["var_99"]:.2f}%')
    ax3.axvline(x=0, color='black', linestyle='-', alpha=0.5)
    ax3.set_title('Return Distribution with VaR', fontsize=12)
    ax3.set_xlabel('Return (%)')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # ROW 3: Monte Carlo
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.hist(mc['final_equity'], bins=80, density=True, alpha=0.7, color='purple', edgecolor='black')
    ax4.axvline(x=mc['equity_50'], color='green', linewidth=2, label=f'Med: {mc["equity_50"]:.1f}%')
    ax4.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax4.set_title(f'MC Bootstrap\nP(Profit)={mc["prob_profit"]:.0f}%', fontsize=10)
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.hist(mc['sharpes'], bins=80, density=True, alpha=0.7, color='teal', edgecolor='black')
    ax5.axvline(x=1, color='orange', linestyle='--', label='SR=1')
    ax5.axvline(x=2, color='red', linestyle='--', label='SR=2')
    ax5.axvline(x=mc['sharpe_50'], color='green', linewidth=2, label=f'Med: {mc["sharpe_50"]:.2f}')
    ax5.set_title(f'MC Sharpe\nP(SR>1)={mc["prob_sharpe_1"]:.0f}%', fontsize=10)
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)
    
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.hist(mc_block['final_equity'], bins=80, density=True, alpha=0.7, color='darkviolet', edgecolor='black')
    ax6.axvline(x=mc_block['equity_50'], color='green', linewidth=2, label=f'Med: {mc_block["equity_50"]:.1f}%')
    ax6.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax6.set_title(f'Block Bootstrap (b={mc_block["block_size"]})\nP(Profit)={mc_block["prob_profit"]:.0f}%', fontsize=10)
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)
    
    ax7 = fig.add_subplot(gs[2, 3])
    paths = gbm['paths']
    for i in range(min(100, len(paths))):
        ax7.plot(paths[i], alpha=0.1, color='blue', linewidth=0.5)
    p50 = np.percentile(paths, 50, axis=0)
    p5 = np.percentile(paths, 5, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    ax7.plot(p50, 'g-', linewidth=2, label='Median')
    ax7.fill_between(range(len(p5)), p5, p95, alpha=0.2, color='green')
    ax7.axhline(y=100, color='black', linestyle='--', alpha=0.5)
    ax7.set_title(f'GBM Projection\nmu={gbm["drift"]:.3f}%, sigma={gbm["volatility"]:.3f}%', fontsize=10)
    ax7.legend(fontsize=8)
    ax7.grid(True, alpha=0.3)
    
    # ROW 4: Analysis
    ax8 = fig.add_subplot(gs[3, 0])
    z_bins = [(-8, -4), (-4, -3.5), (-3.5, -3), (-3, -2.75), (-2.75, -2.5)]
    z_labels, z_wrs, z_counts = [], [], []
    for z_min, z_max in z_bins:
        bt = [t for t in trades if z_min <= t['entry_zscore'] < z_max]
        if bt:
            z_labels.append(f'{z_max}')
            z_wrs.append(len([t for t in bt if t['pnl_pct'] > 0]) / len(bt) * 100)
            z_counts.append(len(bt))
    if z_labels:
        bars = ax8.bar(z_labels, z_wrs, color='steelblue', edgecolor='black')
        ax8.axhline(y=50, color='red', linestyle='--', alpha=0.5)
        for bar, c in zip(bars, z_counts):
            ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'n={c}', ha='center', fontsize=8)
    ax8.set_title('Win Rate by Z-Score', fontsize=10)
    ax8.set_ylim(0, 100)
    ax8.grid(True, alpha=0.3)
    
    ax9 = fig.add_subplot(gs[3, 1])
    exit_r = stats['exit_reasons']
    colors_map = {'mean_reversion': '#2ecc71', 'timeout': '#f1c40f', 'stop_loss': '#e74c3c'}
    ax9.pie(list(exit_r.values()), labels=list(exit_r.keys()), autopct='%1.1f%%',
            colors=[colors_map.get(l, 'gray') for l in exit_r.keys()], startangle=90)
    ax9.set_title('Exit Reasons', fontsize=10)
    
    ax10 = fig.add_subplot(gs[3, 2:])
    eq = np.cumsum(returns)
    rm = np.maximum.accumulate(eq)
    dd = rm - eq
    ax10.fill_between(range(len(dd)), 0, -dd, color='red', alpha=0.5)
    ax10.axhline(y=-stats['max_drawdown'], color='darkred', linestyle='--', label=f'Max DD: {stats["max_drawdown"]:.2f}%')
    ax10.set_title('Drawdown', fontsize=10)
    ax10.legend()
    ax10.grid(True, alpha=0.3)
    
    # ROW 5: Signal Status
    ax11 = fig.add_subplot(gs[4, :])
    ax11.axis('off')
    
    if current.get('has_signal'):
        sig_color = '#2ecc71'
        sig_txt = f"ACTIVE SIGNAL: LONG @ ${current['current_price']:.2f}  |  Z: {current['zscore']:.2f}  |  Stop: ${current['stop_price']:.2f}  |  Target: ${current['target_price']:.2f}  |  R:R: {current['risk_reward']:.2f}  |  Conf: {current['confidence']:.0f}%"
    else:
        sig_color = '#95a5a6'
        sig_txt = f"NO SIGNAL  |  Price: ${current.get('current_price', 0):.2f}  |  Z-Score: {current.get('zscore', 0):.2f}  |  Waiting for Z < {Config.ZSCORE_ENTRY}  |  Equilibrium: ${current.get('mu_price', 0):.2f}  |  Half-Life: {current.get('half_life', 0):.1f} bars"
    
    ax11.text(0.5, 0.5, sig_txt, transform=ax11.transAxes, fontsize=11, va='center', ha='center',
              fontfamily='monospace', bbox=dict(boxstyle='round', facecolor=sig_color, alpha=0.3))
    
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION MODES
# ═══════════════════════════════════════════════════════════════════════════════
def run_backtest(save_chart: bool = True, show_trade_log: bool = True):
    """Run full backtest"""
    print("\n" + "=" * 80)
    print("  BACKTEST MODE")
    print("=" * 80)
    
    print("\n[1/7] FETCHING DATA...")
    df = fetch_data(days=730)
    if df is None or len(df) < 5000:
        print("  ERROR: Insufficient data")
        return None
    total_days = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]).days
    
    print("\n[2/7] GENERATING SIGNALS...")
    signals = generate_signals(df)
    print(f"  Found {len(signals)} signals")
    
    print("\n[3/7] BACKTESTING...")
    trades = backtest(df, signals)
    print(f"  Executed {len(trades)} trades")
    
    if len(trades) < 10:
        print("  ERROR: Not enough trades")
        return None
    
    # TRADE LOG
    if show_trade_log:
        print("\n[4/7] TRADE LOG...")
        print_trade_log(trades)
    
    print("\n[5/7] CALCULATING STATISTICS...")
    stats_result = calc_stats(trades, total_days)
    
    print(f"""
+-----------------------------------------------------------+
|                    BACKTEST RESULTS                       |
+-----------------------------------------------------------+
|  Trades:         {stats_result['n_trades']:<8}                              |
|  Win Rate:       {stats_result['win_rate']:.1f}%                                   |
|  Profit Factor:  {stats_result['profit_factor']:.2f}                                    |
|  Total Return:   {stats_result['total_return']:.2f}%                                  |
+-----------------------------------------------------------+
|  Sharpe:         {stats_result['sharpe']:.2f}                                    |
|  PSR:            {stats_result['psr']:.3f}                                   |
|  Calmar:         {stats_result['calmar']:.2f}                                    |
|  Max Drawdown:   {stats_result['max_drawdown']:.2f}%                                  |
+-----------------------------------------------------------+
|  VaR (95%):      {stats_result['var_95']:.3f}%                                 |
|  VaR (99%):      {stats_result['var_99']:.3f}%                                 |
|  CVaR (95%):     {stats_result['cvar_95']:.3f}%                                 |
+-----------------------------------------------------------+
|  t-Statistic:    {stats_result['t_stat']:.3f}                                   |
|  p-Value:        {stats_result['p_value']:.4f}                                  |
+-----------------------------------------------------------+
""")
    
    print("[6/7] RUNNING SIMULATIONS...")
    mc = monte_carlo(stats_result['returns'])
    mc_block = block_bootstrap(stats_result['returns'])
    gbm = gbm_sim(stats_result['drift'], stats_result['volatility'], len(trades))
    
    print(f"  MC Bootstrap:   P(Profit)={mc['prob_profit']:.1f}%, P(SR>1)={mc['prob_sharpe_1']:.1f}%")
    print(f"  Block Bootstrap: P(Profit)={mc_block['prob_profit']:.1f}%")
    print(f"  GBM:            E[Final]={gbm['expected_final']:.1f}, P(Profit)={gbm['prob_profit']:.1f}%")
    
    print("\n[7/7] CURRENT SIGNAL CHECK...")
    scanner = SignalScanner(trades)
    current = scanner.scan()
    
    if current.get('has_signal'):
        print(f"  SIGNAL: LONG @ ${current['current_price']:.2f}, Z={current['zscore']:.2f}")
    else:
        print(f"  No signal. Z={current.get('zscore', 0):.2f} (need < {Config.ZSCORE_ENTRY})")
    
    if save_chart:
        print("\n  Generating visualization...")
        fig = create_dashboard(df, trades, stats_result, mc, mc_block, gbm, current)
        path = os.path.join(os.path.expanduser('~'), 'Downloads', 'gold_system_v7.png')
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {path}")
        try:
            plt.show()
        except:
            pass
    
    # Verdict
    print("\n" + "=" * 80)
    print("  VERDICT")
    print("=" * 80)
    
    checks = [
        (stats_result['sharpe'] > 1.0, f"Sharpe > 1.0: {stats_result['sharpe']:.2f}"),
        (stats_result['profit_factor'] > 1.3, f"Profit Factor > 1.3: {stats_result['profit_factor']:.2f}"),
        (mc['prob_profit'] > 80, f"MC P(Profit) > 80%: {mc['prob_profit']:.1f}%"),
        (mc_block['prob_profit'] > 70, f"Block MC P(Profit) > 70%: {mc_block['prob_profit']:.1f}%"),
        (stats_result['max_drawdown'] < 15, f"Max DD < 15%: {stats_result['max_drawdown']:.2f}%"),
    ]
    
    passed = sum(1 for c, _ in checks if c)
    for check, text in checks:
        print(f"  [{'PASS' if check else 'FAIL'}] {text}")
    
    print()
    if passed >= 4:
        print("  *** STRATEGY VALIDATED ***")
    elif passed >= 3:
        print("  ** PROMISING EDGE **")
    else:
        print("  NEEDS MORE VALIDATION")
    
    return {'df': df, 'trades': trades, 'stats': stats_result, 'mc': mc, 'gbm': gbm, 'current': current}


def run_scan():
    """Run single scan"""
    print("\n" + "=" * 80)
    print("  SCAN MODE - Checking for signal...")
    print("=" * 80 + "\n")
    
    scanner = SignalScanner()
    signal = scanner.scan()
    
    if signal.get('error'):
        print(f"  Error: {signal['error']}")
        return signal
    
    print(f"  Time:          {signal['timestamp']}")
    print(f"  Price:         ${signal['current_price']:.2f}")
    print(f"  Z-Score:       {signal['zscore']:.2f}")
    print(f"  Half-Life:     {signal['half_life']:.1f} bars")
    print(f"  Equilibrium:   ${signal['mu_price']:.2f}")
    
    if signal['has_signal']:
        scanner.alert(signal)
    else:
        print(f"\n  No signal. Waiting for Z < {Config.ZSCORE_ENTRY}")
    
    return signal


def run_monitor():
    """Run continuous monitoring"""
    print("\n" + "=" * 80)
    print("  MONITOR MODE - Continuous Signal Detection")
    print(f"  Scanning every {Config.SCAN_INTERVAL_SECONDS} seconds")
    print("  Press Ctrl+C to stop")
    print("=" * 80 + "\n")
    
    # First run backtest to get historical trades
    print("  Loading historical data for context...")
    df = fetch_data(days=365, verbose=False)
    if df is not None:
        signals = generate_signals(df)
        trades = backtest(df, signals)
    else:
        trades = []
    
    scanner = SignalScanner(trades)
    scan_count = 0
    
    while True:
        try:
            scan_count += 1
            signal = scanner.scan()
            
            now = datetime.now().strftime("%H:%M:%S")
            
            if signal.get('error'):
                print(f"  [{now}] Error: {signal['error']}")
            elif signal['has_signal']:
                if scanner.should_alert(signal):
                    scanner.alert(signal)
                else:
                    print(f"  [{now}] Signal active (already alerted)")
            else:
                print(f"  [{now}] Z={signal['zscore']:+.2f} | Price=${signal['current_price']:.2f} | HL={signal['half_life']:.0f} | No signal")
            
            time.sleep(Config.SCAN_INTERVAL_SECONDS)
            
        except KeyboardInterrupt:
            print("\n\n  Monitor stopped.")
            break
        except Exception as e:
            print(f"  Error: {e}")
            time.sleep(60)


def main():
    """Main entry point"""
    print("""
================================================================================
     __  __ _____  _   _ _____   __  __  ____  _   _ _____ _______ ____  _____  
    |  \\/  |_   _| | \\ | |_   _| |  \\/  |/ __ \\| \\ | |_   _|__   __/ __ \\|  __ \\ 
    | \\  / | | | |  \\| | | |   | \\  / | |  | |  \\| | | |    | | | |  | | |__) |
    | |\\/| | | | | . ` | | |   | |\\/| | |  | | . ` | | |    | | | |  | |  _  / 
    | |  | |_| |_| |\\  |_| |_  | |  | | |__| | |\\  |_| |_   | | | |__| | | \\ \\ 
    |_|  |_|_____|_| \\_|_____| |_|  |_|\\____/|_| \\_|_____|  |_|  \\____/|_|  \\_\\

                     XAU/USD MEAN REVERSION SYSTEM v7.1
                          + TRADE LOG FEATURE
================================================================================

  Select Mode:
  
    [1] BACKTEST  - Full analysis with trade log + visualization
    [2] SCAN      - Single signal check
    [3] MONITOR   - Continuous monitoring with alerts
    [4] FULL      - Backtest + Monitor
    [Q] Quit

================================================================================
""")
    
    choice = input("  Enter choice (1-4 or Q): ").strip().upper()
    
    if choice == '1':
        run_backtest()
    elif choice == '2':
        run_scan()
    elif choice == '3':
        run_monitor()
    elif choice == '4':
        result = run_backtest()
        if result:
            print("\n  Starting monitor mode...")
            time.sleep(2)
            run_monitor()
    elif choice == 'Q':
        print("\n  Goodbye.\n")
    else:
        print("\n  Invalid choice.\n")


if __name__ == "__main__":
    main()
