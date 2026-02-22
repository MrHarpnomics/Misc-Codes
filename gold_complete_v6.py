"""
XAU/USD MEAN REVERSION - COMPLETE SYSTEM v6.0
==============================================
Professional-grade trading system with:

BACKTESTING:
- Full historical backtest (no train/test split)
- Proper Sharpe annualization
- No look-ahead bias (locked entry volatility)
- Realistic spread modeling

RISK METRICS:
- Value at Risk (VaR) 95% and 99%
- Conditional VaR (Expected Shortfall)
- Maximum Drawdown
- Calmar Ratio
- Probabilistic Sharpe Ratio (López de Prado)

SIMULATIONS:
- Monte Carlo Bootstrap (10,000 runs)
- Block Bootstrap (preserves clustering)
- GBM Projection Paths

LIVE SIGNALS:
- Current market state analysis
- Signal probability based on historical performance
- Entry/Stop/Target levels
- Confidence scoring

VISUALIZATIONS:
- Complete dashboard with all metrics
- Equity curve with confidence bands
- Return distribution with VaR markers
- Monte Carlo distributions
- Current signal status

Author: Built on López de Prado's HFT research
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
import os
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
class Config:
    # API
    API_KEY = "yKbeqIdjo6Arn4AHlKwL9MocclSV8AXS"
    TICKER = "C:XAUUSD"
    
    # Strategy Parameters (Validated)
    OU_LOOKBACK = 100           # Bars for OU estimation
    ZSCORE_ENTRY = -2.5         # Entry threshold (oversold)
    ZSCORE_PARTIAL_EXIT = -1.0  # Partial profit at z=-1
    ZSCORE_FULL_EXIT = 0.0      # Full exit at mean
    MIN_HALF_LIFE = 3           # Minimum half-life (bars)
    MAX_HALF_LIFE = 40          # Maximum half-life (bars)
    MAX_HOLDING_MULT = 3.0      # Max hold = 3x half-life
    STOP_ZSCORE_MULT = 1.5      # Stop at 1.5x entry z
    
    # Transaction Costs
    SPREAD_COST = 0.30          # Base spread ($/oz)
    
    # Simulation Settings
    MC_SIMULATIONS = 10000
    BLOCK_SIZE = 7
    GBM_PATHS = 500
    
    # VaR Confidence Levels
    VAR_95 = 0.05
    VAR_99 = 0.01


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════════
def fetch_gold_data(days: int = 730, verbose: bool = True) -> pd.DataFrame:
    """Fetch XAU/USD 5-minute data"""
    all_data = []
    chunk_days = 30
    end_date = datetime.now()
    current_end = end_date
    days_fetched = 0
    
    if verbose:
        print(f"Fetching {days} days of {Config.TICKER} data...")
    
    while days_fetched < days:
        chunk_start = current_end - timedelta(days=chunk_days)
        url = f"https://api.polygon.io/v2/aggs/ticker/{Config.TICKER}/range/5/minute/{chunk_start.strftime('%Y-%m-%d')}/{current_end.strftime('%Y-%m-%d')}"
        
        try:
            resp = requests.get(url, params={"apiKey": Config.API_KEY, "limit": 50000, "sort": "asc"}, timeout=30)
            data = resp.json()
            if "results" in data:
                all_data.extend(data["results"])
                if verbose:
                    print(f"  {len(data['results']):,} bars")
        except Exception as e:
            if verbose:
                print(f"  Error: {e}")
        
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
        print(f"Total: {len(df):,} bars ({df['timestamp'].iloc[0].date()} to {df['timestamp'].iloc[-1].date()})")
    
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# ORNSTEIN-UHLENBECK PROCESS
# ═══════════════════════════════════════════════════════════════════════════════
def fit_ou_process(prices: np.ndarray) -> dict:
    """
    Fit Ornstein-Uhlenbeck mean reversion model
    dX = θ(μ - X)dt + σdW
    
    Returns: theta, mu, sigma, half_life, entry_std
    """
    if len(prices) < 20:
        return None
    
    log_p = np.log(prices)
    X, Y = log_p[:-1], log_p[1:]
    n = len(X)
    
    # OLS regression: Y = a + bX
    X_mean, Y_mean = np.mean(X), np.mean(Y)
    cov_xy = np.sum((X - X_mean) * (Y - Y_mean)) / n
    var_x = np.sum((X - X_mean) ** 2) / n
    
    if var_x < 1e-10:
        return None
    
    b = cov_xy / var_x
    a = Y_mean - b * X_mean
    
    # Mean reversion requires 0 < b < 1
    if b <= 0.01 or b >= 0.99:
        return None
    
    # OU parameters
    theta = -np.log(b)           # Mean reversion speed
    mu = a / (1 - b)             # Equilibrium level (log)
    half_life = np.log(2) / theta
    
    # Residual volatility
    residuals = Y - (a + b * X)
    sigma = np.std(residuals)
    
    # Entry std - LOCKED at signal time (no look-ahead)
    entry_std = np.std(log_p)
    
    return {
        'theta': theta,
        'mu': mu,
        'mu_price': np.exp(mu),
        'sigma': sigma,
        'half_life': half_life,
        'entry_std': entry_std,
        'b': b
    }


def calculate_zscore(price: float, mu_log: float, std: float) -> float:
    """Calculate z-score using fixed volatility (no look-ahead)"""
    if std < 1e-10:
        return 0
    return (np.log(price) - mu_log) / std


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATION
# ═══════════════════════════════════════════════════════════════════════════════
def generate_signals(df: pd.DataFrame) -> list:
    """
    Generate LONG-ONLY mean reversion signals
    Entry: Z-score < -2.5 (oversold)
    No regime filter (causes over-filtering)
    """
    signals = []
    prices = df['close'].values
    n = len(prices)
    
    max_hold = int(Config.MAX_HALF_LIFE * Config.MAX_HOLDING_MULT)
    
    for i in range(Config.OU_LOOKBACK + 10, n - max_hold):
        window = prices[i - Config.OU_LOOKBACK:i]
        current_price = prices[i]
        
        # Fit OU process
        ou = fit_ou_process(window)
        if ou is None:
            continue
        
        # Check half-life bounds
        if ou['half_life'] < Config.MIN_HALF_LIFE or ou['half_life'] > Config.MAX_HALF_LIFE:
            continue
        
        # Calculate z-score
        z = calculate_zscore(current_price, ou['mu'], ou['entry_std'])
        
        # LONG signal on extreme oversold
        if z < Config.ZSCORE_ENTRY:
            signals.append({
                'idx': i,
                'timestamp': df.iloc[i]['timestamp'],
                'entry_price': current_price,
                'zscore': z,
                'half_life': ou['half_life'],
                'mu_log': ou['mu'],
                'mu_price': ou['mu_price'],
                'entry_std': ou['entry_std'],
                'theta': ou['theta']
            })
    
    return signals


# ═══════════════════════════════════════════════════════════════════════════════
# BACKTEST ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
def backtest(df: pd.DataFrame, signals: list) -> list:
    """
    Execute backtest with:
    - Partial exit at z = -1.0
    - Full exit at z = 0.0 (mean reversion)
    - Stop loss at z < entry_z * 1.5
    - Time stop at 3x half-life
    """
    trades = []
    prices = df['close'].values
    
    for sig in signals:
        idx = sig['idx']
        entry = sig['entry_price']
        entry_z = sig['zscore']
        mu_log = sig['mu_log']
        half_life = sig['half_life']
        entry_std = sig['entry_std']
        
        max_hold = min(int(Config.MAX_HOLDING_MULT * half_life), 
                       int(Config.MAX_HALF_LIFE * Config.MAX_HOLDING_MULT))
        stop_z = entry_z * Config.STOP_ZSCORE_MULT
        
        exit_price = None
        exit_reason = None
        bars_held = 0
        partial_taken = False
        partial_pnl = 0
        max_favorable = 0
        max_adverse = 0
        
        for j in range(1, max_hold + 1):
            if idx + j >= len(df):
                break
            
            current_price = prices[idx + j]
            bars_held = j
            
            # Track excursions
            unrealized = (current_price - entry) / entry * 100
            max_favorable = max(max_favorable, unrealized)
            max_adverse = min(max_adverse, unrealized)
            
            # Z-score with LOCKED volatility
            current_z = calculate_zscore(current_price, mu_log, entry_std)
            
            # Stop loss
            if current_z < stop_z:
                exit_price = current_price
                exit_reason = "stop_loss"
                break
            
            # Partial exit
            if not partial_taken and current_z >= Config.ZSCORE_PARTIAL_EXIT:
                partial_pnl = (current_price - entry) * 0.5
                partial_taken = True
            
            # Full exit (mean reversion achieved)
            if current_z >= Config.ZSCORE_FULL_EXIT:
                exit_price = current_price
                exit_reason = "mean_reversion"
                break
        
        # Timeout
        if exit_price is None and idx + bars_held < len(df):
            exit_price = prices[idx + bars_held]
            exit_reason = "timeout"
        
        if exit_price is None:
            continue
        
        # P&L
        if partial_taken:
            remaining_pnl = (exit_price - entry) * 0.5
            total_pnl = partial_pnl + remaining_pnl - Config.SPREAD_COST
        else:
            total_pnl = (exit_price - entry) - Config.SPREAD_COST
        
        pnl_pct = (total_pnl / entry) * 100
        
        trades.append({
            'timestamp': sig['timestamp'],
            'idx': idx,
            'entry': entry,
            'exit': exit_price,
            'pnl_points': total_pnl,
            'pnl_pct': pnl_pct,
            'exit_reason': exit_reason,
            'bars_held': bars_held,
            'half_life': half_life,
            'entry_zscore': sig['zscore'],
            'partial_taken': partial_taken,
            'max_favorable_pct': max_favorable,
            'max_adverse_pct': max_adverse
        })
    
    return trades


# ═══════════════════════════════════════════════════════════════════════════════
# STATISTICS & RISK METRICS
# ═══════════════════════════════════════════════════════════════════════════════
def calculate_statistics(trades: list, total_days: int) -> dict:
    """
    Calculate comprehensive statistics including:
    - Basic metrics (WR, PF, Expectancy)
    - Risk metrics (VaR, CVaR, Max DD, Calmar)
    - Statistical tests (t-stat, PSR)
    """
    if not trades or len(trades) < 2:
        return None
    
    returns = np.array([t['pnl_pct'] for t in trades])
    n = len(returns)
    
    # Basic metrics
    winners = returns[returns > 0]
    losers = returns[returns <= 0]
    
    win_rate = len(winners) / n * 100
    avg_win = np.mean(winners) if len(winners) > 0 else 0
    avg_loss = abs(np.mean(losers)) if len(losers) > 0 else 0
    
    gross_profit = np.sum(winners) if len(winners) > 0 else 0
    gross_loss = abs(np.sum(losers)) if len(losers) > 0 else 1
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    
    expectancy = np.mean(returns)
    total_return = np.sum(returns)
    
    # Sharpe Ratio (properly annualized)
    years = total_days / 365.0
    trades_per_year = n / years if years > 0 else n
    
    if np.std(returns) > 0:
        sharpe = (np.mean(returns) / np.std(returns)) * np.sqrt(trades_per_year)
    else:
        sharpe = 0
    
    # Probabilistic Sharpe Ratio (López de Prado)
    if n > 4 and np.std(returns) > 0:
        skew = stats.skew(returns)
        kurt = stats.kurtosis(returns)
        sr = np.mean(returns) / np.std(returns)
        psr_denom = np.sqrt((1 + 0.5 * sr**2 - skew * sr + (kurt - 3) / 4 * sr**2) / n)
        psr = stats.norm.cdf(sr / psr_denom) if psr_denom > 0 else 0.5
    else:
        psr = 0.5
        skew = 0
        kurt = 3
    
    # Value at Risk (VaR)
    var_95 = np.percentile(returns, 5)   # 95% VaR (5th percentile)
    var_99 = np.percentile(returns, 1)   # 99% VaR (1st percentile)
    
    # Conditional VaR (Expected Shortfall)
    cvar_95 = np.mean(returns[returns <= var_95]) if np.any(returns <= var_95) else var_95
    cvar_99 = np.mean(returns[returns <= var_99]) if np.any(returns <= var_99) else var_99
    
    # Maximum Drawdown
    equity = np.cumsum(returns)
    running_max = np.maximum.accumulate(equity)
    drawdowns = running_max - equity
    max_dd = np.max(drawdowns)
    
    # Calmar Ratio
    calmar = total_return / max_dd if max_dd > 0 else np.inf
    
    # T-test
    t_stat, p_value = stats.ttest_1samp(returns, 0)
    
    # Exit reasons
    exit_reasons = {}
    for t in trades:
        r = t['exit_reason']
        exit_reasons[r] = exit_reasons.get(r, 0) + 1
    
    # Drift and Volatility (per trade)
    drift = np.mean(returns)
    volatility = np.std(returns)
    
    return {
        # Basic
        'n_trades': n,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'expectancy': expectancy,
        'total_return': total_return,
        
        # Sharpe & PSR
        'sharpe': sharpe,
        'trades_per_year': trades_per_year,
        'psr': psr,
        'skewness': skew,
        'kurtosis': kurt,
        
        # Risk Metrics
        'var_95': var_95,
        'var_99': var_99,
        'cvar_95': cvar_95,
        'cvar_99': cvar_99,
        'max_drawdown': max_dd,
        'calmar': calmar,
        
        # Statistical
        't_stat': t_stat,
        'p_value': p_value,
        
        # Distribution
        'drift': drift,
        'volatility': volatility,
        
        # Details
        'exit_reasons': exit_reasons,
        'returns': returns
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MONTE CARLO SIMULATIONS
# ═══════════════════════════════════════════════════════════════════════════════
def monte_carlo_bootstrap(returns: np.ndarray, n_sim: int = Config.MC_SIMULATIONS) -> dict:
    """Standard bootstrap (iid sampling)"""
    n = len(returns)
    
    final_equity = []
    max_dd = []
    sharpes = []
    
    for _ in range(n_sim):
        sampled = np.random.choice(returns, size=n, replace=True)
        
        equity = np.cumsum(sampled)
        final_equity.append(equity[-1])
        
        rm = np.maximum.accumulate(equity)
        max_dd.append(np.max(rm - equity))
        
        if np.std(sampled) > 0:
            sharpes.append(np.mean(sampled) / np.std(sampled) * np.sqrt(n))
    
    return {
        'type': 'iid_bootstrap',
        'final_equity': final_equity,
        'max_dd': max_dd,
        'sharpes': sharpes,
        'equity_5': np.percentile(final_equity, 5),
        'equity_50': np.percentile(final_equity, 50),
        'equity_95': np.percentile(final_equity, 95),
        'dd_95': np.percentile(max_dd, 95),
        'sharpe_5': np.percentile(sharpes, 5),
        'sharpe_50': np.percentile(sharpes, 50),
        'sharpe_95': np.percentile(sharpes, 95),
        'prob_profit': np.mean([e > 0 for e in final_equity]) * 100,
        'prob_sharpe_1': np.mean([s > 1 for s in sharpes]) * 100,
        'prob_sharpe_2': np.mean([s > 2 for s in sharpes]) * 100
    }


def block_bootstrap(returns: np.ndarray, n_sim: int = Config.MC_SIMULATIONS, 
                    block_size: int = Config.BLOCK_SIZE) -> dict:
    """Block bootstrap (preserves autocorrelation)"""
    n = len(returns)
    n_blocks = max(1, n // block_size)
    
    final_equity = []
    max_dd = []
    sharpes = []
    
    for _ in range(n_sim):
        sampled = []
        for _ in range(n_blocks):
            start = np.random.randint(0, max(1, n - block_size + 1))
            sampled.extend(returns[start:start + block_size])
        
        sampled = np.array(sampled[:n])
        
        equity = np.cumsum(sampled)
        final_equity.append(equity[-1])
        
        rm = np.maximum.accumulate(equity)
        max_dd.append(np.max(rm - equity))
        
        if np.std(sampled) > 0:
            sharpes.append(np.mean(sampled) / np.std(sampled) * np.sqrt(n))
    
    return {
        'type': 'block_bootstrap',
        'block_size': block_size,
        'final_equity': final_equity,
        'max_dd': max_dd,
        'sharpes': sharpes,
        'equity_5': np.percentile(final_equity, 5),
        'equity_50': np.percentile(final_equity, 50),
        'equity_95': np.percentile(final_equity, 95),
        'dd_95': np.percentile(max_dd, 95),
        'sharpe_5': np.percentile(sharpes, 5),
        'sharpe_50': np.percentile(sharpes, 50),
        'sharpe_95': np.percentile(sharpes, 95),
        'prob_profit': np.mean([e > 0 for e in final_equity]) * 100,
        'prob_sharpe_1': np.mean([s > 1 for s in sharpes]) * 100,
        'prob_sharpe_2': np.mean([s > 2 for s in sharpes]) * 100
    }


def gbm_simulation(drift: float, volatility: float, n_trades: int, 
                   n_paths: int = Config.GBM_PATHS) -> dict:
    """
    Geometric Brownian Motion simulation
    Projects future equity paths based on observed drift and volatility
    """
    dt = 1  # 1 trade = 1 step
    
    paths = np.zeros((n_paths, n_trades + 1))
    paths[:, 0] = 100  # Start at 100
    
    for i in range(n_paths):
        for t in range(1, n_trades + 1):
            z = np.random.standard_normal()
            # Convert pct returns to decimal for GBM
            mu = drift / 100
            sigma = volatility / 100
            paths[i, t] = paths[i, t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
    
    final = paths[:, -1]
    
    return {
        'paths': paths,
        'drift': drift,
        'volatility': volatility,
        'final_5': np.percentile(final, 5),
        'final_50': np.percentile(final, 50),
        'final_95': np.percentile(final, 95),
        'prob_profit': np.mean(final > 100) * 100,
        'expected_final': np.mean(final)
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE SIGNAL DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
def analyze_current_market(df: pd.DataFrame, historical_stats: dict) -> dict:
    """
    Analyze current market state and generate signal probability
    """
    prices = df['close'].values
    current_price = prices[-1]
    current_time = df.iloc[-1]['timestamp']
    
    # Fit OU on recent data
    window = prices[-Config.OU_LOOKBACK:]
    ou = fit_ou_process(window)
    
    if ou is None:
        return {
            'has_signal': False,
            'reason': 'OU fit failed',
            'current_price': current_price,
            'timestamp': current_time
        }
    
    # Current z-score
    z = calculate_zscore(current_price, ou['mu'], ou['entry_std'])
    
    # Calculate levels
    entry_price = current_price
    stop_price = np.exp(ou['mu'] + z * Config.STOP_ZSCORE_MULT * ou['entry_std'])
    target_price = ou['mu_price']
    
    # Risk/Reward
    risk = abs(entry_price - stop_price)
    reward = abs(target_price - entry_price)
    rr_ratio = reward / risk if risk > 0 else 0
    
    # Signal probability based on historical z-score performance
    if historical_stats:
        # Win rate at similar z-scores (within 0.5)
        similar_z_trades = [t for t in historical_stats.get('trades', []) 
                           if z - 0.5 <= t.get('entry_zscore', 0) <= z + 0.5]
        if similar_z_trades:
            similar_wr = len([t for t in similar_z_trades if t['pnl_pct'] > 0]) / len(similar_z_trades) * 100
        else:
            similar_wr = historical_stats.get('win_rate', 50)
    else:
        similar_wr = 50
    
    # Check for signal
    has_signal = (z < Config.ZSCORE_ENTRY and 
                  Config.MIN_HALF_LIFE <= ou['half_life'] <= Config.MAX_HALF_LIFE)
    
    # Confidence score (0-100)
    confidence = 0
    if has_signal:
        # More oversold = higher confidence
        z_factor = min(abs(z) / 4, 1) * 30
        # Good half-life = higher confidence
        hl_factor = 20 if 5 <= ou['half_life'] <= 20 else 10
        # Historical WR factor
        wr_factor = (similar_wr - 50) * 1  # +/- 50 points
        confidence = 50 + z_factor + hl_factor + wr_factor
        confidence = max(0, min(100, confidence))
    
    return {
        'has_signal': has_signal,
        'signal_type': 'LONG' if has_signal else None,
        'timestamp': current_time,
        'current_price': current_price,
        'zscore': z,
        'half_life': ou['half_life'],
        'mu_price': ou['mu_price'],
        'theta': ou['theta'],
        'entry_price': entry_price,
        'stop_price': stop_price,
        'target_price': target_price,
        'risk_reward': rr_ratio,
        'confidence': confidence,
        'historical_wr_similar_z': similar_wr,
        'expected_bars': int(ou['half_life'] * 2),
        'expected_minutes': int(ou['half_life'] * 2 * 5)
    }


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════
def create_dashboard(df: pd.DataFrame, trades: list, stats: dict, 
                     mc_iid: dict, mc_block: dict, gbm: dict, 
                     current_signal: dict) -> plt.Figure:
    """Create comprehensive visualization dashboard"""
    
    fig = plt.figure(figsize=(24, 18))
    fig.patch.set_facecolor('white')
    
    # Title
    fig.suptitle('XAU/USD Mean Reversion Strategy - Complete Analysis', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    gs = GridSpec(5, 4, figure=fig, hspace=0.35, wspace=0.25,
                  height_ratios=[1.2, 1, 1, 1, 0.8])
    
    returns = stats['returns']
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 1: Price Chart & Summary
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Price chart with entries
    ax1 = fig.add_subplot(gs[0, :3])
    prices = df['close'].values
    timestamps = df['timestamp'].values
    
    ax1.plot(timestamps, prices, 'steelblue', linewidth=0.8, alpha=0.8, label='Gold Price')
    
    # Mark entries
    entry_idx = [t['idx'] for t in trades]
    entry_colors = ['green' if t['pnl_pct'] > 0 else 'red' for t in trades]
    ax1.scatter([timestamps[i] for i in entry_idx], [prices[i] for i in entry_idx],
               c=entry_colors, s=25, alpha=0.7, zorder=5)
    
    # Current price line
    ax1.axhline(y=prices[-1], color='orange', linestyle='--', alpha=0.7, 
                label=f'Current: ${prices[-1]:.2f}')
    
    ax1.set_title('Gold Price with Trade Entries (Green=Win, Red=Loss)', fontsize=12)
    ax1.set_ylabel('Price ($)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Summary stats box
    ax_summary = fig.add_subplot(gs[0, 3])
    ax_summary.axis('off')
    
    sig_marker = "★" if stats['p_value'] < 0.05 else "○"
    
    summary_text = f"""
══════════════════════════════
   PERFORMANCE SUMMARY
══════════════════════════════

Trades:        {stats['n_trades']}
Win Rate:      {stats['win_rate']:.1f}%
Profit Factor: {stats['profit_factor']:.2f}
Total Return:  {stats['total_return']:.2f}%

══════════════════════════════
   RISK-ADJUSTED METRICS
══════════════════════════════

Sharpe Ratio:  {stats['sharpe']:.2f}
PSR:           {stats['psr']:.3f}
Calmar Ratio:  {stats['calmar']:.2f}
Max Drawdown:  {stats['max_drawdown']:.2f}%

══════════════════════════════
   VALUE AT RISK
══════════════════════════════

VaR (95%):     {stats['var_95']:.3f}%
VaR (99%):     {stats['var_99']:.3f}%
CVaR (95%):    {stats['cvar_95']:.3f}%

══════════════════════════════
   STATISTICAL TEST
══════════════════════════════

t-Statistic:   {stats['t_stat']:.3f}
p-Value:       {stats['p_value']:.4f}  {sig_marker}

══════════════════════════════
   DISTRIBUTION
══════════════════════════════

Drift (μ):     {stats['drift']:.4f}%
Volatility:    {stats['volatility']:.4f}%
Skewness:      {stats['skewness']:.2f}
Kurtosis:      {stats['kurtosis']:.2f}
"""
    ax_summary.text(0.02, 0.98, summary_text, transform=ax_summary.transAxes, 
                    fontsize=9, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='#E8F4FD', alpha=0.9))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 2: Equity Curve & Return Distribution
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Equity curve with confidence bands
    ax2 = fig.add_subplot(gs[1, :2])
    
    equity = np.cumsum(returns)
    ax2.plot(range(len(equity)), equity, 'green', linewidth=2, label='Actual Equity')
    ax2.fill_between(range(len(equity)), equity, alpha=0.3, color='green')
    
    # Add MC confidence bands
    ax2.axhline(y=mc_iid['equity_5'], color='red', linestyle='--', alpha=0.5, 
                label=f'MC 5th: {mc_iid["equity_5"]:.1f}%')
    ax2.axhline(y=mc_iid['equity_95'], color='blue', linestyle='--', alpha=0.5,
                label=f'MC 95th: {mc_iid["equity_95"]:.1f}%')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    ax2.set_title('Equity Curve with Monte Carlo Confidence Bands', fontsize=12)
    ax2.set_xlabel('Trade #')
    ax2.set_ylabel('Cumulative Return (%)')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # Return distribution with VaR
    ax3 = fig.add_subplot(gs[1, 2:])
    
    ax3.hist(returns, bins=50, density=True, alpha=0.7, color='steelblue', 
             edgecolor='black', label='Returns')
    
    # Fit normal
    x_range = np.linspace(min(returns), max(returns), 100)
    from scipy.stats import norm as normal_dist
    ax3.plot(x_range, normal_dist.pdf(x_range, stats['drift'], stats['volatility']),
             'r-', linewidth=2, label='Normal Fit')
    
    # VaR lines
    ax3.axvline(x=stats['var_95'], color='orange', linestyle='--', linewidth=2,
                label=f'VaR 95%: {stats["var_95"]:.2f}%')
    ax3.axvline(x=stats['var_99'], color='red', linestyle='--', linewidth=2,
                label=f'VaR 99%: {stats["var_99"]:.2f}%')
    ax3.axvline(x=0, color='black', linestyle='-', alpha=0.5)
    ax3.axvline(x=stats['drift'], color='green', linestyle='-', linewidth=2,
                label=f'Mean: {stats["drift"]:.3f}%')
    
    ax3.set_title('Return Distribution with VaR', fontsize=12)
    ax3.set_xlabel('Return (%)')
    ax3.set_ylabel('Density')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 3: Monte Carlo Results
    # ═══════════════════════════════════════════════════════════════════════════
    
    # MC IID - Final Equity
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.hist(mc_iid['final_equity'], bins=80, density=True, alpha=0.7, 
             color='purple', edgecolor='black')
    ax4.axvline(x=mc_iid['equity_50'], color='green', linewidth=2, 
                label=f'Median: {mc_iid["equity_50"]:.1f}%')
    ax4.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax4.set_title(f'MC Bootstrap: Equity\nP(Profit)={mc_iid["prob_profit"]:.0f}%', fontsize=10)
    ax4.set_xlabel('Final Equity (%)')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # MC IID - Sharpe
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.hist(mc_iid['sharpes'], bins=80, density=True, alpha=0.7, 
             color='teal', edgecolor='black')
    ax5.axvline(x=1, color='orange', linestyle='--', label='SR=1')
    ax5.axvline(x=2, color='red', linestyle='--', label='SR=2')
    ax5.axvline(x=mc_iid['sharpe_50'], color='green', linewidth=2,
                label=f'Median: {mc_iid["sharpe_50"]:.2f}')
    ax5.set_title(f'MC Bootstrap: Sharpe\nP(SR>1)={mc_iid["prob_sharpe_1"]:.0f}%', fontsize=10)
    ax5.set_xlabel('Sharpe Ratio')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)
    
    # Block Bootstrap - Final Equity
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.hist(mc_block['final_equity'], bins=80, density=True, alpha=0.7,
             color='darkviolet', edgecolor='black')
    ax6.axvline(x=mc_block['equity_50'], color='green', linewidth=2,
                label=f'Median: {mc_block["equity_50"]:.1f}%')
    ax6.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax6.set_title(f'Block Bootstrap (b={mc_block["block_size"]})\nP(Profit)={mc_block["prob_profit"]:.0f}%', fontsize=10)
    ax6.set_xlabel('Final Equity (%)')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)
    
    # GBM Paths
    ax7 = fig.add_subplot(gs[2, 3])
    paths = gbm['paths']
    n_show = min(100, len(paths))
    for i in range(n_show):
        ax7.plot(paths[i], alpha=0.1, color='blue', linewidth=0.5)
    
    p5 = np.percentile(paths, 5, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    
    ax7.plot(p50, 'g-', linewidth=2, label='Median')
    ax7.fill_between(range(len(p5)), p5, p95, alpha=0.2, color='green')
    ax7.axhline(y=100, color='black', linestyle='--', alpha=0.5)
    ax7.set_title(f'GBM Projection ({Config.GBM_PATHS} paths)\nμ={gbm["drift"]:.3f}%, σ={gbm["volatility"]:.3f}%', fontsize=10)
    ax7.set_xlabel('Trade #')
    ax7.set_ylabel('Portfolio Value')
    ax7.legend(fontsize=8)
    ax7.grid(True, alpha=0.3)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 4: Trade Analysis
    # ═══════════════════════════════════════════════════════════════════════════
    
    # Win rate by Z-score
    ax8 = fig.add_subplot(gs[3, 0])
    z_bins = [(-8, -4), (-4, -3.5), (-3.5, -3), (-3, -2.75), (-2.75, -2.5)]
    z_labels, z_wrs, z_counts = [], [], []
    
    for z_min, z_max in z_bins:
        bin_trades = [t for t in trades if z_min <= t['entry_zscore'] < z_max]
        if bin_trades:
            wr = len([t for t in bin_trades if t['pnl_pct'] > 0]) / len(bin_trades) * 100
            z_labels.append(f'{z_max}')
            z_wrs.append(wr)
            z_counts.append(len(bin_trades))
    
    if z_labels:
        bars = ax8.bar(z_labels, z_wrs, color='steelblue', edgecolor='black')
        ax8.axhline(y=50, color='red', linestyle='--', alpha=0.5)
        for bar, count in zip(bars, z_counts):
            ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'n={count}', ha='center', fontsize=8)
    ax8.set_title('Win Rate by Z-Score', fontsize=10)
    ax8.set_xlabel('Z-Score')
    ax8.set_ylabel('Win Rate (%)')
    ax8.set_ylim(0, 100)
    ax8.grid(True, alpha=0.3)
    
    # Exit reasons
    ax9 = fig.add_subplot(gs[3, 1])
    exit_reasons = stats['exit_reasons']
    colors_map = {'mean_reversion': '#2ecc71', 'timeout': '#f1c40f', 'stop_loss': '#e74c3c'}
    
    labels = list(exit_reasons.keys())
    sizes = list(exit_reasons.values())
    colors = [colors_map.get(l, 'gray') for l in labels]
    
    wedges, texts, autotexts = ax9.pie(sizes, labels=labels, autopct='%1.1f%%', 
                                        colors=colors, startangle=90)
    ax9.set_title('Exit Reasons', fontsize=10)
    
    # Drawdown chart
    ax10 = fig.add_subplot(gs[3, 2:])
    
    equity = np.cumsum(returns)
    running_max = np.maximum.accumulate(equity)
    drawdown = running_max - equity
    
    ax10.fill_between(range(len(drawdown)), 0, -drawdown, color='red', alpha=0.5)
    ax10.plot(range(len(drawdown)), -drawdown, 'r-', linewidth=1)
    ax10.axhline(y=-stats['max_drawdown'], color='darkred', linestyle='--',
                 label=f'Max DD: {stats["max_drawdown"]:.2f}%')
    ax10.set_title('Drawdown', fontsize=10)
    ax10.set_xlabel('Trade #')
    ax10.set_ylabel('Drawdown (%)')
    ax10.legend()
    ax10.grid(True, alpha=0.3)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # ROW 5: Current Signal Status
    # ═══════════════════════════════════════════════════════════════════════════
    
    ax11 = fig.add_subplot(gs[4, :])
    ax11.axis('off')
    
    if current_signal['has_signal']:
        signal_color = '#2ecc71'
        signal_text = f"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
║  🔔 ACTIVE SIGNAL: LONG                                                                                                                          ║
╠══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣
║  Time: {current_signal['timestamp']}                                                                                                             ║
║  Current Price: ${current_signal['current_price']:.2f}  |  Z-Score: {current_signal['zscore']:.2f}  |  Half-Life: {current_signal['half_life']:.1f} bars         ║
║                                                                                                                                                  ║
║  ENTRY: ${current_signal['entry_price']:.2f}  |  STOP: ${current_signal['stop_price']:.2f}  |  TARGET: ${current_signal['target_price']:.2f}  |  R:R = {current_signal['risk_reward']:.2f}                                 ║
║                                                                                                                                                  ║
║  Confidence: {current_signal['confidence']:.0f}%  |  Historical WR at similar Z: {current_signal['historical_wr_similar_z']:.1f}%  |  Expected Hold: {current_signal['expected_minutes']} min                          ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
"""
    else:
        signal_color = '#95a5a6'
        signal_text = f"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
║  ⏳ NO ACTIVE SIGNAL                                                                                                                             ║
╠══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣
║  Time: {current_signal['timestamp']}                                                                                                             ║
║  Current Price: ${current_signal['current_price']:.2f}  |  Z-Score: {current_signal.get('zscore', 0):.2f}  |  Waiting for Z < {Config.ZSCORE_ENTRY}                               ║
║                                                                                                                                                  ║
║  Equilibrium (μ): ${current_signal.get('mu_price', 0):.2f}  |  Half-Life: {current_signal.get('half_life', 0):.1f} bars                                                          ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
"""
    
    ax11.text(0.5, 0.5, signal_text, transform=ax11.transAxes, fontsize=10,
              verticalalignment='center', horizontalalignment='center',
              fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor=signal_color, alpha=0.3))
    
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════════
def run_complete_analysis():
    """Run complete analysis pipeline"""
    
    print("═" * 80)
    print("  XAU/USD MEAN REVERSION - COMPLETE SYSTEM v6.0")
    print("═" * 80)
    print()
    
    # ─────────────────────────────────────────────────────────────────────────
    # DATA
    # ─────────────────────────────────────────────────────────────────────────
    print("[1/7] FETCHING DATA...")
    df = fetch_gold_data(days=730)
    
    if df is None or len(df) < 5000:
        print("ERROR: Insufficient data")
        return
    
    total_days = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]).days
    print(f"      Sample period: {total_days} days ({total_days/365:.2f} years)")
    print()
    
    # ─────────────────────────────────────────────────────────────────────────
    # SIGNALS
    # ─────────────────────────────────────────────────────────────────────────
    print("[2/7] GENERATING SIGNALS...")
    signals = generate_signals(df)
    print(f"      Found {len(signals)} signals")
    print()
    
    # ─────────────────────────────────────────────────────────────────────────
    # BACKTEST
    # ─────────────────────────────────────────────────────────────────────────
    print("[3/7] RUNNING BACKTEST...")
    trades = backtest(df, signals)
    print(f"      Executed {len(trades)} trades")
    print()
    
    if len(trades) < 10:
        print("ERROR: Not enough trades for analysis")
        return
    
    # ─────────────────────────────────────────────────────────────────────────
    # STATISTICS
    # ─────────────────────────────────────────────────────────────────────────
    print("[4/7] CALCULATING STATISTICS...")
    stats = calculate_statistics(trades, total_days)
    
    print()
    print("┌─────────────────────────────────────────────────────────────────┐")
    print("│                    BACKTEST RESULTS                             │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Trades:         {stats['n_trades']:<10}                              │")
    print(f"│  Win Rate:       {stats['win_rate']:.1f}%                                       │")
    print(f"│  Profit Factor:  {stats['profit_factor']:.2f}                                        │")
    print(f"│  Expectancy:     {stats['expectancy']:.4f}%                                    │")
    print(f"│  Total Return:   {stats['total_return']:.2f}%                                      │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Sharpe Ratio:   {stats['sharpe']:.2f}                                        │")
    print(f"│  PSR:            {stats['psr']:.3f}                                       │")
    print(f"│  Calmar Ratio:   {stats['calmar']:.2f}                                        │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  VaR (95%):      {stats['var_95']:.3f}%                                     │")
    print(f"│  VaR (99%):      {stats['var_99']:.3f}%                                     │")
    print(f"│  CVaR (95%):     {stats['cvar_95']:.3f}%                                     │")
    print(f"│  Max Drawdown:   {stats['max_drawdown']:.2f}%                                      │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  t-Statistic:    {stats['t_stat']:.3f}                                       │")
    print(f"│  p-Value:        {stats['p_value']:.4f}                                      │")
    sig = "✓ Significant" if stats['p_value'] < 0.05 else "○ Not Significant"
    print(f"│  Status:         {sig:<20}                       │")
    print("└─────────────────────────────────────────────────────────────────┘")
    print()
    
    # ─────────────────────────────────────────────────────────────────────────
    # MONTE CARLO
    # ─────────────────────────────────────────────────────────────────────────
    print("[5/7] RUNNING MONTE CARLO SIMULATIONS...")
    returns = stats['returns']
    
    mc_iid = monte_carlo_bootstrap(returns)
    mc_block = block_bootstrap(returns)
    
    print(f"      IID Bootstrap:   P(Profit)={mc_iid['prob_profit']:.1f}%, P(SR>1)={mc_iid['prob_sharpe_1']:.1f}%")
    print(f"      Block Bootstrap: P(Profit)={mc_block['prob_profit']:.1f}%, P(SR>1)={mc_block['prob_sharpe_1']:.1f}%")
    print()
    
    # ─────────────────────────────────────────────────────────────────────────
    # GBM
    # ─────────────────────────────────────────────────────────────────────────
    print("[6/7] RUNNING GBM SIMULATION...")
    gbm = gbm_simulation(stats['drift'], stats['volatility'], len(trades))
    print(f"      Expected Final: {gbm['expected_final']:.1f}, P(Profit)={gbm['prob_profit']:.1f}%")
    print()
    
    # ─────────────────────────────────────────────────────────────────────────
    # CURRENT SIGNAL
    # ─────────────────────────────────────────────────────────────────────────
    print("[7/7] ANALYZING CURRENT MARKET...")
    
    # Add trades to stats for historical reference
    stats_with_trades = {**stats, 'trades': trades}
    current = analyze_current_market(df, stats_with_trades)
    
    if current['has_signal']:
        print(f"      🔔 SIGNAL: LONG at ${current['current_price']:.2f}")
        print(f"         Z-Score: {current['zscore']:.2f}, Confidence: {current['confidence']:.0f}%")
        print(f"         Stop: ${current['stop_price']:.2f}, Target: ${current['mu_price']:.2f}")
    else:
        print(f"      ⏳ No signal. Z-Score: {current.get('zscore', 0):.2f} (need < {Config.ZSCORE_ENTRY})")
    print()
    
    # ─────────────────────────────────────────────────────────────────────────
    # VISUALIZATION
    # ─────────────────────────────────────────────────────────────────────────
    print("═" * 80)
    print("  GENERATING VISUALIZATION...")
    print("═" * 80)
    
    fig = create_dashboard(df, trades, stats, mc_iid, mc_block, gbm, current)
    
    output_path = os.path.join(os.path.expanduser('~'), 'Downloads', 'gold_complete_v6.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {output_path}")
    
    try:
        plt.show()
    except:
        pass
    
    # ─────────────────────────────────────────────────────────────────────────
    # FINAL VERDICT
    # ─────────────────────────────────────────────────────────────────────────
    print()
    print("═" * 80)
    print("  FINAL VERDICT")
    print("═" * 80)
    
    checks = [
        (stats['sharpe'] > 1.0, f"Sharpe > 1.0: {stats['sharpe']:.2f}"),
        (stats['win_rate'] > 55, f"Win Rate > 55%: {stats['win_rate']:.1f}%"),
        (stats['profit_factor'] > 1.3, f"Profit Factor > 1.3: {stats['profit_factor']:.2f}"),
        (mc_iid['prob_profit'] > 80, f"MC P(Profit) > 80%: {mc_iid['prob_profit']:.1f}%"),
        (mc_block['prob_profit'] > 70, f"Block MC P(Profit) > 70%: {mc_block['prob_profit']:.1f}%"),
        (stats['max_drawdown'] < 20, f"Max DD < 20%: {stats['max_drawdown']:.2f}%"),
    ]
    
    passed = sum(1 for c, _ in checks if c)
    
    for check, text in checks:
        mark = "✓" if check else "✗"
        print(f"  [{mark}] {text}")
    
    print()
    if passed >= 5:
        print("  ★★★ STRATEGY VALIDATED ★★★")
        print("  Ready for paper trading with 0.25% risk per trade")
    elif passed >= 4:
        print("  ★★ PROMISING EDGE ★★")
        print("  Monitor in paper trading before committing capital")
    elif passed >= 3:
        print("  ★ POTENTIAL EDGE ★")
        print("  Needs more validation, consider longer test period")
    else:
        print("  ⚠ INSUFFICIENT EDGE")
        print("  Strategy does not meet deployment criteria")
    
    print()
    print("═" * 80)
    
    return {
        'df': df,
        'trades': trades,
        'stats': stats,
        'mc_iid': mc_iid,
        'mc_block': mc_block,
        'gbm': gbm,
        'current_signal': current
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    results = run_complete_analysis()