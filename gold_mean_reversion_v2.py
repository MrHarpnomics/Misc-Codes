"""
XAU/USD MEAN REVERSION STRATEGY v3.0 - COMPLETE
================================================
Combines all learnings:
- Long-only mean reversion (67.8% WR, Sharpe 2.4)
- Out-of-sample validation (train/test split)
- Monte Carlo bootstrap simulation
- GBM (Geometric Brownian Motion) comparison
- Full visualizations
- Probabilistic Sharpe Ratio (López de Prado)

Target: Sharpe > 2.0, p-value < 0.05
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# ============== CONFIG ==============
API_KEY = "yKbeqIdjo6Arn4AHlKwL9MocclSV8AXS"
TICKER = "C:XAUUSD"
SPREAD_COST = 0.30  # $/oz

# Strategy parameters (optimized from v2.2)
OU_LOOKBACK = 100
ZSCORE_ENTRY = -2.5  # Best balance of trades vs quality
ZSCORE_PARTIAL_EXIT = -1.0
ZSCORE_FULL_EXIT = 0.0
MIN_HALF_LIFE = 3
MAX_HALF_LIFE = 40
MAX_HOLDING_MULT = 3.0
STOP_ZSCORE_MULT = 1.5

# Validation settings
TRAIN_RATIO = 0.6  # 60% train, 40% test
MC_SIMULATIONS = 10000
GBM_PATHS = 1000


# ============== DATA FETCH ==============
def fetch_gold_data(days=730):
    """Fetch gold data in chunks"""
    all_data = []
    chunk_days = 30
    end_date = datetime.now()
    current_end = end_date
    days_fetched = 0
    
    print(f"Fetching {days} days of {TICKER} 5M data...")
    
    while days_fetched < days:
        chunk_start = current_end - timedelta(days=chunk_days)
        url = f"https://api.polygon.io/v2/aggs/ticker/{TICKER}/range/5/minute/{chunk_start.strftime('%Y-%m-%d')}/{current_end.strftime('%Y-%m-%d')}"
        
        try:
            resp = requests.get(url, params={"apiKey": API_KEY, "limit": 50000, "sort": "asc"}, timeout=30)
            data = resp.json()
            if "results" in data:
                all_data.extend(data["results"])
                print(f"  Chunk: {len(data['results'])} bars")
        except Exception as e:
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
    
    print(f"Total: {len(df)} bars from {df['timestamp'].iloc[0].date()} to {df['timestamp'].iloc[-1].date()}")
    return df


# ============== CORE FUNCTIONS ==============
def fit_ou_process(prices):
    """Fit Ornstein-Uhlenbeck process"""
    prices = np.array(prices, dtype=float)
    log_p = np.log(prices)
    
    X = log_p[:-1]
    Y = log_p[1:]
    n = len(X)
    
    if n < 10:
        return None
    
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
    
    return {
        'theta': theta,
        'mu': mu,
        'mu_price': np.exp(mu),
        'half_life': half_life,
        'b': b
    }


def calculate_zscore(price, mu_log, prices_window):
    """Calculate z-score relative to OU equilibrium"""
    log_price = np.log(price)
    rolling_std = np.std(np.log(prices_window))
    if rolling_std < 1e-10:
        return 0
    return (log_price - mu_log) / rolling_std


def generate_signals(df, start_idx=0, end_idx=None):
    """Generate LONG-ONLY signals"""
    if end_idx is None:
        end_idx = len(df)
    
    signals = []
    prices = df['close'].values
    
    max_hold = int(MAX_HALF_LIFE * MAX_HOLDING_MULT)
    min_idx = max(start_idx, OU_LOOKBACK + 10)
    max_idx = min(end_idx, len(df) - max_hold)
    
    for i in range(min_idx, max_idx):
        window = prices[i - OU_LOOKBACK:i]
        
        ou = fit_ou_process(window)
        if ou is None:
            continue
        
        if ou['half_life'] < MIN_HALF_LIFE or ou['half_life'] > MAX_HALF_LIFE:
            continue
        
        z = calculate_zscore(prices[i], ou['mu'], window)
        
        if z < ZSCORE_ENTRY:
            signals.append({
                'idx': i,
                'timestamp': df.iloc[i]['timestamp'],
                'entry_price': prices[i],
                'zscore': z,
                'half_life': ou['half_life'],
                'mu_log': ou['mu'],
                'mu_price': ou['mu_price']
            })
    
    return signals


def backtest_signals(df, signals):
    """Backtest with partial exit logic"""
    trades = []
    prices = df['close'].values
    
    for sig in signals:
        idx = sig['idx']
        entry = sig['entry_price']
        entry_z = sig['zscore']
        mu_log = sig['mu_log']
        half_life = sig['half_life']
        
        max_hold = min(int(MAX_HOLDING_MULT * half_life), int(MAX_HALF_LIFE * MAX_HOLDING_MULT))
        stop_z = entry_z * STOP_ZSCORE_MULT
        
        exit_price = None
        exit_reason = None
        bars_held = 0
        partial_taken = False
        partial_pnl = 0
        
        for j in range(1, max_hold + 1):
            if idx + j >= len(df):
                break
            
            current_price = prices[idx + j]
            bars_held = j
            
            window_start = max(0, idx + j - OU_LOOKBACK)
            window = prices[window_start:idx + j]
            
            if len(window) < 20:
                continue
            
            current_z = calculate_zscore(current_price, mu_log, window)
            
            if current_z < stop_z:
                exit_price = current_price
                exit_reason = "stop_loss"
                break
            
            if not partial_taken and current_z >= ZSCORE_PARTIAL_EXIT:
                partial_pnl = (current_price - entry) * 0.5
                partial_taken = True
            
            if current_z >= ZSCORE_FULL_EXIT:
                exit_price = current_price
                exit_reason = "mean_reversion"
                break
        
        if exit_price is None and idx + bars_held < len(df):
            exit_price = prices[idx + bars_held]
            exit_reason = "timeout"
        
        if exit_price is None:
            continue
        
        if partial_taken:
            remaining_pnl = (exit_price - entry) * 0.5
            total_pnl = partial_pnl + remaining_pnl - SPREAD_COST
        else:
            total_pnl = (exit_price - entry) - SPREAD_COST
        
        pnl_pct = (total_pnl / entry) * 100
        
        trades.append({
            'timestamp': sig['timestamp'],
            'idx': sig['idx'],
            'entry': entry,
            'exit': exit_price,
            'pnl_pct': pnl_pct,
            'exit_reason': exit_reason,
            'bars_held': bars_held,
            'half_life': half_life,
            'entry_zscore': sig['zscore'],
            'partial_taken': partial_taken
        })
    
    return trades


# ============== STATISTICS ==============
def calculate_stats(trades, label=""):
    """Calculate comprehensive statistics"""
    if not trades:
        return None
    
    returns = [t['pnl_pct'] for t in trades]
    total = len(trades)
    
    winners = [r for r in returns if r > 0]
    losers = [r for r in returns if r <= 0]
    
    win_rate = len(winners) / total * 100
    avg_win = np.mean(winners) if winners else 0
    avg_loss = abs(np.mean(losers)) if losers else 0
    
    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 1
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    expectancy = np.mean(returns)
    
    # Sharpe Ratio
    if len(returns) > 1 and np.std(returns) > 0:
        trades_per_year = min(total * 4, 1000)
        sharpe = (np.mean(returns) / np.std(returns)) * np.sqrt(trades_per_year)
    else:
        sharpe = 0
    
    # Probabilistic Sharpe Ratio (López de Prado)
    if len(returns) > 4 and np.std(returns) > 0:
        skew = stats.skew(returns)
        kurt = stats.kurtosis(returns)
        sr = np.mean(returns) / np.std(returns)
        psr_denom = np.sqrt((1 + 0.5 * sr**2 - skew * sr + (kurt - 3) / 4 * sr**2) / len(returns))
        psr = stats.norm.cdf(sr / psr_denom) if psr_denom > 0 else 0.5
    else:
        psr = 0.5
        skew = 0
        kurt = 3
    
    # Max Drawdown
    cumulative = np.cumsum(returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = running_max - cumulative
    max_dd = max(drawdowns) if len(drawdowns) > 0 else 0
    
    # T-test
    if len(returns) > 1:
        t_stat, p_value = stats.ttest_1samp(returns, 0)
    else:
        t_stat, p_value = 0, 1
    
    # Exit reasons
    exit_reasons = {}
    for t in trades:
        r = t['exit_reason']
        exit_reasons[r] = exit_reasons.get(r, 0) + 1
    
    return {
        'label': label,
        'total_trades': total,
        'win_rate': win_rate,
        'avg_win_pct': avg_win,
        'avg_loss_pct': avg_loss,
        'profit_factor': profit_factor,
        'expectancy_pct': expectancy,
        'sharpe_ratio': sharpe,
        'psr': psr,
        'skewness': skew,
        'kurtosis': kurt,
        'max_drawdown_pct': max_dd,
        't_statistic': t_stat,
        'p_value': p_value,
        'total_return_pct': sum(returns),
        'exit_reasons': exit_reasons,
        'returns': returns
    }


# ============== MONTE CARLO SIMULATION ==============
def monte_carlo_bootstrap(trades, n_sim=MC_SIMULATIONS):
    """Bootstrap Monte Carlo simulation"""
    if len(trades) < 10:
        return None
    
    returns = [t['pnl_pct'] for t in trades]
    n = len(returns)
    
    final_equities = []
    max_drawdowns = []
    sharpe_ratios = []
    
    for _ in range(n_sim):
        # Bootstrap sampling (with replacement)
        sampled = np.random.choice(returns, size=n, replace=True)
        
        equity_curve = np.cumsum(sampled)
        final_equities.append(equity_curve[-1])
        
        running_max = np.maximum.accumulate(equity_curve)
        dd = running_max - equity_curve
        max_drawdowns.append(max(dd))
        
        if np.std(sampled) > 0:
            sr = np.mean(sampled) / np.std(sampled) * np.sqrt(252)
            sharpe_ratios.append(sr)
    
    return {
        'final_equities': final_equities,
        'max_drawdowns': max_drawdowns,
        'sharpe_ratios': sharpe_ratios,
        'equity_5th': np.percentile(final_equities, 5),
        'equity_50th': np.percentile(final_equities, 50),
        'equity_95th': np.percentile(final_equities, 95),
        'dd_50th': np.percentile(max_drawdowns, 50),
        'dd_95th': np.percentile(max_drawdowns, 95),
        'sharpe_5th': np.percentile(sharpe_ratios, 5),
        'sharpe_50th': np.percentile(sharpe_ratios, 50),
        'sharpe_95th': np.percentile(sharpe_ratios, 95),
        'prob_profit': np.mean([e > 0 for e in final_equities]) * 100,
        'prob_sharpe_gt_1': np.mean([s > 1 for s in sharpe_ratios]) * 100,
        'prob_sharpe_gt_2': np.mean([s > 2 for s in sharpe_ratios]) * 100
    }


def gbm_simulation(trades, n_paths=GBM_PATHS, n_steps=None):
    """
    Geometric Brownian Motion simulation
    Simulates future equity paths based on observed return distribution
    """
    if len(trades) < 10:
        return None
    
    returns = [t['pnl_pct'] / 100 for t in trades]  # Convert to decimal
    
    mu = np.mean(returns)  # Drift
    sigma = np.std(returns)  # Volatility
    
    if n_steps is None:
        n_steps = len(returns)
    
    dt = 1  # One trade = one time step
    
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = 100  # Start at 100
    
    for i in range(n_paths):
        for t in range(1, n_steps + 1):
            z = np.random.standard_normal()
            # GBM formula: S_t = S_{t-1} * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*z)
            paths[i, t] = paths[i, t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
    
    final_values = paths[:, -1]
    
    return {
        'paths': paths,
        'mu': mu * 100,  # Convert back to %
        'sigma': sigma * 100,
        'final_5th': np.percentile(final_values, 5),
        'final_50th': np.percentile(final_values, 50),
        'final_95th': np.percentile(final_values, 95),
        'prob_profit': np.mean(final_values > 100) * 100,
        'expected_final': np.mean(final_values)
    }


# ============== VISUALIZATION ==============
def create_visualizations(df, trades, train_trades, test_trades, stats_all, stats_train, stats_test, mc_results, gbm_results):
    """Create comprehensive visualization dashboard"""
    
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle('XAU/USD Mean Reversion Strategy v3.0 - Complete Analysis', fontsize=16, fontweight='bold')
    
    gs = GridSpec(4, 4, figure=fig, hspace=0.35, wspace=0.3)
    
    # 1. Price chart with entry points
    ax1 = fig.add_subplot(gs[0, :3])
    prices = df['close'].values
    timestamps = df['timestamp'].values
    
    ax1.plot(timestamps, prices, 'b-', alpha=0.7, linewidth=0.5, label='Gold Price')
    
    # Mark entries
    train_idx = [t['idx'] for t in train_trades]
    test_idx = [t['idx'] for t in test_trades]
    
    if train_idx:
        ax1.scatter([timestamps[i] for i in train_idx], [prices[i] for i in train_idx], 
                   c='green', s=20, alpha=0.6, label=f'Train entries ({len(train_idx)})')
    if test_idx:
        ax1.scatter([timestamps[i] for i in test_idx], [prices[i] for i in test_idx],
                   c='orange', s=20, alpha=0.8, label=f'Test entries ({len(test_idx)})')
    
    ax1.set_title('Gold Price with Trade Entries')
    ax1.set_ylabel('Price ($)')
    ax1.legend(loc='upper left')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.grid(True, alpha=0.3)
    
    # 2. Summary stats box
    ax_stats = fig.add_subplot(gs[0, 3])
    ax_stats.axis('off')
    
    stats_text = f"""
    STRATEGY SUMMARY
    ─────────────────
    Total Trades: {stats_all['total_trades']}
    Win Rate: {stats_all['win_rate']:.1f}%
    Profit Factor: {stats_all['profit_factor']:.2f}
    Sharpe Ratio: {stats_all['sharpe_ratio']:.2f}
    PSR: {stats_all['psr']:.3f}
    
    TRAIN ({stats_train['total_trades']} trades)
    Win Rate: {stats_train['win_rate']:.1f}%
    Sharpe: {stats_train['sharpe_ratio']:.2f}
    p-value: {stats_train['p_value']:.4f}
    
    TEST ({stats_test['total_trades']} trades)
    Win Rate: {stats_test['win_rate']:.1f}%
    Sharpe: {stats_test['sharpe_ratio']:.2f}
    p-value: {stats_test['p_value']:.4f}
    """
    ax_stats.text(0.1, 0.95, stats_text, transform=ax_stats.transAxes, fontsize=10,
                  verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 3. Equity curves (Train vs Test)
    ax2 = fig.add_subplot(gs[1, :2])
    
    train_returns = stats_train['returns']
    test_returns = stats_test['returns']
    
    train_equity = np.cumsum(train_returns)
    test_equity = np.cumsum(test_returns)
    
    ax2.plot(range(len(train_equity)), train_equity, 'g-', linewidth=2, label=f'Train: {train_equity[-1]:.1f}%')
    ax2.plot(range(len(train_equity), len(train_equity) + len(test_equity)), test_equity + train_equity[-1], 
             'orange', linewidth=2, label=f'Test: {test_equity[-1]:.1f}%')
    
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax2.axvline(x=len(train_equity), color='red', linestyle='--', alpha=0.5, label='Train/Test Split')
    ax2.fill_between(range(len(train_equity)), train_equity, alpha=0.3, color='green')
    ax2.fill_between(range(len(train_equity), len(train_equity) + len(test_equity)), 
                     test_equity + train_equity[-1], train_equity[-1], alpha=0.3, color='orange')
    
    ax2.set_title('Equity Curve: Train vs Test (Out-of-Sample)')
    ax2.set_xlabel('Trade #')
    ax2.set_ylabel('Cumulative Return (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 4. Return distribution
    ax3 = fig.add_subplot(gs[1, 2])
    all_returns = stats_all['returns']
    
    ax3.hist(all_returns, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
    
    # Fit normal distribution
    mu_fit, std_fit = np.mean(all_returns), np.std(all_returns)
    x_range = np.linspace(min(all_returns), max(all_returns), 100)
    ax3.plot(x_range, stats.norm.pdf(x_range, mu_fit, std_fit), 'r-', linewidth=2, label='Normal fit')
    
    ax3.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax3.axvline(x=mu_fit, color='green', linestyle='-', alpha=0.7, label=f'Mean: {mu_fit:.3f}%')
    
    ax3.set_title(f'Return Distribution\nSkew: {stats_all["skewness"]:.2f}, Kurt: {stats_all["kurtosis"]:.2f}')
    ax3.set_xlabel('Return (%)')
    ax3.set_ylabel('Density')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 5. Exit reasons pie chart
    ax4 = fig.add_subplot(gs[1, 3])
    exit_reasons = stats_all['exit_reasons']
    colors = {'mean_reversion': 'green', 'timeout': 'gold', 'stop_loss': 'red'}
    
    labels = list(exit_reasons.keys())
    sizes = list(exit_reasons.values())
    pie_colors = [colors.get(l, 'gray') for l in labels]
    
    ax4.pie(sizes, labels=labels, autopct='%1.1f%%', colors=pie_colors, startangle=90)
    ax4.set_title('Exit Reasons')
    
    # 6. Monte Carlo equity distribution
    ax5 = fig.add_subplot(gs[2, :2])
    
    final_eq = mc_results['final_equities']
    ax5.hist(final_eq, bins=100, density=True, alpha=0.7, color='purple', edgecolor='black')
    
    ax5.axvline(x=mc_results['equity_5th'], color='red', linestyle='--', 
                label=f'5th pct: {mc_results["equity_5th"]:.1f}%')
    ax5.axvline(x=mc_results['equity_50th'], color='green', linestyle='-', linewidth=2,
                label=f'50th pct: {mc_results["equity_50th"]:.1f}%')
    ax5.axvline(x=mc_results['equity_95th'], color='blue', linestyle='--',
                label=f'95th pct: {mc_results["equity_95th"]:.1f}%')
    
    ax5.set_title(f'Monte Carlo: Final Equity Distribution ({MC_SIMULATIONS:,} sims)\nP(Profit)={mc_results["prob_profit"]:.1f}%')
    ax5.set_xlabel('Final Equity (%)')
    ax5.set_ylabel('Density')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 7. Monte Carlo Sharpe distribution
    ax6 = fig.add_subplot(gs[2, 2])
    
    sharpes = mc_results['sharpe_ratios']
    ax6.hist(sharpes, bins=80, density=True, alpha=0.7, color='teal', edgecolor='black')
    
    ax6.axvline(x=1.0, color='orange', linestyle='--', label='Sharpe = 1.0')
    ax6.axvline(x=2.0, color='red', linestyle='--', label='Sharpe = 2.0')
    ax6.axvline(x=mc_results['sharpe_50th'], color='green', linestyle='-', linewidth=2,
                label=f'Median: {mc_results["sharpe_50th"]:.2f}')
    
    ax6.set_title(f'Monte Carlo: Sharpe Distribution\nP(SR>2)={mc_results["prob_sharpe_gt_2"]:.1f}%')
    ax6.set_xlabel('Sharpe Ratio')
    ax6.set_ylabel('Density')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 8. GBM simulation paths
    ax7 = fig.add_subplot(gs[2, 3])
    
    paths = gbm_results['paths']
    n_show = min(100, len(paths))
    
    for i in range(n_show):
        ax7.plot(paths[i], alpha=0.1, color='blue', linewidth=0.5)
    
    # Percentile bands
    p5 = np.percentile(paths, 5, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    
    ax7.plot(p50, 'g-', linewidth=2, label='Median')
    ax7.fill_between(range(len(p5)), p5, p95, alpha=0.3, color='green', label='5-95% CI')
    ax7.axhline(y=100, color='black', linestyle='--', alpha=0.5)
    
    ax7.set_title(f'GBM Simulation ({GBM_PATHS} paths)\nμ={gbm_results["mu"]:.3f}%, σ={gbm_results["sigma"]:.3f}%')
    ax7.set_xlabel('Trade #')
    ax7.set_ylabel('Portfolio Value')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 9. Win rate by Z-score
    ax8 = fig.add_subplot(gs[3, 0])
    
    z_bins = [(-6, -4), (-4, -3.5), (-3.5, -3), (-3, -2.75), (-2.75, -2.5)]
    bin_labels = []
    bin_wrs = []
    bin_counts = []
    
    for z_min, z_max in z_bins:
        bin_trades = [t for t in trades if z_min <= t['entry_zscore'] < z_max]
        if bin_trades:
            wr = len([t for t in bin_trades if t['pnl_pct'] > 0]) / len(bin_trades) * 100
            bin_labels.append(f'{z_max}')
            bin_wrs.append(wr)
            bin_counts.append(len(bin_trades))
    
    bars = ax8.bar(bin_labels, bin_wrs, color='steelblue', edgecolor='black')
    ax8.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50% baseline')
    
    for bar, count in zip(bars, bin_counts):
        ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'n={count}', ha='center', fontsize=8)
    
    ax8.set_title('Win Rate by Entry Z-Score')
    ax8.set_xlabel('Z-Score Threshold')
    ax8.set_ylabel('Win Rate (%)')
    ax8.set_ylim(0, 100)
    ax8.grid(True, alpha=0.3)
    
    # 10. P&L by half-life
    ax9 = fig.add_subplot(gs[3, 1])
    
    hl_bins = [(0, 5), (5, 10), (10, 15), (15, 25), (25, 50)]
    hl_labels = []
    hl_avg_pnl = []
    
    for hl_min, hl_max in hl_bins:
        bin_trades = [t for t in trades if hl_min <= t['half_life'] < hl_max]
        if bin_trades:
            avg_pnl = np.mean([t['pnl_pct'] for t in bin_trades])
            hl_labels.append(f'{hl_min}-{hl_max}')
            hl_avg_pnl.append(avg_pnl)
    
    colors = ['green' if p > 0 else 'red' for p in hl_avg_pnl]
    ax9.bar(hl_labels, hl_avg_pnl, color=colors, edgecolor='black')
    ax9.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    ax9.set_title('Avg P&L by Half-Life (bars)')
    ax9.set_xlabel('Half-Life Range')
    ax9.set_ylabel('Avg Return (%)')
    ax9.grid(True, alpha=0.3)
    
    # 11. Drawdown chart
    ax10 = fig.add_subplot(gs[3, 2:])
    
    all_returns = stats_all['returns']
    equity = np.cumsum(all_returns)
    running_max = np.maximum.accumulate(equity)
    drawdown = running_max - equity
    
    ax10.fill_between(range(len(drawdown)), 0, -drawdown, color='red', alpha=0.5)
    ax10.plot(range(len(drawdown)), -drawdown, 'r-', linewidth=1)
    
    ax10.axhline(y=-stats_all['max_drawdown_pct'], color='darkred', linestyle='--', 
                 label=f'Max DD: {stats_all["max_drawdown_pct"]:.2f}%')
    
    ax10.set_title('Drawdown Chart')
    ax10.set_xlabel('Trade #')
    ax10.set_ylabel('Drawdown (%)')
    ax10.legend()
    ax10.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# ============== MAIN ==============
def run():
    print("=" * 70)
    print("XAU/USD MEAN REVERSION STRATEGY v3.0 - COMPLETE")
    print("Out-of-Sample Validation + Monte Carlo + GBM + Visualizations")
    print("=" * 70)
    
    # Fetch data
    df = fetch_gold_data(days=730)
    if df is None or len(df) < 5000:
        print("Insufficient data")
        return
    
    # Split data: 60% train, 40% test
    split_idx = int(len(df) * TRAIN_RATIO)
    split_date = df.iloc[split_idx]['timestamp']
    
    print(f"\n{'='*70}")
    print("DATA SPLIT")
    print(f"{'='*70}")
    print(f"  Train: {df.iloc[0]['timestamp'].date()} to {split_date.date()} ({split_idx} bars)")
    print(f"  Test:  {split_date.date()} to {df.iloc[-1]['timestamp'].date()} ({len(df) - split_idx} bars)")
    
    # Generate signals for each period
    print(f"\n{'='*70}")
    print("GENERATING SIGNALS")
    print(f"{'='*70}")
    
    train_signals = generate_signals(df, start_idx=0, end_idx=split_idx)
    test_signals = generate_signals(df, start_idx=split_idx, end_idx=len(df))
    all_signals = train_signals + test_signals
    
    print(f"  Train signals: {len(train_signals)}")
    print(f"  Test signals:  {len(test_signals)}")
    print(f"  Total signals: {len(all_signals)}")
    
    # Backtest
    print(f"\n{'='*70}")
    print("BACKTESTING")
    print(f"{'='*70}")
    
    train_trades = backtest_signals(df, train_signals)
    test_trades = backtest_signals(df, test_signals)
    all_trades = train_trades + test_trades
    
    print(f"  Train trades: {len(train_trades)}")
    print(f"  Test trades:  {len(test_trades)}")
    print(f"  Total trades: {len(all_trades)}")
    
    # Calculate statistics
    stats_train = calculate_stats(train_trades, "TRAIN")
    stats_test = calculate_stats(test_trades, "TEST")
    stats_all = calculate_stats(all_trades, "ALL")
    
    # Print results
    print(f"\n{'='*70}")
    print("OUT-OF-SAMPLE RESULTS")
    print(f"{'='*70}")
    
    print(f"\n{'METRIC':<30} {'TRAIN':>15} {'TEST':>15} {'ALL':>15}")
    print("-" * 75)
    print(f"{'Total Trades':<30} {stats_train['total_trades']:>15} {stats_test['total_trades']:>15} {stats_all['total_trades']:>15}")
    print(f"{'Win Rate':<30} {stats_train['win_rate']:>14.1f}% {stats_test['win_rate']:>14.1f}% {stats_all['win_rate']:>14.1f}%")
    print(f"{'Avg Win':<30} {stats_train['avg_win_pct']:>14.3f}% {stats_test['avg_win_pct']:>14.3f}% {stats_all['avg_win_pct']:>14.3f}%")
    print(f"{'Avg Loss':<30} {stats_train['avg_loss_pct']:>14.3f}% {stats_test['avg_loss_pct']:>14.3f}% {stats_all['avg_loss_pct']:>14.3f}%")
    print(f"{'Profit Factor':<30} {stats_train['profit_factor']:>15.2f} {stats_test['profit_factor']:>15.2f} {stats_all['profit_factor']:>15.2f}")
    print(f"{'Expectancy/Trade':<30} {stats_train['expectancy_pct']:>14.4f}% {stats_test['expectancy_pct']:>14.4f}% {stats_all['expectancy_pct']:>14.4f}%")
    print(f"{'Sharpe Ratio':<30} {stats_train['sharpe_ratio']:>15.2f} {stats_test['sharpe_ratio']:>15.2f} {stats_all['sharpe_ratio']:>15.2f}")
    print(f"{'Probabilistic SR':<30} {stats_train['psr']:>15.3f} {stats_test['psr']:>15.3f} {stats_all['psr']:>15.3f}")
    print(f"{'Max Drawdown':<30} {stats_train['max_drawdown_pct']:>14.2f}% {stats_test['max_drawdown_pct']:>14.2f}% {stats_all['max_drawdown_pct']:>14.2f}%")
    print(f"{'Total Return':<30} {stats_train['total_return_pct']:>14.2f}% {stats_test['total_return_pct']:>14.2f}% {stats_all['total_return_pct']:>14.2f}%")
    
    print(f"\n{'STATISTICAL SIGNIFICANCE':<30}")
    print("-" * 75)
    print(f"{'T-Statistic':<30} {stats_train['t_statistic']:>15.3f} {stats_test['t_statistic']:>15.3f} {stats_all['t_statistic']:>15.3f}")
    print(f"{'P-Value':<30} {stats_train['p_value']:>15.4f} {stats_test['p_value']:>15.4f} {stats_all['p_value']:>15.4f}")
    
    sig_train = "***" if stats_train['p_value'] < 0.01 else "**" if stats_train['p_value'] < 0.05 else "*" if stats_train['p_value'] < 0.10 else "NS"
    sig_test = "***" if stats_test['p_value'] < 0.01 else "**" if stats_test['p_value'] < 0.05 else "*" if stats_test['p_value'] < 0.10 else "NS"
    sig_all = "***" if stats_all['p_value'] < 0.01 else "**" if stats_all['p_value'] < 0.05 else "*" if stats_all['p_value'] < 0.10 else "NS"
    print(f"{'Significance':<30} {sig_train:>15} {sig_test:>15} {sig_all:>15}")
    
    # Monte Carlo
    print(f"\n{'='*70}")
    print(f"MONTE CARLO BOOTSTRAP ({MC_SIMULATIONS:,} simulations)")
    print(f"{'='*70}")
    
    mc_results = monte_carlo_bootstrap(all_trades)
    
    print(f"  {'Equity 5th percentile':<40} {mc_results['equity_5th']:>10.2f}%")
    print(f"  {'Equity 50th percentile':<40} {mc_results['equity_50th']:>10.2f}%")
    print(f"  {'Equity 95th percentile':<40} {mc_results['equity_95th']:>10.2f}%")
    print(f"  {'Sharpe 5th percentile':<40} {mc_results['sharpe_5th']:>10.2f}")
    print(f"  {'Sharpe 50th percentile':<40} {mc_results['sharpe_50th']:>10.2f}")
    print(f"  {'Sharpe 95th percentile':<40} {mc_results['sharpe_95th']:>10.2f}")
    print(f"  {'Probability of Profit':<40} {mc_results['prob_profit']:>10.1f}%")
    print(f"  {'Probability Sharpe > 1':<40} {mc_results['prob_sharpe_gt_1']:>10.1f}%")
    print(f"  {'Probability Sharpe > 2':<40} {mc_results['prob_sharpe_gt_2']:>10.1f}%")
    
    # GBM Simulation
    print(f"\n{'='*70}")
    print(f"GBM SIMULATION ({GBM_PATHS} paths)")
    print(f"{'='*70}")
    
    gbm_results = gbm_simulation(all_trades)
    
    print(f"  {'Drift (μ)':<40} {gbm_results['mu']:>10.4f}%")
    print(f"  {'Volatility (σ)':<40} {gbm_results['sigma']:>10.4f}%")
    print(f"  {'Final Value 5th percentile':<40} {gbm_results['final_5th']:>10.2f}")
    print(f"  {'Final Value 50th percentile':<40} {gbm_results['final_50th']:>10.2f}")
    print(f"  {'Final Value 95th percentile':<40} {gbm_results['final_95th']:>10.2f}")
    print(f"  {'Probability of Profit':<40} {gbm_results['prob_profit']:>10.1f}%")
    
    # Create visualizations
    print(f"\n{'='*70}")
    print("GENERATING VISUALIZATIONS...")
    print(f"{'='*70}")
    
    fig = create_visualizations(df, all_trades, train_trades, test_trades, 
                                stats_all, stats_train, stats_test, mc_results, gbm_results)
    
    # Save figure - works on both Windows and Linux
    import os
    output_path = os.path.join(os.path.expanduser('~'), 'Downloads', 'gold_strategy_v3_analysis.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {output_path}")
    
    # Also try to show interactively
    try:
        plt.show()
    except:
        pass
    
    plt.close()
    
    # Final Verdict
    print(f"\n{'='*70}")
    print("FINAL VERDICT")
    print(f"{'='*70}")
    
    # Key criteria
    train_ok = stats_train['sharpe_ratio'] > 1.0 and stats_train['win_rate'] > 55
    test_ok = stats_test['sharpe_ratio'] > 0.5 and stats_test['win_rate'] > 50
    all_ok = stats_all['sharpe_ratio'] > 1.5
    mc_ok = mc_results['prob_profit'] > 95 and mc_results['prob_sharpe_gt_1'] > 80
    
    print(f"\n  [{'✓' if train_ok else '✗'}] Train performance: Sharpe={stats_train['sharpe_ratio']:.2f}, WR={stats_train['win_rate']:.1f}%")
    print(f"  [{'✓' if test_ok else '✗'}] Test performance:  Sharpe={stats_test['sharpe_ratio']:.2f}, WR={stats_test['win_rate']:.1f}%")
    print(f"  [{'✓' if all_ok else '✗'}] Overall Sharpe:    {stats_all['sharpe_ratio']:.2f} (target: >1.5)")
    print(f"  [{'✓' if mc_ok else '✗'}] Monte Carlo:       P(Profit)={mc_results['prob_profit']:.0f}%, P(SR>1)={mc_results['prob_sharpe_gt_1']:.0f}%")
    
    if train_ok and test_ok and all_ok and mc_ok:
        print(f"\n  ★★★ STRATEGY VALIDATED ★★★")
        print(f"  Edge holds out-of-sample. Consider paper trading.")
    elif test_ok and mc_ok:
        print(f"\n  ★★ PROMISING EDGE ★★")
        print(f"  Test results positive. Monitor live performance.")
    elif mc_results['prob_profit'] > 80:
        print(f"\n  ★ POTENTIAL EDGE ★")
        print(f"  Positive expectancy but needs more validation.")
    else:
        print(f"\n  ✗ NO RELIABLE EDGE")
        print(f"  Strategy does not meet criteria.")
    
    return df, all_trades, stats_all, stats_train, stats_test, mc_results, gbm_results


if __name__ == "__main__":
    results = run()