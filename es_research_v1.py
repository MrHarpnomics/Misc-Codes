"""
═══════════════════════════════════════════════════════════════════════════════════
  ES MEAN REVERSION RESEARCH SYSTEM v1.0
═══════════════════════════════════════════════════════════════════════════════════

RESEARCH HYPOTHESES:
  1. Gap Fade - Overnight gaps from prior RTH close tend to fill
  2. IB Fade - Extensions beyond Initial Balance (first 30-60 min) revert
  3. O/N High/Low Reversion - RTH price reverts toward overnight midpoint
  4. Session Analysis - Correlation/momentum between Tokyo→London→NY sessions

METHODOLOGY:
  - Statistical analysis FIRST (no trading rules yet)
  - Measure actual probabilities and magnitudes
  - Find WHERE the edge exists before building strategy

Using SPY as ES proxy (more accessible data, same patterns)
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time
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
    API_KEY = "yKbeqIdjo6Arn4AHlKwL9MocclSV8AXS"
    
    # Using SPY as ES proxy - more accessible data
    TICKER = "SPY"
    
    # Session times (ET) - these define our trading windows
    # Note: We'll convert timestamps assuming data is in ET
    RTH_START = time(9, 30)
    RTH_END = time(16, 0)
    
    # Globex sessions (approximate)
    TOKYO_START = time(19, 0)   # 7pm ET (previous day)
    TOKYO_END = time(2, 0)      # 2am ET
    LONDON_START = time(3, 0)   # 3am ET
    LONDON_END = time(9, 30)    # 9:30am ET (RTH open)
    
    # IB periods to test
    IB_PERIODS = [30, 60, 90]  # minutes
    
    # Gap thresholds to analyze
    GAP_THRESHOLDS = [0.1, 0.25, 0.5, 0.75, 1.0]  # percent


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER: BINOMIAL TEST (compatible with all scipy versions)
# ═══════════════════════════════════════════════════════════════════════════════
def binomial_pvalue(successes: int, n: int, p: float = 0.5, alternative: str = 'greater') -> float:
    """
    Compute binomial test p-value.
    Compatible with both old scipy (binom_test) and new scipy (binomtest).
    """
    try:
        # New scipy >= 1.7
        result = stats.binomtest(successes, n, p, alternative=alternative)
        return result.pvalue
    except AttributeError:
        # Old scipy < 1.7
        return stats.binom_test(successes, n, p, alternative=alternative)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════════
def fetch_intraday_data(ticker: str = Config.TICKER, days: int = 365, 
                         bar_minutes: int = 5, verbose: bool = True) -> pd.DataFrame:
    """Fetch intraday data"""
    all_data = []
    chunk_days = 30
    end_date = datetime.now()
    current_end = end_date
    days_fetched = 0
    
    if verbose:
        print(f"  Fetching {days} days of {ticker} {bar_minutes}-min data...")
    
    while days_fetched < days:
        chunk_start = current_end - timedelta(days=chunk_days)
        url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/{bar_minutes}/minute/{chunk_start.strftime('%Y-%m-%d')}/{current_end.strftime('%Y-%m-%d')}"
        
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
    # Convert to ET (assuming UTC from Polygon)
    df["timestamp"] = df["timestamp"].dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    
    if verbose:
        print(f"  Total: {len(df):,} bars ({df['timestamp'].iloc[0].date()} to {df['timestamp'].iloc[-1].date()})")
    
    return df


def fetch_daily_data(ticker: str = Config.TICKER, days: int = 730, verbose: bool = True) -> pd.DataFrame:
    """Fetch daily OHLC data"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start_date.strftime('%Y-%m-%d')}/{end_date.strftime('%Y-%m-%d')}"
    
    if verbose:
        print(f"  Fetching {days} days of {ticker} daily data...")
    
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
        
        if verbose:
            print(f"  Total: {len(df):,} days ({df['timestamp'].iloc[0].date()} to {df['timestamp'].iloc[-1].date()})")
        
        return df
    except Exception as e:
        if verbose:
            print(f"  Error: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def is_rth(ts: datetime) -> bool:
    """Check if timestamp is during Regular Trading Hours"""
    t = ts.time()
    return Config.RTH_START <= t < Config.RTH_END


def get_session(ts: datetime) -> str:
    """Get session name for a timestamp"""
    t = ts.time()
    
    if Config.RTH_START <= t < Config.RTH_END:
        return "NY_RTH"
    elif Config.LONDON_START <= t < Config.RTH_START:
        return "LONDON"
    elif t >= Config.TOKYO_START or t < Config.TOKYO_END:
        return "TOKYO"
    else:
        return "OTHER"


def build_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Add session labels to dataframe"""
    df = df.copy()
    df['date'] = df['timestamp'].dt.date
    df['time'] = df['timestamp'].dt.time
    df['session'] = df['timestamp'].apply(get_session)
    df['is_rth'] = df['timestamp'].apply(is_rth)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# RESEARCH 1: GAP FADE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def analyze_gaps(df_daily: pd.DataFrame) -> dict:
    """
    Analyze overnight gap behavior
    
    Gap = Today's Open - Yesterday's Close
    Fill = Price returns to yesterday's close during today's session
    """
    results = {
        'gaps': [],
        'stats_by_direction': {},
        'stats_by_size': {},
        'fill_rates': {}
    }
    
    for i in range(1, len(df_daily)):
        prev_close = df_daily.iloc[i-1]['close']
        today_open = df_daily.iloc[i]['open']
        today_high = df_daily.iloc[i]['high']
        today_low = df_daily.iloc[i]['low']
        today_close = df_daily.iloc[i]['close']
        
        gap_points = today_open - prev_close
        gap_pct = (gap_points / prev_close) * 100
        
        # Determine if gap filled
        if gap_points > 0:  # Gap up
            filled = today_low <= prev_close
            fill_distance = (today_open - today_low) / gap_points if gap_points != 0 else 0
            direction = "UP"
        else:  # Gap down
            filled = today_high >= prev_close
            fill_distance = (today_high - today_open) / abs(gap_points) if gap_points != 0 else 0
            direction = "DOWN"
        
        # Did price continue in gap direction or reverse?
        if gap_points > 0:
            continuation = today_close > today_open
        else:
            continuation = today_close < today_open
        
        results['gaps'].append({
            'date': df_daily.iloc[i]['timestamp'],
            'prev_close': prev_close,
            'open': today_open,
            'high': today_high,
            'low': today_low,
            'close': today_close,
            'gap_points': gap_points,
            'gap_pct': gap_pct,
            'direction': direction,
            'filled': filled,
            'fill_distance': min(fill_distance, 1.0),
            'continuation': continuation,
            'fade_profit_pct': -gap_pct if filled else (prev_close - today_close) / prev_close * 100
        })
    
    gaps_df = pd.DataFrame(results['gaps'])
    
    # Stats by direction
    for direction in ['UP', 'DOWN']:
        subset = gaps_df[gaps_df['direction'] == direction]
        if len(subset) > 0:
            results['stats_by_direction'][direction] = {
                'count': len(subset),
                'fill_rate': subset['filled'].mean() * 100,
                'avg_gap_pct': subset['gap_pct'].abs().mean(),
                'avg_fill_distance': subset['fill_distance'].mean() * 100,
                'continuation_rate': subset['continuation'].mean() * 100
            }
    
    # Stats by gap size
    for threshold in Config.GAP_THRESHOLDS:
        # Gaps larger than threshold
        large_gaps = gaps_df[gaps_df['gap_pct'].abs() >= threshold]
        if len(large_gaps) > 0:
            results['stats_by_size'][f'>={threshold}%'] = {
                'count': len(large_gaps),
                'fill_rate': large_gaps['filled'].mean() * 100,
                'avg_gap_pct': large_gaps['gap_pct'].abs().mean(),
                'up_fill_rate': large_gaps[large_gaps['direction'] == 'UP']['filled'].mean() * 100 if len(large_gaps[large_gaps['direction'] == 'UP']) > 0 else 0,
                'down_fill_rate': large_gaps[large_gaps['direction'] == 'DOWN']['filled'].mean() * 100 if len(large_gaps[large_gaps['direction'] == 'DOWN']) > 0 else 0
            }
    
    results['gaps_df'] = gaps_df
    
    return results


def print_gap_analysis(results: dict):
    """Print gap analysis results"""
    print("\n" + "=" * 80)
    print("  RESEARCH 1: GAP FADE ANALYSIS")
    print("=" * 80)
    
    gaps_df = results['gaps_df']
    
    print(f"\n  Total trading days analyzed: {len(gaps_df)}")
    print(f"  Date range: {gaps_df['date'].iloc[0].date()} to {gaps_df['date'].iloc[-1].date()}")
    
    # Overall stats
    print(f"\n  OVERALL GAP STATISTICS:")
    print(f"  " + "-" * 50)
    print(f"  Total gap fill rate: {gaps_df['filled'].mean() * 100:.1f}%")
    print(f"  Average gap size: {gaps_df['gap_pct'].abs().mean():.3f}%")
    print(f"  Average fill distance: {gaps_df['fill_distance'].mean() * 100:.1f}%")
    
    # By direction
    print(f"\n  BY DIRECTION:")
    print(f"  " + "-" * 50)
    for direction, stats_dict in results['stats_by_direction'].items():
        print(f"  {direction:>6} gaps: {stats_dict['count']:>4} | Fill rate: {stats_dict['fill_rate']:>5.1f}% | Avg size: {stats_dict['avg_gap_pct']:.3f}% | Continuation: {stats_dict['continuation_rate']:.1f}%")
    
    # By size
    print(f"\n  BY GAP SIZE:")
    print(f"  " + "-" * 50)
    print(f"  {'Size':>10} | {'Count':>6} | {'Fill %':>7} | {'Up Fill':>8} | {'Down Fill':>9}")
    print(f"  " + "-" * 50)
    for size, stats_dict in results['stats_by_size'].items():
        print(f"  {size:>10} | {stats_dict['count']:>6} | {stats_dict['fill_rate']:>6.1f}% | {stats_dict['up_fill_rate']:>7.1f}% | {stats_dict['down_fill_rate']:>8.1f}%")
    
    # Statistical significance
    print(f"\n  STATISTICAL TESTS:")
    print(f"  " + "-" * 50)
    
    # Test if fill rate is significantly different from 50%
    n = len(gaps_df)
    fills = int(gaps_df['filled'].sum())
    p_value = binomial_pvalue(fills, n, 0.5, alternative='greater')
    print(f"  H0: Fill rate = 50% (random)")
    print(f"  Observed fill rate: {fills/n*100:.1f}%")
    print(f"  p-value: {p_value:.4f}")
    if p_value < 0.05:
        print(f"  *** SIGNIFICANT at 5% level - Gap fill tendency is REAL ***")
    else:
        print(f"  Not significant - Could be random")
    
    # Edge calculation
    print(f"\n  POTENTIAL EDGE:")
    print(f"  " + "-" * 50)
    
    # Simulate simple gap fade strategy
    fade_returns = []
    for _, row in gaps_df.iterrows():
        if row['direction'] == 'UP':
            # Short at open, cover at prev_close or EOD
            if row['filled']:
                ret = row['gap_pct']  # Full gap capture
            else:
                ret = (row['open'] - row['close']) / row['open'] * 100
        else:
            # Long at open, sell at prev_close or EOD
            if row['filled']:
                ret = abs(row['gap_pct'])
            else:
                ret = (row['close'] - row['open']) / row['open'] * 100
        fade_returns.append(ret)
    
    fade_returns = np.array(fade_returns)
    print(f"  Gap fade strategy (no stops):")
    print(f"    Win rate: {(fade_returns > 0).mean() * 100:.1f}%")
    print(f"    Avg return per trade: {fade_returns.mean():.3f}%")
    print(f"    Total return: {fade_returns.sum():.2f}%")
    print(f"    Sharpe (daily): {fade_returns.mean() / fade_returns.std() * np.sqrt(252):.2f}" if fade_returns.std() > 0 else "    Sharpe: N/A")


# ═══════════════════════════════════════════════════════════════════════════════
# RESEARCH 2: INITIAL BALANCE FADE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def analyze_initial_balance(df: pd.DataFrame, ib_minutes: int = 30) -> dict:
    """
    Analyze Initial Balance (IB) behavior
    
    IB = High/Low of first N minutes of RTH
    Test: Do extensions beyond IB revert?
    """
    df = build_sessions(df)
    
    # Filter to RTH only
    rth_df = df[df['is_rth']].copy()
    
    # Group by date
    results = {
        'ib_data': [],
        'extensions': [],
        'ib_minutes': ib_minutes
    }
    
    bar_minutes = int((df['timestamp'].iloc[1] - df['timestamp'].iloc[0]).total_seconds() / 60)
    ib_bars = ib_minutes // bar_minutes
    
    for date, day_df in rth_df.groupby('date'):
        if len(day_df) < ib_bars + 10:  # Need enough bars
            continue
        
        day_df = day_df.sort_values('timestamp').reset_index(drop=True)
        
        # Calculate IB
        ib_high = day_df.iloc[:ib_bars]['high'].max()
        ib_low = day_df.iloc[:ib_bars]['low'].min()
        ib_mid = (ib_high + ib_low) / 2
        ib_range = ib_high - ib_low
        
        if ib_range < 0.01:  # Skip if IB too tight
            continue
        
        # Track extensions
        day_open = day_df.iloc[0]['open']
        day_close = day_df.iloc[-1]['close']
        day_high = day_df['high'].max()
        day_low = day_df['low'].min()
        
        # Did price extend above IB?
        extended_above = day_high > ib_high
        extension_above = (day_high - ib_high) / ib_range if extended_above else 0
        
        # Did price extend below IB?
        extended_below = day_low < ib_low
        extension_below = (ib_low - day_low) / ib_range if extended_below else 0
        
        # Did extensions revert back into IB?
        reverted_from_above = extended_above and day_close < ib_high
        reverted_from_below = extended_below and day_close > ib_low
        
        # Close relative to IB
        if day_close > ib_high:
            close_position = "ABOVE_IB"
        elif day_close < ib_low:
            close_position = "BELOW_IB"
        else:
            close_position = "INSIDE_IB"
        
        results['ib_data'].append({
            'date': date,
            'ib_high': ib_high,
            'ib_low': ib_low,
            'ib_mid': ib_mid,
            'ib_range': ib_range,
            'ib_range_pct': ib_range / ib_mid * 100,
            'day_open': day_open,
            'day_close': day_close,
            'day_high': day_high,
            'day_low': day_low,
            'extended_above': extended_above,
            'extended_below': extended_below,
            'extension_above': extension_above,
            'extension_below': extension_below,
            'reverted_from_above': reverted_from_above,
            'reverted_from_below': reverted_from_below,
            'close_position': close_position
        })
        
        # Track individual extensions for deeper analysis
        if extended_above:
            results['extensions'].append({
                'date': date,
                'direction': 'ABOVE',
                'extension_size': extension_above,
                'reverted': reverted_from_above,
                'close_vs_ib': (day_close - ib_high) / ib_range
            })
        
        if extended_below:
            results['extensions'].append({
                'date': date,
                'direction': 'BELOW',
                'extension_size': extension_below,
                'reverted': reverted_from_below,
                'close_vs_ib': (ib_low - day_close) / ib_range
            })
    
    results['ib_df'] = pd.DataFrame(results['ib_data'])
    results['extensions_df'] = pd.DataFrame(results['extensions']) if results['extensions'] else pd.DataFrame()
    
    return results


def print_ib_analysis(results: dict):
    """Print IB analysis results"""
    print("\n" + "=" * 80)
    print(f"  RESEARCH 2: INITIAL BALANCE ({results['ib_minutes']} min) FADE ANALYSIS")
    print("=" * 80)
    
    ib_df = results['ib_df']
    ext_df = results['extensions_df']
    
    print(f"\n  Days analyzed: {len(ib_df)}")
    print(f"  Average IB range: {ib_df['ib_range'].mean():.2f} points ({ib_df['ib_range_pct'].mean():.2f}%)")
    
    # Extension stats
    print(f"\n  EXTENSION STATISTICS:")
    print(f"  " + "-" * 50)
    
    days_extended_above = ib_df['extended_above'].sum()
    days_extended_below = ib_df['extended_below'].sum()
    
    print(f"  Days extending above IB: {days_extended_above} ({days_extended_above/len(ib_df)*100:.1f}%)")
    print(f"  Days extending below IB: {days_extended_below} ({days_extended_below/len(ib_df)*100:.1f}%)")
    
    if len(ext_df) > 0:
        # Reversion rates
        print(f"\n  REVERSION RATES (price returns inside IB):")
        print(f"  " + "-" * 50)
        
        above_ext = ext_df[ext_df['direction'] == 'ABOVE']
        below_ext = ext_df[ext_df['direction'] == 'BELOW']
        
        if len(above_ext) > 0:
            print(f"  Extensions ABOVE IB: {len(above_ext)}")
            print(f"    Reversion rate: {above_ext['reverted'].mean()*100:.1f}%")
            print(f"    Avg extension size: {above_ext['extension_size'].mean():.2f}x IB range")
        
        if len(below_ext) > 0:
            print(f"  Extensions BELOW IB: {len(below_ext)}")
            print(f"    Reversion rate: {below_ext['reverted'].mean()*100:.1f}%")
            print(f"    Avg extension size: {below_ext['extension_size'].mean():.2f}x IB range")
        
        # By extension size
        print(f"\n  REVERSION BY EXTENSION SIZE:")
        print(f"  " + "-" * 50)
        print(f"  {'Extension':>12} | {'Count':>6} | {'Revert %':>9} | {'Avg Close':>10}")
        print(f"  " + "-" * 50)
        
        for threshold in [0.25, 0.5, 0.75, 1.0, 1.5]:
            subset = ext_df[ext_df['extension_size'] >= threshold]
            if len(subset) >= 5:
                print(f"  >={threshold:.2f}x IB    | {len(subset):>6} | {subset['reverted'].mean()*100:>8.1f}% | {subset['close_vs_ib'].mean():>+9.2f}x")
    
    # Close position distribution
    print(f"\n  WHERE DOES PRICE CLOSE?")
    print(f"  " + "-" * 50)
    close_dist = ib_df['close_position'].value_counts()
    for pos, count in close_dist.items():
        print(f"  {pos}: {count} days ({count/len(ib_df)*100:.1f}%)")
    
    # Statistical test
    if len(ext_df) > 0:
        print(f"\n  STATISTICAL TEST:")
        print(f"  " + "-" * 50)
        n = len(ext_df)
        reverts = int(ext_df['reverted'].sum())
        p_value = binomial_pvalue(reverts, n, 0.5, alternative='greater')
        print(f"  H0: Reversion rate = 50% (random)")
        print(f"  Observed reversion rate: {reverts/n*100:.1f}%")
        print(f"  p-value: {p_value:.4f}")
        if p_value < 0.05:
            print(f"  *** SIGNIFICANT - IB extension fade has edge ***")
        else:
            print(f"  Not significant at 5% level")


# ═══════════════════════════════════════════════════════════════════════════════
# RESEARCH 3: OVERNIGHT HIGH/LOW REVERSION
# ═══════════════════════════════════════════════════════════════════════════════
def analyze_overnight_levels(df: pd.DataFrame) -> dict:
    """
    Analyze overnight (Globex) high/low behavior during RTH
    
    Test: Does RTH price revert toward overnight midpoint?
    """
    df = build_sessions(df)
    
    results = {
        'daily_data': [],
    }
    
    # Get unique dates
    dates = df['date'].unique()
    
    for i, date in enumerate(dates[1:], 1):  # Start from second day
        prev_date = dates[i-1]
        
        # Get overnight data (previous day after RTH close + current day before RTH open)
        # This is simplified - we're looking at pre-market of current day
        overnight_mask = (
            (df['date'] == date) & 
            (~df['is_rth']) & 
            (df['timestamp'].dt.time < Config.RTH_START)
        )
        overnight_df = df[overnight_mask]
        
        if len(overnight_df) < 5:
            continue
        
        # Get RTH data for current day
        rth_mask = (df['date'] == date) & (df['is_rth'])
        rth_df = df[rth_mask]
        
        if len(rth_df) < 10:
            continue
        
        # Overnight levels
        on_high = overnight_df['high'].max()
        on_low = overnight_df['low'].min()
        on_mid = (on_high + on_low) / 2
        on_close = overnight_df.iloc[-1]['close']  # Price at RTH open
        
        # RTH levels
        rth_open = rth_df.iloc[0]['open']
        rth_high = rth_df['high'].max()
        rth_low = rth_df['low'].min()
        rth_close = rth_df.iloc[-1]['close']
        
        # Where did RTH open relative to ON range?
        on_range = on_high - on_low
        if on_range > 0:
            open_position = (rth_open - on_low) / on_range
        else:
            continue
        
        # Did RTH test overnight levels?
        tested_on_high = rth_high >= on_high
        tested_on_low = rth_low <= on_low
        tested_on_mid = rth_low <= on_mid <= rth_high
        
        # Reversion analysis
        # If opened above ON mid, did it come back down?
        if rth_open > on_mid:
            reverted_to_mid = rth_low <= on_mid
            close_vs_mid = (rth_close - on_mid) / on_range
        else:
            reverted_to_mid = rth_high >= on_mid
            close_vs_mid = (rth_close - on_mid) / on_range
        
        results['daily_data'].append({
            'date': date,
            'on_high': on_high,
            'on_low': on_low,
            'on_mid': on_mid,
            'on_range': on_range,
            'rth_open': rth_open,
            'rth_high': rth_high,
            'rth_low': rth_low,
            'rth_close': rth_close,
            'open_position': open_position,  # 0 = at ON low, 1 = at ON high
            'tested_on_high': tested_on_high,
            'tested_on_low': tested_on_low,
            'tested_on_mid': tested_on_mid,
            'reverted_to_mid': reverted_to_mid,
            'close_vs_mid': close_vs_mid,
            'opened_above_mid': rth_open > on_mid
        })
    
    results['daily_df'] = pd.DataFrame(results['daily_data'])
    
    return results


def print_overnight_analysis(results: dict):
    """Print overnight analysis results"""
    print("\n" + "=" * 80)
    print("  RESEARCH 3: OVERNIGHT HIGH/LOW REVERSION")
    print("=" * 80)
    
    daily_df = results['daily_df']
    
    if len(daily_df) == 0:
        print("\n  Insufficient overnight data for analysis")
        return
    
    print(f"\n  Days analyzed: {len(daily_df)}")
    print(f"  Average overnight range: {daily_df['on_range'].mean():.2f} points")
    
    # Level tests
    print(f"\n  OVERNIGHT LEVEL TESTS:")
    print(f"  " + "-" * 50)
    print(f"  RTH tests ON high: {daily_df['tested_on_high'].mean()*100:.1f}%")
    print(f"  RTH tests ON low: {daily_df['tested_on_low'].mean()*100:.1f}%")
    print(f"  RTH tests ON mid: {daily_df['tested_on_mid'].mean()*100:.1f}%")
    
    # Reversion to midpoint
    print(f"\n  REVERSION TO OVERNIGHT MIDPOINT:")
    print(f"  " + "-" * 50)
    
    above_mid = daily_df[daily_df['opened_above_mid']]
    below_mid = daily_df[~daily_df['opened_above_mid']]
    
    print(f"  Opened ABOVE ON mid: {len(above_mid)} days")
    if len(above_mid) > 0:
        print(f"    Reverted to mid: {above_mid['reverted_to_mid'].mean()*100:.1f}%")
        print(f"    Avg close vs mid: {above_mid['close_vs_mid'].mean():+.2f}x ON range")
    
    print(f"  Opened BELOW ON mid: {len(below_mid)} days")
    if len(below_mid) > 0:
        print(f"    Reverted to mid: {below_mid['reverted_to_mid'].mean()*100:.1f}%")
        print(f"    Avg close vs mid: {below_mid['close_vs_mid'].mean():+.2f}x ON range")
    
    # By open position
    print(f"\n  BEHAVIOR BY OPEN POSITION (in ON range):")
    print(f"  " + "-" * 50)
    print(f"  {'Open Position':>15} | {'Count':>6} | {'Test High':>10} | {'Test Low':>9} | {'Close vs Mid':>12}")
    print(f"  " + "-" * 50)
    
    for thresh in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]:
        subset = daily_df[(daily_df['open_position'] >= thresh[0]) & (daily_df['open_position'] < thresh[1])]
        if len(subset) >= 5:
            label = f"{thresh[0]:.0%}-{thresh[1]:.0%}"
            print(f"  {label:>15} | {len(subset):>6} | {subset['tested_on_high'].mean()*100:>9.1f}% | {subset['tested_on_low'].mean()*100:>8.1f}% | {subset['close_vs_mid'].mean():>+11.2f}x")
    
    # Statistical test
    print(f"\n  STATISTICAL TEST:")
    print(f"  " + "-" * 50)
    n = len(daily_df)
    reverts = int(daily_df['reverted_to_mid'].sum())
    p_value = binomial_pvalue(reverts, n, 0.5, alternative='greater')
    print(f"  H0: Reversion to ON mid = 50%")
    print(f"  Observed: {reverts/n*100:.1f}%")
    print(f"  p-value: {p_value:.4f}")
    if p_value < 0.05:
        print(f"  *** SIGNIFICANT - ON midpoint reversion is REAL ***")
    else:
        print(f"  Not significant at 5% level")


# ═══════════════════════════════════════════════════════════════════════════════
# RESEARCH 4: SESSION CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def analyze_sessions(df: pd.DataFrame) -> dict:
    """
    Analyze session-to-session behavior
    
    Questions:
    - Does Tokyo direction predict London?
    - Does London direction predict NY?
    - Is there momentum or mean-reversion between sessions?
    """
    df = build_sessions(df)
    
    results = {
        'session_data': [],
        'correlations': {},
        'transitions': {}
    }
    
    # Get session returns by date
    session_returns = {}
    
    for date in df['date'].unique():
        day_df = df[df['date'] == date]
        session_returns[date] = {}
        
        for session in ['TOKYO', 'LONDON', 'NY_RTH']:
            sess_df = day_df[day_df['session'] == session]
            if len(sess_df) >= 3:
                ret = (sess_df.iloc[-1]['close'] - sess_df.iloc[0]['open']) / sess_df.iloc[0]['open'] * 100
                high = sess_df['high'].max()
                low = sess_df['low'].min()
                range_pct = (high - low) / sess_df.iloc[0]['open'] * 100
                session_returns[date][session] = {
                    'return': ret,
                    'range': range_pct,
                    'direction': 'UP' if ret > 0 else 'DOWN',
                    'open': sess_df.iloc[0]['open'],
                    'close': sess_df.iloc[-1]['close'],
                    'high': high,
                    'low': low
                }
    
    # Build transition data
    for date, sessions in session_returns.items():
        if 'TOKYO' in sessions and 'LONDON' in sessions and 'NY_RTH' in sessions:
            results['session_data'].append({
                'date': date,
                'tokyo_return': sessions['TOKYO']['return'],
                'tokyo_dir': sessions['TOKYO']['direction'],
                'london_return': sessions['LONDON']['return'],
                'london_dir': sessions['LONDON']['direction'],
                'ny_return': sessions['NY_RTH']['return'],
                'ny_dir': sessions['NY_RTH']['direction'],
                'tokyo_range': sessions['TOKYO']['range'],
                'london_range': sessions['LONDON']['range'],
                'ny_range': sessions['NY_RTH']['range']
            })
    
    session_df = pd.DataFrame(results['session_data'])
    results['session_df'] = session_df
    
    if len(session_df) > 10:
        # Calculate correlations
        results['correlations'] = {
            'tokyo_london': session_df['tokyo_return'].corr(session_df['london_return']),
            'london_ny': session_df['london_return'].corr(session_df['ny_return']),
            'tokyo_ny': session_df['tokyo_return'].corr(session_df['ny_return'])
        }
        
        # Direction transitions
        results['transitions'] = {
            'tokyo_up_london_up': len(session_df[(session_df['tokyo_dir'] == 'UP') & (session_df['london_dir'] == 'UP')]),
            'tokyo_up_london_down': len(session_df[(session_df['tokyo_dir'] == 'UP') & (session_df['london_dir'] == 'DOWN')]),
            'tokyo_down_london_up': len(session_df[(session_df['tokyo_dir'] == 'DOWN') & (session_df['london_dir'] == 'UP')]),
            'tokyo_down_london_down': len(session_df[(session_df['tokyo_dir'] == 'DOWN') & (session_df['london_dir'] == 'DOWN')]),
            'london_up_ny_up': len(session_df[(session_df['london_dir'] == 'UP') & (session_df['ny_dir'] == 'UP')]),
            'london_up_ny_down': len(session_df[(session_df['london_dir'] == 'UP') & (session_df['ny_dir'] == 'DOWN')]),
            'london_down_ny_up': len(session_df[(session_df['london_dir'] == 'DOWN') & (session_df['ny_dir'] == 'UP')]),
            'london_down_ny_down': len(session_df[(session_df['london_dir'] == 'DOWN') & (session_df['ny_dir'] == 'DOWN')])
        }
    
    return results


def print_session_analysis(results: dict):
    """Print session analysis results"""
    print("\n" + "=" * 80)
    print("  RESEARCH 4: SESSION CORRELATION ANALYSIS")
    print("=" * 80)
    
    session_df = results['session_df']
    
    if len(session_df) == 0:
        print("\n  Insufficient session data for analysis")
        return
    
    print(f"\n  Days with all sessions: {len(session_df)}")
    
    # Average returns by session
    print(f"\n  AVERAGE SESSION RETURNS:")
    print(f"  " + "-" * 50)
    print(f"  Tokyo:  {session_df['tokyo_return'].mean():+.3f}% (std: {session_df['tokyo_return'].std():.3f}%)")
    print(f"  London: {session_df['london_return'].mean():+.3f}% (std: {session_df['london_return'].std():.3f}%)")
    print(f"  NY RTH: {session_df['ny_return'].mean():+.3f}% (std: {session_df['ny_return'].std():.3f}%)")
    
    # Correlations
    print(f"\n  RETURN CORRELATIONS:")
    print(f"  " + "-" * 50)
    if results['correlations']:
        print(f"  Tokyo → London:  {results['correlations']['tokyo_london']:+.3f}")
        print(f"  London → NY:     {results['correlations']['london_ny']:+.3f}")
        print(f"  Tokyo → NY:      {results['correlations']['tokyo_ny']:+.3f}")
        
        # Interpret
        for name, corr in results['correlations'].items():
            if abs(corr) > 0.3:
                direction = "MOMENTUM" if corr > 0 else "MEAN REVERSION"
                print(f"    {name}: Suggests {direction} tendency")
    
    # Direction transitions
    print(f"\n  DIRECTION TRANSITIONS:")
    print(f"  " + "-" * 50)
    
    if results['transitions']:
        t = results['transitions']
        total_tokyo = t['tokyo_up_london_up'] + t['tokyo_up_london_down'] + t['tokyo_down_london_up'] + t['tokyo_down_london_down']
        total_london = t['london_up_ny_up'] + t['london_up_ny_down'] + t['london_down_ny_up'] + t['london_down_ny_down']
        
        if total_tokyo > 0:
            tokyo_up_total = t['tokyo_up_london_up'] + t['tokyo_up_london_down']
            tokyo_down_total = t['tokyo_down_london_up'] + t['tokyo_down_london_down']
            
            print(f"\n  TOKYO → LONDON:")
            if tokyo_up_total > 0:
                print(f"    Tokyo UP → London UP: {t['tokyo_up_london_up']/tokyo_up_total*100:.1f}% (n={tokyo_up_total})")
            if tokyo_down_total > 0:
                print(f"    Tokyo DOWN → London UP: {t['tokyo_down_london_up']/tokyo_down_total*100:.1f}% (n={tokyo_down_total})")
        
        if total_london > 0:
            london_up_total = t['london_up_ny_up'] + t['london_up_ny_down']
            london_down_total = t['london_down_ny_up'] + t['london_down_ny_down']
            
            print(f"\n  LONDON → NY:")
            if london_up_total > 0:
                print(f"    London UP → NY UP: {t['london_up_ny_up']/london_up_total*100:.1f}% (n={london_up_total})")
            if london_down_total > 0:
                print(f"    London DOWN → NY UP: {t['london_down_ny_up']/london_down_total*100:.1f}% (n={london_down_total})")
    
    # Statistical tests
    print(f"\n  STATISTICAL TESTS:")
    print(f"  " + "-" * 50)
    
    # Test if London reverses Tokyo
    tokyo_up = session_df[session_df['tokyo_dir'] == 'UP']
    if len(tokyo_up) > 10:
        london_reverses = int((tokyo_up['london_dir'] == 'DOWN').sum())
        p_val = binomial_pvalue(london_reverses, len(tokyo_up), 0.5, alternative='two-sided')
        print(f"  After Tokyo UP, London DOWN: {london_reverses/len(tokyo_up)*100:.1f}% (p={p_val:.4f})")
    
    # Test if NY reverses London
    london_up = session_df[session_df['london_dir'] == 'UP']
    if len(london_up) > 10:
        ny_reverses = int((london_up['ny_dir'] == 'DOWN').sum())
        p_val = binomial_pvalue(ny_reverses, len(london_up), 0.5, alternative='two-sided')
        print(f"  After London UP, NY DOWN: {ny_reverses/len(london_up)*100:.1f}% (p={p_val:.4f})")


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════
def create_research_dashboard(gap_results, ib_results, on_results, session_results):
    """Create research visualization"""
    
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor('white')
    fig.suptitle('ES/SPY Mean Reversion Research Dashboard', fontsize=16, fontweight='bold', y=0.995)
    
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # Gap analysis
    ax1 = fig.add_subplot(gs[0, 0])
    gaps_df = gap_results['gaps_df']
    gap_sizes = gaps_df['gap_pct'].abs()
    fill_rates = []
    sizes = []
    for thresh in [0, 0.1, 0.25, 0.5, 0.75]:
        subset = gaps_df[gaps_df['gap_pct'].abs() >= thresh]
        if len(subset) > 0:
            fill_rates.append(subset['filled'].mean() * 100)
            sizes.append(f'>={thresh}%')
    ax1.bar(sizes, fill_rates, color='steelblue', edgecolor='black')
    ax1.axhline(y=50, color='red', linestyle='--', label='Random (50%)')
    ax1.set_title('Gap Fill Rate by Size', fontsize=11)
    ax1.set_ylabel('Fill Rate %')
    ax1.set_ylim(0, 100)
    ax1.legend()
    
    # Gap distribution
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(gaps_df['gap_pct'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    ax2.axvline(x=0, color='red', linestyle='--')
    ax2.set_title('Gap Size Distribution', fontsize=11)
    ax2.set_xlabel('Gap %')
    
    # IB extension reversion
    ax3 = fig.add_subplot(gs[0, 2])
    if len(ib_results.get('extensions_df', [])) > 0:
        ext_df = ib_results['extensions_df']
        above = ext_df[ext_df['direction'] == 'ABOVE']
        below = ext_df[ext_df['direction'] == 'BELOW']
        
        x = ['Above IB', 'Below IB']
        revert_rates = [
            above['reverted'].mean() * 100 if len(above) > 0 else 0,
            below['reverted'].mean() * 100 if len(below) > 0 else 0
        ]
        bars = ax3.bar(x, revert_rates, color=['green', 'red'], edgecolor='black')
        ax3.axhline(y=50, color='gray', linestyle='--')
        ax3.set_title(f'IB Extension Reversion Rate ({ib_results["ib_minutes"]} min)', fontsize=11)
        ax3.set_ylabel('Reversion %')
        ax3.set_ylim(0, 100)
    
    # Session correlations
    ax4 = fig.add_subplot(gs[1, 0])
    if session_results.get('correlations'):
        corrs = session_results['correlations']
        names = ['Tokyo→London', 'London→NY', 'Tokyo→NY']
        values = [corrs['tokyo_london'], corrs['london_ny'], corrs['tokyo_ny']]
        colors = ['green' if v > 0 else 'red' for v in values]
        ax4.bar(names, values, color=colors, edgecolor='black')
        ax4.axhline(y=0, color='black', linestyle='-')
        ax4.set_title('Session Return Correlations', fontsize=11)
        ax4.set_ylabel('Correlation')
        ax4.set_ylim(-1, 1)
    
    # Session returns distribution
    ax5 = fig.add_subplot(gs[1, 1])
    session_df = session_results.get('session_df')
    if session_df is not None and len(session_df) > 0:
        ax5.boxplot([session_df['tokyo_return'], session_df['london_return'], session_df['ny_return']], 
                    labels=['Tokyo', 'London', 'NY'])
        ax5.axhline(y=0, color='red', linestyle='--')
        ax5.set_title('Session Return Distributions', fontsize=11)
        ax5.set_ylabel('Return %')
    
    # Overnight levels
    ax6 = fig.add_subplot(gs[1, 2])
    if len(on_results.get('daily_df', [])) > 0:
        on_df = on_results['daily_df']
        ax6.scatter(on_df['open_position'], on_df['close_vs_mid'], alpha=0.5, s=20)
        ax6.axhline(y=0, color='red', linestyle='--')
        ax6.axvline(x=0.5, color='gray', linestyle='--')
        ax6.set_title('RTH Close vs ON Mid by Open Position', fontsize=11)
        ax6.set_xlabel('Open Position in ON Range')
        ax6.set_ylabel('Close vs ON Mid (x range)')
    
    # Gap fade returns
    ax7 = fig.add_subplot(gs[2, :2])
    # Calculate cumulative returns from gap fade
    fade_returns = []
    for _, row in gaps_df.iterrows():
        if row['direction'] == 'UP':
            if row['filled']:
                ret = row['gap_pct']
            else:
                ret = (row['open'] - row['close']) / row['open'] * 100
        else:
            if row['filled']:
                ret = abs(row['gap_pct'])
            else:
                ret = (row['close'] - row['open']) / row['open'] * 100
        fade_returns.append(ret)
    
    cum_returns = np.cumsum(fade_returns)
    ax7.plot(cum_returns, 'green', linewidth=1.5)
    ax7.fill_between(range(len(cum_returns)), cum_returns, alpha=0.3, color='green')
    ax7.axhline(y=0, color='black', linestyle='-')
    ax7.set_title('Cumulative Gap Fade Returns (Theoretical)', fontsize=11)
    ax7.set_xlabel('Trade #')
    ax7.set_ylabel('Cumulative Return %')
    
    # Summary stats
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis('off')
    
    summary = f"""
RESEARCH SUMMARY
================

GAP FADE:
  Fill Rate: {gaps_df['filled'].mean()*100:.1f}%
  Avg Gap: {gaps_df['gap_pct'].abs().mean():.2f}%
  Days: {len(gaps_df)}

IB FADE ({ib_results['ib_minutes']} min):
  Extension Days: {ib_results['ib_df']['extended_above'].sum() + ib_results['ib_df']['extended_below'].sum()}
  Days: {len(ib_results['ib_df'])}

O/N REVERSION:
  Mid Touch Rate: {on_results['daily_df']['tested_on_mid'].mean()*100:.1f}%
  Days: {len(on_results['daily_df'])}

SESSIONS:
  Tokyo→London corr: {session_results['correlations'].get('tokyo_london', 0):.3f}
  London→NY corr: {session_results['correlations'].get('london_ny', 0):.3f}
"""
    ax8.text(0.05, 0.95, summary, transform=ax8.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#E8F4FD', alpha=0.9))
    
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def run_research():
    """Run all research analyses"""
    print("\n" + "=" * 80)
    print("  ES/SPY MEAN REVERSION RESEARCH SYSTEM")
    print("=" * 80)
    
    # Fetch data
    print("\n[1/6] FETCHING DAILY DATA...")
    df_daily = fetch_daily_data(days=730)
    
    print("\n[2/6] FETCHING INTRADAY DATA...")
    df_intraday = fetch_intraday_data(days=365, bar_minutes=5)
    
    if df_daily is None or df_intraday is None:
        print("  ERROR: Failed to fetch data")
        return None
    
    # Research 1: Gap Analysis
    print("\n[3/6] ANALYZING GAPS...")
    gap_results = analyze_gaps(df_daily)
    print_gap_analysis(gap_results)
    
    # Research 2: IB Analysis
    print("\n[4/6] ANALYZING INITIAL BALANCE...")
    ib_results = analyze_initial_balance(df_intraday, ib_minutes=30)
    print_ib_analysis(ib_results)
    
    # Also test 60-min IB
    ib_results_60 = analyze_initial_balance(df_intraday, ib_minutes=60)
    print_ib_analysis(ib_results_60)
    
    # Research 3: Overnight Levels
    print("\n[5/6] ANALYZING OVERNIGHT LEVELS...")
    on_results = analyze_overnight_levels(df_intraday)
    print_overnight_analysis(on_results)
    
    # Research 4: Session Correlations
    print("\n[6/6] ANALYZING SESSION CORRELATIONS...")
    session_results = analyze_sessions(df_intraday)
    print_session_analysis(session_results)
    
    # Create visualization
    print("\n  Generating research dashboard...")
    fig = create_research_dashboard(gap_results, ib_results, on_results, session_results)
    path = os.path.join(os.path.expanduser('~'), 'Downloads', 'es_research_v1.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {path}")
    
    # Final summary
    print("\n" + "=" * 80)
    print("  RESEARCH CONCLUSIONS")
    print("=" * 80)
    
    print("""
  Based on the statistical analysis above, identify which hypotheses show:
  
  1. Statistical significance (p < 0.05)
  2. Sufficient sample size (n > 50)
  3. Meaningful effect size (>5% edge over random)
  4. Consistency (works in both directions)
  
  NEXT STEPS:
  - If GAP FADE shows edge → Build gap fade backtest with stops/targets
  - If IB FADE shows edge → Build IB extension fade strategy
  - If O/N REVERSION shows edge → Build overnight level fade strategy
  - If SESSION CORRELATION shows edge → Build session-based entry timing
  
  Only proceed to strategy implementation for hypotheses that pass all 4 criteria.
""")
    
    try:
        plt.show()
    except:
        pass
    
    return {
        'gap_results': gap_results,
        'ib_results': ib_results,
        'on_results': on_results,
        'session_results': session_results
    }


if __name__ == "__main__":
    print("""
================================================================================

  ███████╗███████╗    ██████╗ ███████╗███████╗███████╗ █████╗ ██████╗  ██████╗██╗  ██╗
  ██╔════╝██╔════╝    ██╔══██╗██╔════╝██╔════╝██╔════╝██╔══██╗██╔══██╗██╔════╝██║  ██║
  █████╗  ███████╗    ██████╔╝█████╗  ███████╗█████╗  ███████║██████╔╝██║     ███████║
  ██╔══╝  ╚════██║    ██╔══██╗██╔══╝  ╚════██║██╔══╝  ██╔══██║██╔══██╗██║     ██╔══██║
  ███████╗███████║    ██║  ██║███████╗███████║███████╗██║  ██║██║  ██║╚██████╗██║  ██║
  ╚══════╝╚══════╝    ╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝

              ES/SPY MEAN REVERSION RESEARCH v1.0
              
  Research Hypotheses:
    1. Gap Fade - Do overnight gaps fill?
    2. IB Fade - Do extensions beyond Initial Balance revert?
    3. O/N Reversion - Does RTH revert to overnight midpoint?
    4. Session Correlation - Tokyo→London→NY relationships?
    
  This is RESEARCH, not trading.
  We measure probabilities BEFORE building strategies.
    
================================================================================

  Press Enter to run research...
""")
    input()
    run_research()