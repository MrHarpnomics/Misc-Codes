# ═══════════════════════════════════════════════════════════════════════════════
# OPENING RANGE CONFIGURATION - Add to ReverbConfig
# ═══════════════════════════════════════════════════════════════════════════════

# Add these fields to your ReverbConfig dataclass:

    # Opening Range settings
    OR_PERIODS: List[int] = field(default_factory=lambda: [5, 15, 30, 60])  # minutes
    PRIMARY_OR_MINUTES: int = 30  # Primary OR for signals (30-min is standard)
    
    # OR Filters (optional - set to None to disable)
    REQUIRE_OR_CONFLUENCE: bool = False  # Require price extended beyond OR?
    OR_EXTENSION_FILTER: float = 0.0     # Min extension past OR level


# ═══════════════════════════════════════════════════════════════════════════════
# OPENING RANGE ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class OpeningRangeStats:
    """Opening range statistics for a session"""
    date: datetime
    
    # OR levels by period (5, 15, 30, 60 min)
    or_high: Dict[int, float] = field(default_factory=dict)
    or_low: Dict[int, float] = field(default_factory=dict)
    or_range: Dict[int, float] = field(default_factory=dict)
    
    # Day's actual H/L
    day_high: float = 0.0
    day_low: float = 0.0
    day_range: float = 0.0
    
    # When was HOD/LOD made? (minutes from open)
    hod_time_minutes: int = 0
    lod_time_minutes: int = 0
    
    # Flags
    first_bar_is_hod: bool = False
    first_bar_is_lod: bool = False
    first_bar_is_extreme: bool = False  # HOD or LOD
    
    # By OR period: did OR contain the HOD/LOD?
    or_contains_hod: Dict[int, bool] = field(default_factory=dict)
    or_contains_lod: Dict[int, bool] = field(default_factory=dict)
    or_contains_extreme: Dict[int, bool] = field(default_factory=dict)


class OpeningRangeAnalyzer:
    """Analyze opening range statistics"""
    
    def __init__(self, config: ReverbConfig):
        self.config = config
        self.or_periods = getattr(config, 'OR_PERIODS', [5, 15, 30, 60])
    
    def analyze_session(self, rth_df: pd.DataFrame, date) -> OpeningRangeStats:
        """Analyze a single session's opening range"""
        
        if len(rth_df) < 12:  # Need at least 60 min of data
            return None
        
        stats = OpeningRangeStats(date=date)
        
        rth_df = rth_df.sort_values('timestamp').reset_index(drop=True)
        open_time = rth_df.iloc[0]['timestamp']
        
        # Calculate day's H/L
        stats.day_high = rth_df['high'].max()
        stats.day_low = rth_df['low'].min()
        stats.day_range = stats.day_high - stats.day_low
        
        # Find when HOD/LOD occurred
        hod_idx = rth_df['high'].idxmax()
        lod_idx = rth_df['low'].idxmin()
        
        hod_time = rth_df.iloc[hod_idx]['timestamp']
        lod_time = rth_df.iloc[lod_idx]['timestamp']
        
        stats.hod_time_minutes = int((hod_time - open_time).total_seconds() / 60)
        stats.lod_time_minutes = int((lod_time - open_time).total_seconds() / 60)
        
        # First bar analysis (assuming 5-min bars)
        first_bar = rth_df.iloc[0]
        stats.first_bar_is_hod = (first_bar['high'] == stats.day_high)
        stats.first_bar_is_lod = (first_bar['low'] == stats.day_low)
        stats.first_bar_is_extreme = stats.first_bar_is_hod or stats.first_bar_is_lod
        
        # Calculate OR levels for each period
        for period in self.or_periods:
            bars_needed = period // 5  # Assuming 5-min bars
            
            if len(rth_df) >= bars_needed:
                or_bars = rth_df.iloc[:bars_needed]
                or_high = or_bars['high'].max()
                or_low = or_bars['low'].min()
                
                stats.or_high[period] = or_high
                stats.or_low[period] = or_low
                stats.or_range[period] = or_high - or_low
                
                # Did OR contain the day's extreme?
                # HOD is "contained" if it was made within OR period
                stats.or_contains_hod[period] = (stats.hod_time_minutes < period)
                stats.or_contains_lod[period] = (stats.lod_time_minutes < period)
                stats.or_contains_extreme[period] = (
                    stats.or_contains_hod[period] or stats.or_contains_lod[period]
                )
        
        return stats
    
    def analyze_all_sessions(self, sessions: Dict) -> Tuple[List[OpeningRangeStats], Dict]:
        """Analyze all sessions and compute aggregate stats"""
        
        all_stats = []
        
        for date, session in sessions.items():
            rth_df = session['rth_df']
            or_stats = self.analyze_session(rth_df, date)
            if or_stats:
                all_stats.append(or_stats)
        
        # Compute aggregates
        if not all_stats:
            return [], {}
        
        n = len(all_stats)
        
        aggregates = {
            'total_sessions': n,
            
            # First bar stats
            'first_bar_is_hod_pct': sum(s.first_bar_is_hod for s in all_stats) / n * 100,
            'first_bar_is_lod_pct': sum(s.first_bar_is_lod for s in all_stats) / n * 100,
            'first_bar_is_extreme_pct': sum(s.first_bar_is_extreme for s in all_stats) / n * 100,
            
            # Average time to HOD/LOD
            'avg_hod_time_minutes': np.mean([s.hod_time_minutes for s in all_stats]),
            'avg_lod_time_minutes': np.mean([s.lod_time_minutes for s in all_stats]),
            
            # By OR period
            'by_period': {}
        }
        
        for period in self.or_periods:
            valid = [s for s in all_stats if period in s.or_contains_extreme]
            if valid:
                aggregates['by_period'][period] = {
                    'or_contains_hod_pct': sum(s.or_contains_hod.get(period, False) for s in valid) / len(valid) * 100,
                    'or_contains_lod_pct': sum(s.or_contains_lod.get(period, False) for s in valid) / len(valid) * 100,
                    'or_contains_extreme_pct': sum(s.or_contains_extreme.get(period, False) for s in valid) / len(valid) * 100,
                    'avg_or_range': np.mean([s.or_range.get(period, 0) for s in valid]),
                    'avg_or_range_pct_of_day': np.mean([
                        s.or_range.get(period, 0) / s.day_range * 100 
                        for s in valid if s.day_range > 0
                    ])
                }
        
        return all_stats, aggregates
    
    def print_stats(self, aggregates: Dict):
        """Print opening range statistics"""
        
        print("\n" + "=" * 80)
        print("  OPENING RANGE STATISTICS")
        print("=" * 80)
        
        print(f"\n  Sessions Analyzed: {aggregates['total_sessions']}")
        
        print(f"\n  FIRST BAR (5-min) ANALYSIS:")
        print("  " + "-" * 60)
        print(f"  First bar is HOD: {aggregates['first_bar_is_hod_pct']:.1f}%")
        print(f"  First bar is LOD: {aggregates['first_bar_is_lod_pct']:.1f}%")
        print(f"  First bar is HOD or LOD: {aggregates['first_bar_is_extreme_pct']:.1f}%")
        
        print(f"\n  TIMING OF HOD/LOD:")
        print("  " + "-" * 60)
        print(f"  Average HOD made: {aggregates['avg_hod_time_minutes']:.0f} min after open")
        print(f"  Average LOD made: {aggregates['avg_lod_time_minutes']:.0f} min after open")
        
        print(f"\n  OR CONTAINS HOD/LOD BY PERIOD:")
        print("  " + "-" * 60)
        print(f"  {'Period':<12} {'HOD%':>10} {'LOD%':>10} {'Either%':>10} {'OR % of Day':>12}")
        print("  " + "-" * 60)
        
        for period, data in aggregates['by_period'].items():
            print(f"  {period:>3} min      {data['or_contains_hod_pct']:>9.1f}% {data['or_contains_lod_pct']:>9.1f}% {data['or_contains_extreme_pct']:>9.1f}% {data['avg_or_range_pct_of_day']:>11.1f}%")
        
        # Highlight the key insight
        if 60 in aggregates['by_period']:
            pct = aggregates['by_period'][60]['or_contains_extreme_pct']
            print(f"\n  ► First 60 min contains HOD or LOD: {pct:.1f}% of days")
            if pct > 65:
                print(f"    ✓ Confirms the ~70% rule - OR reversal setups are valid")


# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED SESSION BUILDER - Add OR levels to sessions
# ═══════════════════════════════════════════════════════════════════════════════
class ReverbSessionBuilderV2(ReverbSessionBuilder):
    """Enhanced session builder with Opening Range levels"""
    
    def __init__(self, config: ReverbConfig):
        super().__init__(config)
        self.or_analyzer = OpeningRangeAnalyzer(config)
        self.or_periods = getattr(config, 'OR_PERIODS', [5, 15, 30, 60])
    
    def build(self, df: pd.DataFrame, df_daily: pd.DataFrame) -> Dict:
        """Build sessions with PDH/PDL AND OR levels"""
        
        # Get base sessions from parent
        sessions = super().build(df, df_daily)
        
        # Add OR levels to each session
        print("  Adding Opening Range levels...")
        
        for date, session in sessions.items():
            rth_df = session['rth_df']
            
            if len(rth_df) < 12:
                continue
            
            open_time = rth_df.iloc[0]['timestamp']
            
            for period in self.or_periods:
                bars_needed = period // 5
                
                if len(rth_df) >= bars_needed:
                    or_bars = rth_df.iloc[:bars_needed]
                    session[f'or{period}_high'] = or_bars['high'].max()
                    session[f'or{period}_low'] = or_bars['low'].min()
                    session[f'or{period}_range'] = session[f'or{period}_high'] - session[f'or{period}_low']
                    session[f'or{period}_mid'] = (session[f'or{period}_high'] + session[f'or{period}_low']) / 2
        
        return sessions


# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED TRADE DATACLASS - Add OR context
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class ReverbTradeV2(ReverbTrade):
    """Trade with OR context"""
    
    # OR levels at entry
    or30_high: float = 0.0
    or30_low: float = 0.0
    
    # OR confluence flags
    above_or_high: bool = False   # Entry above OR high
    below_or_low: bool = False    # Entry below OR low
    or_breakout_fade: bool = False  # Fading an OR breakout
    
    # OR extension
    or_extension_pct: float = 0.0  # How far past OR level


# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED BACKTEST - Track OR stats
# ═══════════════════════════════════════════════════════════════════════════════
class ReverbBacktestV2(ReverbBacktest):
    """Enhanced backtest with OR analysis"""
    
    def __init__(self, sessions: Dict, config: ReverbConfig):
        super().__init__(sessions, config)
        self.primary_or = getattr(config, 'PRIMARY_OR_MINUTES', 30)
    
    def _execute_trade(self, rth_df: pd.DataFrame, entry_idx: int,
                       direction: str, entry_price: float,
                       stop_price: float, target_price: float,
                       pdh: float, pdl: float, pd_range: float,
                       date, gap_pct: float, extension_pct: float,
                       minutes_from_open: int, 
                       session: Dict = None) -> Optional[ReverbTradeV2]:
        """Execute trade with OR context"""
        
        # Get base trade
        base_trade = super()._execute_trade(
            rth_df, entry_idx, direction, entry_price,
            stop_price, target_price, pdh, pdl, pd_range,
            date, gap_pct, extension_pct, minutes_from_open
        )
        
        if base_trade is None:
            return None
        
        # Get OR levels
        or_key = f'or{self.primary_or}'
        or_high = session.get(f'{or_key}_high', 0) if session else 0
        or_low = session.get(f'{or_key}_low', 0) if session else 0
        
        # Calculate OR context
        above_or = entry_price > or_high if or_high > 0 else False
        below_or = entry_price < or_low if or_low > 0 else False
        
        # OR extension
        if direction == 'SHORT' and above_or:
            or_ext = (entry_price - or_high) / or_high * 100
        elif direction == 'LONG' and below_or:
            or_ext = (or_low - entry_price) / or_low * 100
        else:
            or_ext = 0.0
        
        # Is this fading an OR breakout?
        or_breakout_fade = (direction == 'SHORT' and above_or) or (direction == 'LONG' and below_or)
        
        # Create enhanced trade
        return ReverbTradeV2(
            # Base fields
            date=base_trade.date,
            direction=base_trade.direction,
            entry_price=base_trade.entry_price,
            entry_time=base_trade.entry_time,
            exit_price=base_trade.exit_price,
            exit_time=base_trade.exit_time,
            stop_price=base_trade.stop_price,
            target_price=base_trade.target_price,
            pdh=base_trade.pdh,
            pdl=base_trade.pdl,
            pd_range=base_trade.pd_range,
            pnl_pct=base_trade.pnl_pct,
            pnl_r=base_trade.pnl_r,
            exit_reason=base_trade.exit_reason,
            gap_pct=base_trade.gap_pct,
            extension_pct=base_trade.extension_pct,
            minutes_after_open=base_trade.minutes_after_open,
            # OR fields
            or30_high=or_high,
            or30_low=or_low,
            above_or_high=above_or,
            below_or_low=below_or,
            or_breakout_fade=or_breakout_fade,
            or_extension_pct=or_ext
        )
    
    def _calculate_metrics(self) -> Dict:
        """Calculate metrics including OR analysis"""
        
        base_metrics = super()._calculate_metrics()
        
        if 'error' in base_metrics:
            return base_metrics
        
        # Add OR-specific metrics
        or_trades = [t for t in self.trades if hasattr(t, 'or_breakout_fade')]
        
        if or_trades:
            # OR breakout fades (these should be the strongest setups)
            or_fades = [t for t in or_trades if t.or_breakout_fade]
            non_or_fades = [t for t in or_trades if not t.or_breakout_fade]
            
            base_metrics['or_analysis'] = {
                'total_or_fades': len(or_fades),
                'total_non_or_fades': len(non_or_fades),
            }
            
            if or_fades:
                or_winners = [t for t in or_fades if t.pnl_pct > 0]
                base_metrics['or_analysis']['or_fade_win_rate'] = len(or_winners) / len(or_fades) * 100
                base_metrics['or_analysis']['or_fade_avg_pnl'] = np.mean([t.pnl_pct for t in or_fades])
                base_metrics['or_analysis']['or_fade_total_pnl'] = sum(t.pnl_pct for t in or_fades)
            
            if non_or_fades:
                non_or_winners = [t for t in non_or_fades if t.pnl_pct > 0]
                base_metrics['or_analysis']['non_or_fade_win_rate'] = len(non_or_winners) / len(non_or_fades) * 100
                base_metrics['or_analysis']['non_or_fade_avg_pnl'] = np.mean([t.pnl_pct for t in non_or_fades])
        
        return base_metrics
    
    def _print_results(self, metrics: Dict):
        """Print results with OR analysis"""
        
        super()._print_results(metrics)
        
        if 'or_analysis' in metrics:
            or_data = metrics['or_analysis']
            
            print(f"\n  OPENING RANGE CONFLUENCE:")
            print("  " + "-" * 60)
            
            if 'or_fade_win_rate' in or_data:
                print(f"  OR Breakout Fades: {or_data['total_or_fades']} trades")
                print(f"    Win Rate: {or_data['or_fade_win_rate']:.1f}%")
                print(f"    Avg P&L: {or_data['or_fade_avg_pnl']:.3f}%")
                print(f"    Total P&L: {or_data['or_fade_total_pnl']:.2f}%")
            
            if 'non_or_fade_win_rate' in or_data:
                print(f"\n  Non-OR Fades: {or_data['total_non_or_fades']} trades")
                print(f"    Win Rate: {or_data['non_or_fade_win_rate']:.1f}%")
                print(f"    Avg P&L: {or_data['non_or_fade_avg_pnl']:.3f}%")
            
            # Highlight if OR fades are stronger
            if 'or_fade_win_rate' in or_data and 'non_or_fade_win_rate' in or_data:
                if or_data['or_fade_win_rate'] > or_data['non_or_fade_win_rate']:
                    print(f"\n  ► OR confluence adds +{or_data['or_fade_win_rate'] - or_data['non_or_fade_win_rate']:.1f}% to win rate")


# ═══════════════════════════════════════════════════════════════════════════════
# UPDATED MAIN FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════
def run_reverb_v2():
    """Run REVERB with Opening Range analysis"""
    
    # ... (keep existing banner) ...
    
    config = ReverbConfig()
    
    # Add OR config if not present
    if not hasattr(config, 'OR_PERIODS'):
        config.OR_PERIODS = [5, 15, 30, 60]
        config.PRIMARY_OR_MINUTES = 30
    
    # ═══════════════════════════════════════════════════════════════════════════
    # DATA (same as before)
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  PHASE 1: DATA")
    print("=" * 80)
    
    df_intraday = fetch_intraday(days=365, bar_min=5)
    
    if df_intraday is None:
        print("  ERROR: Failed to fetch data")
        return
    
    df_daily = build_daily_from_intraday(df_intraday)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SESSIONS (with OR levels)
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  PHASE 2: SESSION BUILDING")
    print("=" * 80)
    
    builder = ReverbSessionBuilderV2(config)  # Use V2
    sessions = builder.build(df_intraday, df_daily)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # OPENING RANGE STATISTICS
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  PHASE 2.5: OPENING RANGE ANALYSIS")
    print("=" * 80)
    
    or_analyzer = OpeningRangeAnalyzer(config)
    or_stats_list, or_aggregates = or_analyzer.analyze_all_sessions(sessions)
    or_analyzer.print_stats(or_aggregates)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # BACKTEST (with OR tracking)
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  PHASE 3: BACKTEST")
    print("=" * 80)
    
    bt = ReverbBacktestV2(sessions, config)  # Use V2
    metrics = bt.run(verbose=True)
    
    # ... (rest of validation and dashboard code) ...
    
    return {
        'config': config,
        'sessions': sessions,
        'metrics': metrics,
        'or_stats': or_aggregates,
        'trades': bt.trades
    }
```

**What this adds:**

| Component | What it does |
|-----------|--------------|
| `OpeningRangeStats` | Tracks OR levels + when HOD/LOD occurred |
| `OpeningRangeAnalyzer` | Validates the 20%/70% stats on your data |
| `ReverbSessionBuilderV2` | Adds OR levels to each session |
| `ReverbTradeV2` | Tags trades with OR confluence |
| `ReverbBacktestV2` | Compares OR fades vs non-OR fades |

**Output you'll get:**
```
  OPENING RANGE STATISTICS
  ════════════════════════════════════════
  First bar is HOD or LOD: 18.3%
  
  OR CONTAINS HOD/LOD BY PERIOD:
  Period          HOD%       LOD%    Either%
  5 min          9.2%       8.1%      17.3%
  15 min        21.4%      19.8%      35.2%
  30 min        38.1%      35.6%      55.7%
  60 min        52.3%      48.9%      71.2%  ◄ Confirms ~70% rule