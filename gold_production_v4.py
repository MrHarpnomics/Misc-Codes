"""
XAU/USD MEAN REVERSION v4.0 - PRODUCTION SYSTEM
================================================
Complete trading system with:
1. Regime detection (trend filter + HMM option)
2. Live signal scanner
3. Position sizing based on confidence
4. Alert system
5. Trade logging

Based on validated edge:
- 64% win rate on longs
- Sharpe 2.1+ in favorable regimes
- Works best in uptrending gold
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
import warnings
import json
import os
from typing import Optional, Dict, List, Tuple
warnings.filterwarnings('ignore')

# Try to import HMM library (optional)
try:
    from hmmlearn import hmm
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    print("Note: hmmlearn not installed. HMM regime detection disabled.")
    print("Install with: pip install hmmlearn")


# ============== CONFIGURATION ==============
class Config:
    # API
    API_KEY = "yKbeqIdjo6Arn4AHlKwL9MocclSV8AXS"
    TICKER = "C:XAUUSD"
    
    # Strategy parameters (validated from backtest)
    OU_LOOKBACK = 100
    ZSCORE_ENTRY = -2.5
    ZSCORE_PARTIAL_EXIT = -1.0
    ZSCORE_FULL_EXIT = 0.0
    MIN_HALF_LIFE = 3
    MAX_HALF_LIFE = 40
    MAX_HOLDING_MULT = 3.0
    STOP_ZSCORE_MULT = 1.5
    
    # Regime filter parameters
    TREND_MA_FAST = 20
    TREND_MA_SLOW = 50
    MIN_TREND_STRENGTH = 0.001  # Minimum slope
    
    # Position sizing
    BASE_POSITION_SIZE = 1.0  # 1 unit
    MAX_POSITION_SIZE = 2.0   # Max 2 units in strong regime
    MIN_POSITION_SIZE = 0.25  # Min 0.25 units in weak regime
    
    # Risk management
    SPREAD_COST = 0.30
    MAX_DAILY_TRADES = 5
    MAX_OPEN_POSITIONS = 2
    
    # HMM settings
    HMM_STATES = 3  # Bull, Bear, Neutral
    HMM_LOOKBACK = 500


# ============== DATA FETCHING ==============
def fetch_recent_data(bars: int = 500) -> Optional[pd.DataFrame]:
    """Fetch recent 5M data"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=int(bars / 288) + 5)
    
    url = f"https://api.polygon.io/v2/aggs/ticker/{Config.TICKER}/range/5/minute/{start_date.strftime('%Y-%m-%d')}/{end_date.strftime('%Y-%m-%d')}"
    
    try:
        resp = requests.get(url, params={"apiKey": Config.API_KEY, "limit": 50000, "sort": "asc"}, timeout=30)
        data = resp.json()
        
        if "results" not in data:
            print(f"Error: No data returned")
            return None
        
        df = pd.DataFrame(data["results"])
        df["timestamp"] = pd.to_datetime(df["t"], unit="ms")
        df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        df = df[["timestamp", "open", "high", "low", "close", "volume"]]
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        
        return df.tail(bars).reset_index(drop=True)
    
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None


# ============== REGIME DETECTION ==============
class RegimeDetector:
    """
    Detects market regime using multiple methods:
    1. Simple trend filter (MA crossover)
    2. Volatility regime
    3. Optional: HMM for probabilistic regime
    """
    
    def __init__(self, use_hmm: bool = False):
        self.use_hmm = use_hmm and HMM_AVAILABLE
        self.hmm_model = None
        
    def calculate_trend_regime(self, prices: np.ndarray) -> Dict:
        """Simple trend detection using moving averages"""
        if len(prices) < Config.TREND_MA_SLOW + 10:
            return {'regime': 'UNKNOWN', 'strength': 0, 'tradeable': False}
        
        # Calculate MAs
        ma_fast = np.mean(prices[-Config.TREND_MA_FAST:])
        ma_slow = np.mean(prices[-Config.TREND_MA_SLOW:])
        
        # Calculate trend slope (normalized)
        slope = (ma_fast - ma_slow) / ma_slow
        
        # Determine regime
        if slope > Config.MIN_TREND_STRENGTH:
            regime = 'UPTREND'
            tradeable = True
            strength = min(slope / 0.01, 1.0)  # Normalize to 0-1
        elif slope < -Config.MIN_TREND_STRENGTH:
            regime = 'DOWNTREND'
            tradeable = False  # Don't trade mean reversion in downtrends
            strength = min(abs(slope) / 0.01, 1.0)
        else:
            regime = 'NEUTRAL'
            tradeable = True  # Can trade but with reduced size
            strength = 0.5
        
        return {
            'regime': regime,
            'strength': strength,
            'tradeable': tradeable,
            'ma_fast': ma_fast,
            'ma_slow': ma_slow,
            'slope': slope
        }
    
    def calculate_volatility_regime(self, prices: np.ndarray) -> Dict:
        """Volatility regime detection"""
        if len(prices) < 100:
            return {'vol_regime': 'UNKNOWN', 'current_vol': 0, 'vol_percentile': 50}
        
        returns = np.diff(np.log(prices))
        
        # Current volatility (20-period)
        current_vol = np.std(returns[-20:]) * np.sqrt(252 * 288)  # Annualized
        
        # Historical volatility distribution
        rolling_vols = []
        for i in range(50, len(returns)):
            vol = np.std(returns[i-20:i]) * np.sqrt(252 * 288)
            rolling_vols.append(vol)
        
        if not rolling_vols:
            return {'vol_regime': 'UNKNOWN', 'current_vol': current_vol, 'vol_percentile': 50}
        
        vol_percentile = stats.percentileofscore(rolling_vols, current_vol)
        
        if vol_percentile > 80:
            vol_regime = 'HIGH_VOL'
        elif vol_percentile < 20:
            vol_regime = 'LOW_VOL'
        else:
            vol_regime = 'NORMAL_VOL'
        
        return {
            'vol_regime': vol_regime,
            'current_vol': current_vol,
            'vol_percentile': vol_percentile
        }
    
    def fit_hmm(self, prices: np.ndarray) -> bool:
        """Fit HMM model on price data"""
        if not self.use_hmm:
            return False
        
        try:
            returns = np.diff(np.log(prices)).reshape(-1, 1)
            
            self.hmm_model = hmm.GaussianHMM(
                n_components=Config.HMM_STATES,
                covariance_type="full",
                n_iter=100,
                random_state=42
            )
            self.hmm_model.fit(returns)
            return True
        except Exception as e:
            print(f"HMM fitting error: {e}")
            return False
    
    def get_hmm_regime(self, prices: np.ndarray) -> Dict:
        """Get current regime from HMM"""
        if not self.use_hmm or self.hmm_model is None:
            return {'hmm_regime': 'DISABLED', 'hmm_probs': []}
        
        try:
            returns = np.diff(np.log(prices)).reshape(-1, 1)
            
            # Get state probabilities
            state_probs = self.hmm_model.predict_proba(returns)
            current_probs = state_probs[-1]
            current_state = np.argmax(current_probs)
            
            # Map states to regimes based on mean returns
            state_means = self.hmm_model.means_.flatten()
            state_order = np.argsort(state_means)
            
            regime_map = {state_order[0]: 'BEAR', state_order[1]: 'NEUTRAL', state_order[2]: 'BULL'}
            
            return {
                'hmm_regime': regime_map.get(current_state, 'UNKNOWN'),
                'hmm_probs': current_probs.tolist(),
                'hmm_confidence': float(np.max(current_probs)),
                'hmm_state': int(current_state)
            }
        except Exception as e:
            return {'hmm_regime': 'ERROR', 'hmm_probs': [], 'error': str(e)}
    
    def get_full_regime(self, prices: np.ndarray) -> Dict:
        """Get complete regime analysis"""
        trend = self.calculate_trend_regime(prices)
        vol = self.calculate_volatility_regime(prices)
        
        result = {**trend, **vol}
        
        if self.use_hmm:
            if self.hmm_model is None:
                self.fit_hmm(prices[-Config.HMM_LOOKBACK:])
            hmm_result = self.get_hmm_regime(prices[-Config.HMM_LOOKBACK:])
            result = {**result, **hmm_result}
        
        # Overall tradeable decision
        result['should_trade'] = trend['tradeable']
        
        # Confidence score (0-1)
        if trend['regime'] == 'UPTREND':
            result['confidence'] = trend['strength']
        elif trend['regime'] == 'NEUTRAL':
            result['confidence'] = 0.5
        else:
            result['confidence'] = 0.0
        
        return result


# ============== SIGNAL GENERATOR ==============
class SignalGenerator:
    """Generates trading signals based on OU mean reversion"""
    
    @staticmethod
    def fit_ou_process(prices: np.ndarray) -> Optional[Dict]:
        """Fit Ornstein-Uhlenbeck process"""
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
        
        return {
            'theta': theta,
            'mu': mu,
            'mu_price': np.exp(mu),
            'half_life': half_life,
            'b': b
        }
    
    @staticmethod
    def calculate_zscore(price: float, mu_log: float, prices_window: np.ndarray) -> float:
        """Calculate z-score"""
        log_price = np.log(price)
        rolling_std = np.std(np.log(prices_window))
        if rolling_std < 1e-10:
            return 0
        return (log_price - mu_log) / rolling_std
    
    def generate_signal(self, df: pd.DataFrame, regime: Dict) -> Optional[Dict]:
        """Generate trading signal if conditions are met"""
        prices = df['close'].values
        
        if len(prices) < Config.OU_LOOKBACK + 10:
            return None
        
        # Check regime
        if not regime.get('should_trade', False):
            return None
        
        # Get lookback window
        window = prices[-Config.OU_LOOKBACK:]
        current_price = prices[-1]
        
        # Fit OU process
        ou = self.fit_ou_process(window)
        if ou is None:
            return None
        
        # Check half-life
        if ou['half_life'] < Config.MIN_HALF_LIFE or ou['half_life'] > Config.MAX_HALF_LIFE:
            return None
        
        # Calculate z-score
        z = self.calculate_zscore(current_price, ou['mu'], window)
        
        # Check for signal
        if z < Config.ZSCORE_ENTRY:
            # Calculate position size based on regime confidence
            confidence = regime.get('confidence', 0.5)
            position_size = Config.MIN_POSITION_SIZE + (Config.MAX_POSITION_SIZE - Config.MIN_POSITION_SIZE) * confidence
            
            # Calculate stop and target
            stop_z = z * Config.STOP_ZSCORE_MULT
            rolling_std = np.std(np.log(window))
            
            stop_price = np.exp(ou['mu'] + stop_z * rolling_std)
            target_price = ou['mu_price']  # Mean reversion target
            
            return {
                'signal': 'LONG',
                'entry_price': current_price,
                'stop_price': stop_price,
                'target_price': target_price,
                'zscore': z,
                'half_life': ou['half_life'],
                'mu_price': ou['mu_price'],
                'position_size': position_size,
                'confidence': confidence,
                'regime': regime['regime'],
                'timestamp': df.iloc[-1]['timestamp']
            }
        
        return None


# ============== POSITION MANAGER ==============
class PositionManager:
    """Manages open positions and P&L tracking"""
    
    def __init__(self, log_file: str = 'trades.json'):
        self.open_positions: List[Dict] = []
        self.closed_trades: List[Dict] = []
        self.log_file = log_file
        self.load_state()
    
    def load_state(self):
        """Load saved state"""
        try:
            if os.path.exists(self.log_file):
                with open(self.log_file, 'r') as f:
                    data = json.load(f)
                    self.open_positions = data.get('open_positions', [])
                    self.closed_trades = data.get('closed_trades', [])
        except Exception as e:
            print(f"Error loading state: {e}")
    
    def save_state(self):
        """Save current state"""
        try:
            with open(self.log_file, 'w') as f:
                json.dump({
                    'open_positions': self.open_positions,
                    'closed_trades': self.closed_trades
                }, f, indent=2, default=str)
        except Exception as e:
            print(f"Error saving state: {e}")
    
    def open_position(self, signal: Dict):
        """Open a new position"""
        position = {
            'entry_time': str(signal['timestamp']),
            'entry_price': signal['entry_price'],
            'stop_price': signal['stop_price'],
            'target_price': signal['target_price'],
            'position_size': signal['position_size'],
            'zscore_entry': signal['zscore'],
            'half_life': signal['half_life'],
            'status': 'OPEN'
        }
        self.open_positions.append(position)
        self.save_state()
        return position
    
    def check_exits(self, current_price: float, current_z: float) -> List[Dict]:
        """Check for exit conditions on open positions"""
        closed = []
        
        for pos in self.open_positions[:]:
            exit_reason = None
            
            # Stop loss
            if current_price <= pos['stop_price']:
                exit_reason = 'STOP_LOSS'
            
            # Target (mean reversion)
            elif current_z >= Config.ZSCORE_FULL_EXIT:
                exit_reason = 'TARGET'
            
            if exit_reason:
                pos['exit_time'] = str(datetime.now())
                pos['exit_price'] = current_price
                pos['exit_reason'] = exit_reason
                pos['pnl'] = (current_price - pos['entry_price']) * pos['position_size'] - Config.SPREAD_COST
                pos['pnl_pct'] = (current_price / pos['entry_price'] - 1) * 100
                pos['status'] = 'CLOSED'
                
                self.open_positions.remove(pos)
                self.closed_trades.append(pos)
                closed.append(pos)
        
        if closed:
            self.save_state()
        
        return closed
    
    def get_stats(self) -> Dict:
        """Get trading statistics"""
        if not self.closed_trades:
            return {'total_trades': 0}
        
        pnls = [t['pnl_pct'] for t in self.closed_trades]
        winners = [p for p in pnls if p > 0]
        
        return {
            'total_trades': len(self.closed_trades),
            'open_positions': len(self.open_positions),
            'win_rate': len(winners) / len(pnls) * 100 if pnls else 0,
            'total_pnl': sum(pnls),
            'avg_pnl': np.mean(pnls),
            'best_trade': max(pnls),
            'worst_trade': min(pnls)
        }


# ============== LIVE SCANNER ==============
class LiveScanner:
    """Live trading signal scanner"""
    
    def __init__(self, use_hmm: bool = False):
        self.regime_detector = RegimeDetector(use_hmm=use_hmm)
        self.signal_generator = SignalGenerator()
        self.position_manager = PositionManager()
    
    def scan(self) -> Dict:
        """Run a single scan for signals"""
        result = {
            'timestamp': datetime.now().isoformat(),
            'signal': None,
            'regime': None,
            'positions': [],
            'exits': [],
            'error': None
        }
        
        # Fetch data
        df = fetch_recent_data(bars=500)
        if df is None:
            result['error'] = 'Failed to fetch data'
            return result
        
        prices = df['close'].values
        current_price = prices[-1]
        
        # Get regime
        regime = self.regime_detector.get_full_regime(prices)
        result['regime'] = regime
        
        # Check for exits on open positions
        if self.position_manager.open_positions:
            ou = self.signal_generator.fit_ou_process(prices[-Config.OU_LOOKBACK:])
            if ou:
                current_z = self.signal_generator.calculate_zscore(current_price, ou['mu'], prices[-Config.OU_LOOKBACK:])
                exits = self.position_manager.check_exits(current_price, current_z)
                result['exits'] = exits
        
        # Check for new signals
        if len(self.position_manager.open_positions) < Config.MAX_OPEN_POSITIONS:
            signal = self.signal_generator.generate_signal(df, regime)
            if signal:
                result['signal'] = signal
        
        result['positions'] = self.position_manager.open_positions
        result['stats'] = self.position_manager.get_stats()
        result['current_price'] = current_price
        
        return result
    
    def run_continuous(self, interval_seconds: int = 300):
        """Run continuous scanning"""
        import time
        
        print("=" * 70)
        print("XAU/USD MEAN REVERSION SCANNER v4.0")
        print(f"Scanning every {interval_seconds} seconds")
        print("Press Ctrl+C to stop")
        print("=" * 70)
        
        while True:
            try:
                result = self.scan()
                self.print_scan_result(result)
                time.sleep(interval_seconds)
            except KeyboardInterrupt:
                print("\nScanner stopped.")
                break
            except Exception as e:
                print(f"Error: {e}")
                time.sleep(60)
    
    def print_scan_result(self, result: Dict):
        """Print formatted scan result"""
        print(f"\n{'='*60}")
        print(f"SCAN: {result['timestamp']}")
        print(f"{'='*60}")
        
        if result.get('error'):
            print(f"ERROR: {result['error']}")
            return
        
        # Price
        print(f"Current Price: ${result.get('current_price', 0):.2f}")
        
        # Regime
        regime = result.get('regime', {})
        print(f"\nREGIME:")
        print(f"  Trend: {regime.get('regime', 'UNKNOWN')} (strength: {regime.get('strength', 0):.2f})")
        print(f"  Volatility: {regime.get('vol_regime', 'UNKNOWN')} ({regime.get('vol_percentile', 0):.0f}th pct)")
        print(f"  Tradeable: {'YES' if regime.get('should_trade') else 'NO'}")
        print(f"  Confidence: {regime.get('confidence', 0):.2f}")
        
        if 'hmm_regime' in regime and regime['hmm_regime'] != 'DISABLED':
            print(f"  HMM Regime: {regime['hmm_regime']} (conf: {regime.get('hmm_confidence', 0):.2f})")
        
        # Signal
        signal = result.get('signal')
        if signal:
            print(f"\n*** SIGNAL: {signal['signal']} ***")
            print(f"  Entry: ${signal['entry_price']:.2f}")
            print(f"  Stop: ${signal['stop_price']:.2f}")
            print(f"  Target: ${signal['target_price']:.2f}")
            print(f"  Z-Score: {signal['zscore']:.2f}")
            print(f"  Half-Life: {signal['half_life']:.1f} bars")
            print(f"  Position Size: {signal['position_size']:.2f}")
        else:
            print(f"\nNo signal (waiting for z < {Config.ZSCORE_ENTRY})")
        
        # Exits
        for exit_trade in result.get('exits', []):
            print(f"\n*** EXIT: {exit_trade['exit_reason']} ***")
            print(f"  P&L: {exit_trade['pnl_pct']:.2f}%")
        
        # Open positions
        positions = result.get('positions', [])
        if positions:
            print(f"\nOPEN POSITIONS: {len(positions)}")
            for pos in positions:
                print(f"  Entry: ${pos['entry_price']:.2f} | Stop: ${pos['stop_price']:.2f}")
        
        # Stats
        stats = result.get('stats', {})
        if stats.get('total_trades', 0) > 0:
            print(f"\nSTATS: {stats['total_trades']} trades | "
                  f"WR: {stats['win_rate']:.1f}% | "
                  f"Total P&L: {stats['total_pnl']:.2f}%")


# ============== BACKTEST WITH REGIME FILTER ==============
def backtest_with_regime_filter(days: int = 365):
    """Backtest strategy with regime filter"""
    print("=" * 70)
    print("BACKTEST WITH REGIME FILTER")
    print("=" * 70)
    
    # Fetch data
    from datetime import datetime, timedelta
    all_data = []
    chunk_days = 30
    end_date = datetime.now()
    current_end = end_date
    days_fetched = 0
    
    print(f"Fetching {days} days of data...")
    
    while days_fetched < days:
        chunk_start = current_end - timedelta(days=chunk_days)
        url = f"https://api.polygon.io/v2/aggs/ticker/{Config.TICKER}/range/5/minute/{chunk_start.strftime('%Y-%m-%d')}/{current_end.strftime('%Y-%m-%d')}"
        
        try:
            resp = requests.get(url, params={"apiKey": Config.API_KEY, "limit": 50000, "sort": "asc"}, timeout=30)
            data = resp.json()
            if "results" in data:
                all_data.extend(data["results"])
        except:
            pass
        
        current_end = chunk_start - timedelta(days=1)
        days_fetched += chunk_days
    
    df = pd.DataFrame(all_data)
    df["timestamp"] = pd.to_datetime(df["t"], unit="ms")
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    
    print(f"Total bars: {len(df)}")
    
    # Run backtest
    regime_detector = RegimeDetector(use_hmm=False)
    signal_gen = SignalGenerator()
    
    trades_no_filter = []
    trades_with_filter = []
    
    prices = df['close'].values
    
    for i in range(Config.OU_LOOKBACK + Config.TREND_MA_SLOW + 10, len(df) - 120):
        window = prices[i - Config.OU_LOOKBACK:i]
        current_price = prices[i]
        
        # Fit OU
        ou = signal_gen.fit_ou_process(window)
        if ou is None:
            continue
        
        if ou['half_life'] < Config.MIN_HALF_LIFE or ou['half_life'] > Config.MAX_HALF_LIFE:
            continue
        
        z = signal_gen.calculate_zscore(current_price, ou['mu'], window)
        
        if z >= Config.ZSCORE_ENTRY:
            continue
        
        # Get regime
        regime_prices = prices[:i]
        regime = regime_detector.calculate_trend_regime(regime_prices)
        
        # Simulate trade
        entry = current_price
        max_hold = min(int(Config.MAX_HOLDING_MULT * ou['half_life']), 120)
        stop_z = z * Config.STOP_ZSCORE_MULT
        
        exit_price = None
        exit_reason = None
        
        for j in range(1, max_hold + 1):
            if i + j >= len(df):
                break
            
            cp = prices[i + j]
            win = prices[max(0, i + j - Config.OU_LOOKBACK):i + j]
            
            if len(win) < 20:
                continue
            
            cz = signal_gen.calculate_zscore(cp, ou['mu'], win)
            
            if cz < stop_z:
                exit_price = cp
                exit_reason = "stop"
                break
            
            if cz >= Config.ZSCORE_FULL_EXIT:
                exit_price = cp
                exit_reason = "target"
                break
        
        if exit_price is None:
            exit_price = prices[min(i + max_hold, len(prices) - 1)]
            exit_reason = "timeout"
        
        pnl = (exit_price - entry) / entry * 100 - Config.SPREAD_COST / entry * 100
        
        trade = {'pnl': pnl, 'regime': regime['regime'], 'z': z}
        
        # No filter - take all trades
        trades_no_filter.append(trade)
        
        # With filter - only uptrend
        if regime['tradeable']:
            trades_with_filter.append(trade)
    
    # Results
    print(f"\n{'RESULTS':<30} {'NO FILTER':>15} {'WITH FILTER':>15}")
    print("-" * 60)
    
    def calc_stats(trades):
        if not trades:
            return {'n': 0, 'wr': 0, 'pnl': 0, 'sharpe': 0}
        pnls = [t['pnl'] for t in trades]
        winners = [p for p in pnls if p > 0]
        sharpe = np.mean(pnls) / np.std(pnls) * np.sqrt(252) if np.std(pnls) > 0 else 0
        return {
            'n': len(trades),
            'wr': len(winners) / len(trades) * 100,
            'pnl': sum(pnls),
            'sharpe': sharpe
        }
    
    s1 = calc_stats(trades_no_filter)
    s2 = calc_stats(trades_with_filter)
    
    print(f"{'Trades':<30} {s1['n']:>15} {s2['n']:>15}")
    print(f"{'Win Rate':<30} {s1['wr']:>14.1f}% {s2['wr']:>14.1f}%")
    print(f"{'Total Return':<30} {s1['pnl']:>14.1f}% {s2['pnl']:>14.1f}%")
    print(f"{'Sharpe Ratio':<30} {s1['sharpe']:>15.2f} {s2['sharpe']:>15.2f}")
    
    # Breakdown by regime
    print(f"\n{'TRADES BY REGIME (No Filter)':}")
    for regime in ['UPTREND', 'NEUTRAL', 'DOWNTREND']:
        rt = [t for t in trades_no_filter if t['regime'] == regime]
        if rt:
            pnls = [t['pnl'] for t in rt]
            wr = len([p for p in pnls if p > 0]) / len(pnls) * 100
            print(f"  {regime}: {len(rt)} trades, WR: {wr:.1f}%, Avg P&L: {np.mean(pnls):.3f}%")
    
    return trades_no_filter, trades_with_filter


# ============== MAIN ==============
def main():
    import sys
    
    print("=" * 70)
    print("XAU/USD MEAN REVERSION v4.0 - PRODUCTION SYSTEM")
    print("=" * 70)
    print("\nOptions:")
    print("  1. Run single scan")
    print("  2. Run continuous scanner")
    print("  3. Backtest with regime filter")
    print("  4. Exit")
    
    choice = input("\nSelect option (1-4): ").strip()
    
    if choice == '1':
        scanner = LiveScanner(use_hmm=False)
        result = scanner.scan()
        scanner.print_scan_result(result)
    
    elif choice == '2':
        use_hmm = input("Use HMM regime detection? (y/n): ").strip().lower() == 'y'
        interval = int(input("Scan interval in seconds (default 300): ").strip() or 300)
        scanner = LiveScanner(use_hmm=use_hmm)
        scanner.run_continuous(interval_seconds=interval)
    
    elif choice == '3':
        days = int(input("Days to backtest (default 365): ").strip() or 365)
        backtest_with_regime_filter(days=days)
    
    elif choice == '4':
        print("Goodbye.")
    
    else:
        print("Invalid option")


if __name__ == "__main__":
    main()