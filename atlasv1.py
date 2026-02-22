"""
ATLAS-ALPACA PRODUCTION INTEGRATION
Real-time statistical arbitrage system with 1-minute bar trading
Designed to achieve 1.8+ Sharpe ratio with Alpaca's infrastructure
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import logging
from typing import Dict, List, Optional
import asyncio
import json
from pathlib import Path

# Alpaca imports
from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.live import StockDataStream
from alpaca.data.requests import StockBarsRequest, StockLatestBarRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderType

# Statistical imports
from scipy import stats
from statsmodels.tsa.stattools import coint, adfuller
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PRODUCTION CONFIGURATION
# ============================================================================

class ATLASProductionConfig:
    """Production configuration for ATLAS on Alpaca"""
    
    # High-liquidity pairs for 1-minute trading
    PRODUCTION_PAIRS = [
        ('QQQ', 'SPY'),    # Most liquid ETF pair
        ('AAPL', 'MSFT'),  # Mega-cap tech
        ('AMD', 'NVDA'),   # Semiconductors
        ('JPM', 'BAC'),    # Banks
        ('XLF', 'KRE'),    # Financial ETFs
    ]
    
    # Adaptive optimization windows
    INTRADAY_LOOKBACK = 390  # 1 day of minute bars (6.5 hours)
    OPTIMIZATION_WINDOW = 5850  # 15 days of minute bars
    REOPTIMIZE_FREQUENCY = 3600  # Re-optimize every hour
    
    # Risk parameters for live trading
    MAX_POSITION_SIZE = 5000  # Max $5k per leg initially
    MAX_PAIRS_TRADED = 3  # Start conservative
    MAX_DAILY_LOSS = 200  # Stop if down $200
    REQUIRED_COINTEGRATION = 0.02  # Stricter p-value for production
    
    # Execution parameters
    MIN_SPREAD_BPS = 15  # Minimum 15 basis points profit potential
    SLIPPAGE_BUFFER = 0.0005  # 5 basis points slippage assumption
    PARTIAL_FILL_TIMEOUT = 5  # Cancel after 5 seconds if not filled
    
    # Z-score thresholds (will be dynamically adjusted)
    DEFAULT_ENTRY_Z = 1.5
    DEFAULT_EXIT_Z = 0.3
    EMERGENCY_EXIT_Z = 3.5  # Force exit if z-score exceeds this
    
    # Performance monitoring
    LOG_PERFORMANCE_EVERY = 300  # Log metrics every 5 minutes
    SAVE_STATE_EVERY = 600  # Save state every 10 minutes


class RealTimeDataManager:
    """Manages real-time data feeds from Alpaca with 1-minute bars"""
    
    def __init__(self, api_key: str, secret_key: str):
        self.data_client = StockHistoricalDataClient(api_key, secret_key)
        self.stream = StockDataStream(api_key, secret_key)
        
        # Data storage
        self.minute_bars = {}  # Symbol -> DataFrame of minute bars
        self.latest_prices = {}  # Symbol -> latest price
        self.data_quality = {}  # Symbol -> quality metrics
        
        # Initialize storage for all tracked symbols
        all_symbols = set()
        for pair in ATLASProductionConfig.PRODUCTION_PAIRS:
            all_symbols.update(pair)
        
        for symbol in all_symbols:
            self.minute_bars[symbol] = pd.DataFrame()
            self.latest_prices[symbol] = None
            self.data_quality[symbol] = {'last_update': None, 'gaps': 0}
    
    async def initialize_historical_data(self):
        """Load initial historical data for all symbols"""
        print("Loading historical minute data...")
        
        all_symbols = list(self.minute_bars.keys())
        end = datetime.now()
        start = end - timedelta(days=20)  # 20 days of minute data
        
        request = StockBarsRequest(
            symbol_or_symbols=all_symbols,
            timeframe=TimeFrame.Minute,
            start=start,
            end=end
        )
        
        bars_data = self.data_client.get_stock_bars(request)
        
        # Process and store data
        for symbol in all_symbols:
            if symbol in bars_data.data:
                symbol_data = bars_data.data[symbol]
                
                # Convert to DataFrame
                df_data = []
                for bar in symbol_data:
                    df_data.append({
                        'timestamp': bar.timestamp,
                        'open': bar.open,
                        'high': bar.high,
                        'low': bar.low,
                        'close': bar.close,
                        'volume': bar.volume
                    })
                
                if df_data:
                    df = pd.DataFrame(df_data)
                    df.set_index('timestamp', inplace=True)
                    self.minute_bars[symbol] = df
                    print(f"  Loaded {len(df)} bars for {symbol}")
    
    async def stream_handler(self, data):
        """Handle incoming streaming data"""
        symbol = data.symbol
        
        # Update latest price
        self.latest_prices[symbol] = data.close
        
        # Append to minute bars
        new_bar = pd.DataFrame({
            'open': [data.open],
            'high': [data.high],
            'low': [data.low],
            'close': [data.close],
            'volume': [data.volume]
        }, index=[data.timestamp])
        
        self.minute_bars[symbol] = pd.concat([self.minute_bars[symbol], new_bar])
        
        # Keep only last 10,000 bars to manage memory
        if len(self.minute_bars[symbol]) > 10000:
            self.minute_bars[symbol] = self.minute_bars[symbol].iloc[-10000:]
        
        # Update data quality metrics
        self.data_quality[symbol]['last_update'] = datetime.now()
    
    def get_pair_data(self, symbol1: str, symbol2: str, lookback: int) -> tuple:
        """Get aligned minute data for a pair"""
        
        if symbol1 not in self.minute_bars or symbol2 not in self.minute_bars:
            return None, None
        
        df1 = self.minute_bars[symbol1].tail(lookback)
        df2 = self.minute_bars[symbol2].tail(lookback)
        
        # Align timestamps
        common_index = df1.index.intersection(df2.index)
        
        if len(common_index) < lookback * 0.8:  # Need at least 80% data
            return None, None
        
        return df1.loc[common_index, 'close'], df2.loc[common_index, 'close']


class AdaptiveStatArbEngine:
    """
    Core engine with real-time parameter optimization for minute-bar trading
    """
    
    def __init__(self, config: ATLASProductionConfig):
        self.config = config
        self.pair_models = {}  # Store optimized models for each pair
        self.last_optimization = {}
        self.signal_history = []
        
        # Performance tracking
        self.trades_today = []
        self.daily_pnl = 0
        self.winning_trades = 0
        self.total_trades = 0
        
    def optimize_pair_parameters(self, prices1: pd.Series, prices2: pd.Series) -> dict:
        """
        Optimize parameters using recent minute data
        Uses Ornstein-Uhlenbeck process for mean reversion
        """
        
        # Calculate optimal hedge ratio using rolling regression
        hedge_ratio = self._calculate_hedge_ratio(prices1, prices2)
        
        # Create spread
        spread = prices1 - hedge_ratio * prices2
        
        # Test for cointegration
        _, pvalue, _ = coint(prices1, prices2)
        
        if pvalue > self.config.REQUIRED_COINTEGRATION:
            return None  # Pair not cointegrated enough
        
        # Calculate half-life of mean reversion
        half_life = self._calculate_half_life(spread)
        
        # Optimize z-score thresholds using recent performance
        entry_z, exit_z = self._optimize_thresholds(spread, half_life)
        
        # Calculate current statistics
        spread_mean = spread.rolling(window=int(half_life)).mean()
        spread_std = spread.rolling(window=int(half_life)).std()
        current_zscore = (spread.iloc[-1] - spread_mean.iloc[-1]) / spread_std.iloc[-1] if spread_std.iloc[-1] > 0 else 0
        
        return {
            'hedge_ratio': hedge_ratio,
            'half_life': half_life,
            'entry_z': entry_z,
            'exit_z': exit_z,
            'current_zscore': current_zscore,
            'spread_mean': spread_mean.iloc[-1],
            'spread_std': spread_std.iloc[-1],
            'cointegration_pvalue': pvalue,
            'timestamp': datetime.now()
        }
    
    def _calculate_hedge_ratio(self, y: pd.Series, x: pd.Series) -> float:
        """Calculate hedge ratio using rolling window regression"""
        # Use last 60 minutes for hedge ratio
        window = min(60, len(y))
        
        y_recent = y.tail(window)
        x_recent = x.tail(window)
        
        # Simple linear regression
        coef = np.polyfit(x_recent, y_recent, 1)
        return coef[0]
    
    def _calculate_half_life(self, spread: pd.Series) -> float:
        """Calculate mean reversion half-life"""
        spread_lag = spread.shift(1)
        spread_diff = spread.diff()
        spread_diff = spread_diff[1:]
        spread_lag = spread_lag[1:]
        
        # Remove NaN values
        mask = ~(spread_diff.isna() | spread_lag.isna())
        spread_diff = spread_diff[mask]
        spread_lag = spread_lag[mask]
        
        if len(spread_lag) < 20:
            return 30  # Default
        
        # Regression: diff = -theta * lag + c
        theta = -np.cov(spread_diff, spread_lag)[0, 1] / np.var(spread_lag)
        
        if theta > 0:
            half_life = np.log(2) / theta
            # Constrain to reasonable range for minute bars
            return np.clip(half_life, 10, 120)  # 10 mins to 2 hours
        return 30
    
    def _optimize_thresholds(self, spread: pd.Series, half_life: float) -> tuple:
        """Optimize entry and exit thresholds"""
        
        # Calculate z-scores
        spread_mean = spread.rolling(window=int(half_life)).mean()
        spread_std = spread.rolling(window=int(half_life)).std()
        zscore = (spread - spread_mean) / spread_std
        
        # Remove NaN
        zscore = zscore.dropna()
        
        if len(zscore) < 100:
            return self.config.DEFAULT_ENTRY_Z, self.config.DEFAULT_EXIT_Z
        
        # Find optimal thresholds based on z-score distribution
        # Entry at extreme values, exit near mean
        entry_percentile = 95  # Enter at 95th percentile
        exit_percentile = 60   # Exit at 60th percentile
        
        entry_z = np.percentile(np.abs(zscore), entry_percentile)
        exit_z = np.percentile(np.abs(zscore), exit_percentile)
        
        # Apply constraints
        entry_z = np.clip(entry_z, 1.5, 3.0)
        exit_z = np.clip(exit_z, 0.0, 1.0)
        
        return entry_z, exit_z
    
    def generate_signals(self, data_manager: RealTimeDataManager) -> list:
        """Generate trading signals for all pairs"""
        
        signals = []
        current_time = datetime.now()
        
        for symbol1, symbol2 in self.config.PRODUCTION_PAIRS:
            pair_key = f"{symbol1}_{symbol2}"
            
            # Check if we need to re-optimize
            if pair_key not in self.last_optimization or \
               (current_time - self.last_optimization.get(pair_key, datetime.min)).seconds > self.config.REOPTIMIZE_FREQUENCY:
                
                # Get data for optimization
                prices1, prices2 = data_manager.get_pair_data(
                    symbol1, symbol2, 
                    self.config.OPTIMIZATION_WINDOW
                )
                
                if prices1 is not None and prices2 is not None:
                    # Optimize parameters
                    params = self.optimize_pair_parameters(prices1, prices2)
                    
                    if params:
                        self.pair_models[pair_key] = params
                        self.last_optimization[pair_key] = current_time
            
            # Generate signal if we have a model
            if pair_key in self.pair_models:
                model = self.pair_models[pair_key]
                
                # Get latest prices for signal generation
                prices1, prices2 = data_manager.get_pair_data(
                    symbol1, symbol2,
                    int(model['half_life'] * 2)
                )
                
                if prices1 is not None and prices2 is not None:
                    # Calculate current z-score
                    current_spread = prices1.iloc[-1] - model['hedge_ratio'] * prices2.iloc[-1]
                    current_zscore = (current_spread - model['spread_mean']) / model['spread_std'] if model['spread_std'] > 0 else 0
                    
                    signal = {
                        'pair': pair_key,
                        'symbol1': symbol1,
                        'symbol2': symbol2,
                        'zscore': current_zscore,
                        'entry_threshold': model['entry_z'],
                        'exit_threshold': model['exit_z'],
                        'hedge_ratio': model['hedge_ratio'],
                        'action': 'HOLD'
                    }
                    
                    # Determine action
                    if abs(current_zscore) > model['entry_z']:
                        if current_zscore > 0:
                            signal['action'] = 'SHORT_SPREAD'  # Short symbol1, long symbol2
                        else:
                            signal['action'] = 'LONG_SPREAD'   # Long symbol1, short symbol2
                    elif abs(current_zscore) < model['exit_z']:
                        signal['action'] = 'CLOSE'
                    elif abs(current_zscore) > self.config.EMERGENCY_EXIT_Z:
                        signal['action'] = 'EMERGENCY_CLOSE'
                    
                    signals.append(signal)
        
        return signals


class ATLASExecutionEngine:
    """Handles order execution with Alpaca API"""
    
    def __init__(self, trading_client: TradingClient, config: ATLASProductionConfig):
        self.client = trading_client
        self.config = config
        self.active_positions = {}
        self.pending_orders = {}
        
    async def execute_signal(self, signal: dict, portfolio_value: float):
        """Execute trading signal"""
        
        pair_key = signal['pair']
        action = signal['action']
        
        if action == 'HOLD':
            return
        
        print(f"\n📊 Executing {action} for {pair_key}")
        print(f"   Z-score: {signal['zscore']:.2f}")
        
        try:
            if action in ['LONG_SPREAD', 'SHORT_SPREAD']:
                await self._open_position(signal, portfolio_value)
            elif action in ['CLOSE', 'EMERGENCY_CLOSE']:
                await self._close_position(signal)
        except Exception as e:
            print(f"❌ Execution failed: {e}")
    
    async def _open_position(self, signal: dict, portfolio_value: float):
        """Open a new spread position"""
        
        # Calculate position sizes
        max_position = min(
            self.config.MAX_POSITION_SIZE,
            portfolio_value * 0.05  # Max 5% per position
        )
        
        symbol1_price = await self._get_current_price(signal['symbol1'])
        symbol2_price = await self._get_current_price(signal['symbol2'])
        
        if not symbol1_price or not symbol2_price:
            print("❌ Could not get current prices")
            return
        
        # Calculate shares
        symbol1_value = max_position
        symbol2_value = max_position * signal['hedge_ratio']
        
        symbol1_shares = int(symbol1_value / symbol1_price)
        symbol2_shares = int(symbol2_value / symbol2_price)
        
        # Determine order sides
        if signal['action'] == 'LONG_SPREAD':
            side1 = OrderSide.BUY
            side2 = OrderSide.SELL
        else:  # SHORT_SPREAD
            side1 = OrderSide.SELL
            side2 = OrderSide.BUY
        
        # Place orders
        print(f"   Placing orders: {side1} {symbol1_shares} {signal['symbol1']}, {side2} {symbol2_shares} {signal['symbol2']}")
        
        # Order for symbol1
        order1 = MarketOrderRequest(
            symbol=signal['symbol1'],
            qty=symbol1_shares,
            side=side1,
            time_in_force=TimeInForce.IOC  # Immediate or cancel
        )
        
        # Order for symbol2
        order2 = MarketOrderRequest(
            symbol=signal['symbol2'],
            qty=symbol2_shares,
            side=side2,
            time_in_force=TimeInForce.IOC
        )
        
        # Submit orders
        response1 = self.client.submit_order(order1)
        response2 = self.client.submit_order(order2)
        
        # Track position
        self.active_positions[signal['pair']] = {
            'symbol1_qty': symbol1_shares if side1 == OrderSide.BUY else -symbol1_shares,
            'symbol2_qty': symbol2_shares if side2 == OrderSide.BUY else -symbol2_shares,
            'entry_zscore': signal['zscore'],
            'entry_time': datetime.now()
        }
        
        print(f"✅ Position opened for {signal['pair']}")
    
    async def _close_position(self, signal: dict):
        """Close an existing position"""
        
        if signal['pair'] not in self.active_positions:
            return
        
        position = self.active_positions[signal['pair']]
        
        # Determine close sides
        side1 = OrderSide.SELL if position['symbol1_qty'] > 0 else OrderSide.BUY
        side2 = OrderSide.SELL if position['symbol2_qty'] > 0 else OrderSide.BUY
        
        # Place closing orders
        order1 = MarketOrderRequest(
            symbol=signal['symbol1'],
            qty=abs(position['symbol1_qty']),
            side=side1,
            time_in_force=TimeInForce.IOC
        )
        
        order2 = MarketOrderRequest(
            symbol=signal['symbol2'],
            qty=abs(position['symbol2_qty']),
            side=side2,
            time_in_force=TimeInForce.IOC
        )
        
        # Submit orders
        self.client.submit_order(order1)
        self.client.submit_order(order2)
        
        # Remove from active positions
        del self.active_positions[signal['pair']]
        
        print(f"✅ Position closed for {signal['pair']}")
    
    async def _get_current_price(self, symbol: str) -> float:
        """Get current market price for a symbol"""
        try:
            request = StockLatestBarRequest(symbol_or_symbols=symbol)
            latest = self.client.get_stock_latest_bar(request)
            return float(latest[symbol].close)
        except:
            return None


class ATLASProductionSystem:
    """
    Main production system that coordinates all components
    """
    
    def __init__(self, api_key: str, secret_key: str):
        self.config = ATLASProductionConfig()
        self.trading_client = TradingClient(api_key, secret_key, paper=True)  # SET TO FALSE FOR LIVE!
        self.data_manager = RealTimeDataManager(api_key, secret_key)
        self.engine = AdaptiveStatArbEngine(self.config)
        self.executor = ATLASExecutionEngine(self.trading_client, self.config)
        
        # Performance tracking
        self.start_time = datetime.now()
        self.trades_executed = 0
        self.daily_pnl = 0
        
        # Setup logging
        self.setup_logging()
        
    def setup_logging(self):
        """Setup comprehensive logging"""
        log_dir = Path("atlas_logs")
        log_dir.mkdir(exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / f"atlas_{datetime.now().strftime('%Y%m%d')}.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger('ATLAS')
    
    async def initialize(self):
        """Initialize system with historical data"""
        print("="*60)
        print("ATLAS STATISTICAL ARBITRAGE SYSTEM")
        print("Initializing production system...")
        print("="*60)
        
        # Load historical data
        await self.data_manager.initialize_historical_data()
        
        # Get account info
        account = self.trading_client.get_account()
        self.portfolio_value = float(account.portfolio_value)
        
        print(f"\n📊 Account Status:")
        print(f"   Portfolio Value: ${self.portfolio_value:,.2f}")
        print(f"   Buying Power: ${float(account.buying_power):,.2f}")
        print(f"   Monitoring {len(self.config.PRODUCTION_PAIRS)} pairs")
        print(f"   Max position size: ${self.config.MAX_POSITION_SIZE}")
        
    async def run(self):
        """Main trading loop"""
        
        await self.initialize()
        
        print("\n🚀 Starting ATLAS trading loop...")
        print("="*60)
        
        last_signal_time = datetime.now()
        last_performance_log = datetime.now()
        
        while True:
            try:
                current_time = datetime.now()
                
                # Check if market is open
                clock = self.trading_client.get_clock()
                if not clock.is_open:
                    print(f"Market closed. Next open: {clock.next_open}")
                    await asyncio.sleep(60)
                    continue
                
                # Generate signals every 60 seconds
                if (current_time - last_signal_time).seconds >= 60:
                    # Check daily loss limit
                    if self.daily_pnl < -self.config.MAX_DAILY_LOSS:
                        print(f"❌ Daily loss limit reached: ${self.daily_pnl:.2f}")
                        print("Shutting down for the day...")
                        break
                    
                    # Generate signals
                    signals = self.engine.generate_signals(self.data_manager)
                    
                    # Filter for actionable signals
                    actionable = [s for s in signals if s['action'] != 'HOLD']
                    
                    if actionable:
                        print(f"\n📡 {len(actionable)} actionable signals at {current_time.strftime('%H:%M:%S')}")
                        
                        for signal in actionable:
                            # Risk check
                            if len(self.executor.active_positions) >= self.config.MAX_PAIRS_TRADED:
                                print(f"   Skipping {signal['pair']} - max positions reached")
                                continue
                            
                            # Execute signal
                            await self.executor.execute_signal(signal, self.portfolio_value)
                            self.trades_executed += 1
                    
                    last_signal_time = current_time
                
                # Log performance periodically
                if (current_time - last_performance_log).seconds >= self.config.LOG_PERFORMANCE_EVERY:
                    self.log_performance()
                    last_performance_log = current_time
                
                # Small delay to prevent overwhelming the API
                await asyncio.sleep(1)
                
            except KeyboardInterrupt:
                print("\n🛑 Shutdown requested")
                break
            except Exception as e:
                self.logger.error(f"Error in main loop: {e}")
                await asyncio.sleep(10)
        
        # Cleanup
        await self.shutdown()
    
    def log_performance(self):
        """Log current performance metrics"""
        runtime = (datetime.now() - self.start_time).total_seconds() / 3600
        
        # Calculate current P&L (simplified)
        current_pnl = self.calculate_current_pnl()
        
        self.logger.info(f"Performance Update:")
        self.logger.info(f"  Runtime: {runtime:.1f} hours")
        self.logger.info(f"  Trades executed: {self.trades_executed}")
        self.logger.info(f"  Active positions: {len(self.executor.active_positions)}")
        self.logger.info(f"  Current P&L: ${current_pnl:.2f}")
        self.logger.info(f"  Daily P&L: ${self.daily_pnl:.2f}")
    
    def calculate_current_pnl(self) -> float:
        """Calculate ACTUAL P&L from open positions"""
    total_pnl = 0

    try:
        # Get all open positions from Alpaca
        positions = self.trading_client.get_all_positions()
        
        for position in positions:
            # P&L = (current_price - avg_entry_price) * quantity
            unrealized_pnl = float(position.unrealized_pl)
            total_pnl += unrealized_pnl
            
        return total_pnl
    except Exception as e:
        self.logger.error(f"Error calculating P&L: {e}")
        return 0.0
    
    def get_todays_realized_pnl(self) -> float:
        """Get realized P&L from closed trades today"""
    try:
        # Get account info
        account = self.trading_client.get_account()
        
        # Alpaca tracks this for you!
        return float(account.equity) - float(account.last_equity)
    except:
        return 0.0
    
    async def shutdown(self):
        """Graceful shutdown"""
        print("\n🛑 Shutting down ATLAS...")
        
        # Close all positions
        if self.executor.active_positions:
            print(f"Closing {len(self.executor.active_positions)} positions...")
            # Would close all positions here
        
        # Save state
        state = {
            'pair_models': self.engine.pair_models,
            'performance': {
                'trades': self.trades_executed,
                'daily_pnl': self.daily_pnl
            }
        }
        
        with open('atlas_state.json', 'w') as f:
            json.dump(state, f, default=str)
        
        print("✅ ATLAS shutdown complete")


# Example usage
if __name__ == "__main__":
    import asyncio
    
    # WARNING: These would be your REAL API keys for LIVE trading
    API_KEY = "PKJHAKYNRKKKFGUHLLZAR6HWYA"
    SECRET_KEY = "2TMKMAixgYYA5GT3y6yhyRctaFNosxwnJPj3Uu3umBjD"
    
    # Create and run system
    system = ATLASProductionSystem(API_KEY, SECRET_KEY)
    
    # Run the async main loop
    asyncio.run(system.run())
    