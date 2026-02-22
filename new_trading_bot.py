"""
"""
Ralph Trading Strategy - Complete Paper Trading Bot
Fixed version with proper position sizing and risk management
"""

import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class RalphTrader:
    def __init__(self, api_key, api_secret):
        """Initialize Ralph trading strategy"""
        
        # Import and initialize Alpaca clients
        try:
            from alpaca.trading.client import TradingClient
            from alpaca.data.historical import StockHistoricalDataClient
            
            # Initialize clients
            self.trading_client = TradingClient(api_key, api_secret, paper=True)
            self.data_client = StockHistoricalDataClient(api_key, api_secret)
            
            print("🚀 Ralph Trading Bot Initialized")
            
            # Test connection
            account = self.trading_client.get_account()
            print(f"✅ Connected to Alpaca Paper Trading")
            print(f"💰 Portfolio Value: ${float(account.portfolio_value):,.2f}")
            print(f"💵 Buying Power: ${float(account.buying_power):,.2f}")
            
        except ImportError:
            print("❌ Alpaca SDK not found!")
            print("Install with: pip install alpaca-py")
            raise
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            raise
        
        # Trading parameters
        self.symbols = ['QQQ', 'SPY', 'AAPL']
        self.risk_percent = 1.5  # Risk 1.5% per trade
        self.entry_period1 = 5   # Fast breakout period
        self.entry_period2 = 25  # Slow breakout period
        self.exit_period = 5     # Exit period
        self.atr_period = 20     # ATR calculation period
        self.pyramid_spacing = 0.2  # Add positions every 0.2 * ATR
        self.max_pyramids = 4    # Maximum pyramid levels
        
        # Track positions and state
        self.positions = {}
        self.entry_prices = {}
        self.system2_active = {}
        
        # Initialize tracking for each symbol
        for symbol in self.symbols:
            self.positions[symbol] = 0
            self.entry_prices[symbol] = []
            self.system2_active[symbol] = False
    
    def get_historical_data(self, symbol, days=100):
        """Get historical stock data from Alpaca"""
        try:
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame
            
            # Calculate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            # Create request for daily bars
            request = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=TimeFrame.Day,
                start=start_date,
                end=end_date
            )
            
            # Get the data
            bars = self.data_client.get_stock_bars(request)
            
            # Convert to pandas DataFrame
            df = bars.df
            
            if df.empty:
                print(f"❌ No data received for {symbol}")
                return None
            
            # Clean up the data
            df = df.reset_index()
            df = df.rename(columns={
                'open': 'Open',
                'high': 'High',
                'low': 'Low', 
                'close': 'Close',
                'volume': 'Volume'
            })
            df.set_index('timestamp', inplace=True)
            
            print(f"✅ Downloaded {len(df)} days of data for {symbol}")
            return df
            
        except Exception as e:
            print(f"❌ Data download failed for {symbol}: {e}")
            return None
    
    def calculate_indicators(self, data):
        """Calculate ATR and Donchian channel indicators"""
        if data is None or len(data) < 50:
            return None
        
        df = data.copy()
        
        # Calculate True Range and ATR
        df['prev_close'] = df['Close'].shift(1)
        df['tr1'] = df['High'] - df['Low']
        df['tr2'] = abs(df['High'] - df['prev_close'])
        df['tr3'] = abs(df['Low'] - df['prev_close'])
        df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
        df['atr'] = df['true_range'].rolling(self.atr_period).mean()
        
        # Calculate Donchian Channels for entry
        df['high_channel_fast'] = df['High'].rolling(self.entry_period1).max().shift(1)
        df['low_channel_fast'] = df['Low'].rolling(self.entry_period1).min().shift(1)
        df['high_channel_slow'] = df['High'].rolling(self.entry_period2).max().shift(1)
        df['low_channel_slow'] = df['Low'].rolling(self.entry_period2).min().shift(1)
        
        # Calculate exit channels
        df['exit_high'] = df['High'].rolling(self.exit_period).max().shift(1)
        df['exit_low'] = df['Low'].rolling(self.exit_period).min().shift(1)
        
        return df
    
    def get_current_price(self, symbol):
        """Get the current market price"""
        try:
            from alpaca.data.requests import StockLatestQuoteRequest
            
            # Try to get latest quote
            request = StockLatestQuoteRequest(symbol_or_symbols=[symbol])
            quotes = self.data_client.get_stock_latest_quote(request)
            
            if symbol in quotes:
                quote = quotes[symbol]
                # Use midpoint of bid/ask
                price = (float(quote.bid_price) + float(quote.ask_price)) / 2
                return price
        except:
            pass
        
        try:
            from alpaca.data.requests import StockLatestTradeRequest
            
            # Fallback to latest trade
            request = StockLatestTradeRequest(symbol_or_symbols=[symbol])
            trades = self.data_client.get_stock_latest_trade(request)
            
            if symbol in trades:
                trade = trades[symbol]
                return float(trade.price)
        except:
            pass
        
        return None
    
    def calculate_position_size(self, symbol, price, atr):
        """FIXED: Calculate position size with affordability and safety checks"""
        try:
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            buying_power = float(account.buying_power)
            
            # Method 1: Risk-based sizing (original ATR method)
            risk_amount = portfolio_value * (self.risk_percent / 100.0)
            ideal_shares = int(risk_amount / atr) if atr > 0 else 1
            
            # Method 2: Affordability check - use max 40% of portfolio per position
            max_investment = min(buying_power * 0.90, portfolio_value * 0.40)
            affordable_shares = int(max_investment / price)
            
            # Use the smaller of the two (safer)
            final_shares = min(ideal_shares, affordable_shares)
            final_shares = max(1, final_shares)  # At least 1 share
            
            # Final safety check
            actual_cost = final_shares * price
            if actual_cost > buying_power * 0.95:
                final_shares = int(buying_power * 0.90 / price)
                final_shares = max(1, final_shares)
            
            # Log the calculation
            actual_cost = final_shares * price
            actual_risk = final_shares * atr
            risk_pct = (actual_risk / portfolio_value) * 100
            
            print(f"📊 {symbol} Position Sizing:")
            print(f"   Price: ${price:.2f}, ATR: ${atr:.2f}")
            print(f"   Ideal (risk-based): {ideal_shares} shares")
            print(f"   Affordable (safe): {affordable_shares} shares")
            print(f"   Final: {final_shares} shares = ${actual_cost:,.0f}")
            print(f"   Risk: ${actual_risk:.0f} ({risk_pct:.1f}% of portfolio)")
            
            return final_shares
            
        except Exception as e:
            print(f"❌ Position sizing error for {symbol}: {e}")
            return 1
    
    def place_order(self, symbol, quantity, side):
        """Place a market order"""
        try:
            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce
            
            if quantity <= 0:
                return False
            
            # Create order request
            order_side = OrderSide.BUY if side.lower() == 'buy' else OrderSide.SELL
            
            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=quantity,
                side=order_side,
                time_in_force=TimeInForce.DAY
            )
            
            # Submit the order
            order = self.trading_client.submit_order(order_data=order_request)
            print(f"✅ {side.upper()} {quantity} shares of {symbol} - Order ID: {order.id}")
            return True
            
        except Exception as e:
            print(f"❌ Order failed for {symbol}: {e}")
            return False
    
    def get_current_position(self, symbol):
        """Get current position size for a symbol"""
        try:
            positions = self.trading_client.get_all_positions()
            for position in positions:
                if position.symbol == symbol:
                    return int(float(position.qty))
            return 0
        except:
            return 0
    
    def analyze_and_trade(self, symbol):
        """Main trading logic for one symbol"""
        print(f"\n=== Analyzing {symbol} ===")
        
        # Get data and calculate indicators
        data = self.get_historical_data(symbol)
        if data is None:
            return
        
        indicators = self.calculate_indicators(data)
        if indicators is None:
            print(f"❌ Could not calculate indicators for {symbol}")
            return
        
        # Get current values
        latest = indicators.iloc[-1]
        current_price = self.get_current_price(symbol)
        current_position = self.get_current_position(symbol)
        
        if current_price is None:
            current_price = latest['Close']
            print(f"⚠️ Using last close price: ${current_price:.2f}")
        else:
            print(f"💰 Current price: ${current_price:.2f}")
        
        atr = latest['atr']
        print(f"📊 ATR: ${atr:.2f}")
        print(f"📈 Current position: {current_position} shares")
        
        # Entry signals
        system1_breakout = current_price > latest['high_channel_fast']
        system2_breakout = current_price > latest['high_channel_slow'] and self.system2_active[symbol]
        
        print(f"🎯 System 1 breakout level: ${latest['high_channel_fast']:.2f}")
        print(f"🎯 System 2 breakout level: ${latest['high_channel_slow']:.2f}")
        print(f"🎯 Exit level: ${latest['exit_low']:.2f}")
        
        # ENTRY LOGIC
        if current_position == 0:
            # No position - look for entry
            if system1_breakout:
                size = self.calculate_position_size(symbol, current_price, atr)
                print(f"🟢 SYSTEM 1 ENTRY SIGNAL - Price {current_price:.2f} > {latest['high_channel_fast']:.2f}")
                
                if self.place_order(symbol, size, 'buy'):
                    self.positions[symbol] = size
                    self.entry_prices[symbol] = [current_price]
                    
            elif system2_breakout:
                size = self.calculate_position_size(symbol, current_price, atr)
                print(f"🟢 SYSTEM 2 ENTRY SIGNAL - Price {current_price:.2f} > {latest['high_channel_slow']:.2f}")
                
                if self.place_order(symbol, size, 'buy'):
                    self.positions[symbol] = size
                    self.entry_prices[symbol] = [current_price]
        
        else:
            # Have position - check for pyramid or exit
            
            # PYRAMID LOGIC
            if len(self.entry_prices[symbol]) > 0 and len(self.entry_prices[symbol]) < self.max_pyramids:
                last_entry = self.entry_prices[symbol][-1]
                pyramid_threshold = last_entry + (self.pyramid_spacing * atr)
                
                if current_price > pyramid_threshold:
                    add_size = self.calculate_position_size(symbol, current_price, atr)
                    print(f"🔺 PYRAMID SIGNAL - Adding {add_size} shares at ${current_price:.2f}")
                    
                    if self.place_order(symbol, add_size, 'buy'):
                        self.positions[symbol] += add_size
                        self.entry_prices[symbol].append(current_price)
            
            # EXIT LOGIC
            if current_price < latest['exit_low']:
                print(f"🔴 EXIT SIGNAL - Price {current_price:.2f} < Exit {latest['exit_low']:.2f}")
                
                # Calculate P&L to determine if System 2 should activate
                if len(self.entry_prices[symbol]) > 0:
                    avg_entry = sum(self.entry_prices[symbol]) / len(self.entry_prices[symbol])
                    total_pnl = (current_price - avg_entry) * current_position
                    
                    if total_pnl < 0:
                        self.system2_active[symbol] = True
                        print(f"📉 Trade was a loss - System 2 now active for {symbol}")
                    else:
                        self.system2_active[symbol] = False
                        print(f"📈 Trade was profitable - System 2 deactivated for {symbol}")
                
                # Exit the position
                if self.place_order(symbol, current_position, 'sell'):
                    self.positions[symbol] = 0
                    self.entry_prices[symbol] = []
    
    def show_portfolio_summary(self):
        """Display current portfolio status"""
        try:
            account = self.trading_client.get_account()
            positions = self.trading_client.get_all_positions()
            
            print(f"\n" + "="*50)
            print(f"📊 PORTFOLIO SUMMARY")
            print(f"="*50)
            print(f"💰 Total Value: ${float(account.portfolio_value):,.2f}")
            print(f"💵 Buying Power: ${float(account.buying_power):,.2f}")
            print(f"📈 Day P&L: ${float(account.todays_pl or 0):,.2f}")
            
            if positions:
                print(f"\n📋 Current Positions:")
                for pos in positions:
                    pnl = float(pos.unrealized_pl or 0)
                    pnl_pct = float(pos.unrealized_plpc or 0) * 100
                    print(f"  {pos.symbol}: {pos.qty} shares | P&L: ${pnl:,.2f} ({pnl_pct:+.1f}%)")
            else:
                print(f"\n📋 No open positions")
            
        except Exception as e:
            print(f"❌ Error getting portfolio summary: {e}")
    
    def is_market_open(self):
        """Check if the market is currently open"""
        try:
            clock = self.trading_client.get_clock()
            return clock.is_open
        except:
            # Fallback to simple time check
            now = datetime.now()
            weekday = now.weekday()
            hour = now.hour
            return weekday < 5 and 9 <= hour < 16
    
    def run_trading_bot(self):
        """Main trading loop"""
        print(f"\n🚀 Ralph Trading Bot Started!")
        print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📊 Watching symbols: {', '.join(self.symbols)}")
        
        try:
            while True:
                if self.is_market_open():
                    print(f"\n🟢 Market is OPEN - Running analysis...")
                    
                    # Analyze each symbol
                    for symbol in self.symbols:
                        try:
                            self.analyze_and_trade(symbol)
                        except Exception as e:
                            print(f"❌ Error analyzing {symbol}: {e}")
                        
                        time.sleep(2)  # Small delay between symbols
                    
                    # Show portfolio summary
                    self.show_portfolio_summary()
                    
                    # Wait 5 minutes before next analysis
                    print(f"\n⏰ Next analysis in 5 minutes...")
                    time.sleep(300)
                    
                else:
                    print(f"\n🔴 Market is CLOSED")
                    print(f"⏰ Current time: {datetime.now().strftime('%H:%M:%S')}")
                    print(f"💤 Waiting 30 minutes before checking again...")
                    time.sleep(1800)  # Wait 30 minutes
                    
        except KeyboardInterrupt:
            print(f"\n⏹️ Trading bot stopped by user")
            self.show_portfolio_summary()
            print(f"👋 Thanks for using Ralph Trading Bot!")

def main():
    """Main entry point"""
    print("="*60)
    print("🎯 RALPH TRADING BOT - PAPER TRADING")
    print("="*60)
    print("Features:")
    print("✅ ATR-based position sizing")
    print("✅ Donchian breakout strategy")
    print("✅ Pyramid trading system")
    print("✅ Two-system approach")
    print("✅ FIXED: Safe position sizing")
    print("✅ Automatic risk management")
    print("="*60)
    
    # Get API credentials
    print("\nEnter your Alpaca Paper Trading credentials:")
    api_key = input("API Key: ").strip()
    api_secret = input("Secret Key: ").strip()
    
    if not api_key or not api_secret:
        print("❌ Both API key and secret are required!")
        return
    
    try:
        # Initialize the trader
        trader = RalphTrader(api_key, api_secret)
        
        # Ask if user wants to start trading
        print("\nSetup complete! 🎉")
        start_trading = input("Start live paper trading? (y/n): ").strip().lower()
        
        if start_trading == 'y':
            trader.run_trading_bot()
        else:
            print("👋 Trading bot ready. Run again when you want to start!")
            
    except Exception as e:
        print(f"❌ Failed to start trading bot: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you installed: pip install alpaca-py")
        print("2. Check your API keys are correct")
        print("3. Ensure you have paper trading enabled")

if __name__ == "__main__":
    main()