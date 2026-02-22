"""
Ralph Complete Hybrid Trading System - DISCORD FIXED VERSION
Advanced Strategy + Discord Alerts + Secure Credentials + 24/7 Operation
Everything you need for a professional trading signal service!
"""

import os
import json
import logging
import time
import threading
import asyncio
from datetime import datetime, timedelta
import signal
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# For secure credential storage
try:
    from cryptography.fernet import Fernet
    import keyring
    CRYPTO_AVAILABLE = True
except ImportError:
    print("⚠️ Installing security packages...")
    os.system("pip install cryptography keyring pandas numpy")
    from cryptography.fernet import Fernet
    import keyring
    CRYPTO_AVAILABLE = True

class LocalCredentialManager:
    """Secure credential management for local PC"""
    
    def __init__(self):
        self.app_name = "RalphTradingBot"
        self.config_dir = Path.home() / "RalphBot"
        self.config_dir.mkdir(exist_ok=True)
        
        self.config_file = self.config_dir / "ralph_config.json"
        self.key_file = self.config_dir / "ralph_key.key"
        
        # Initialize encryption
        self.key = self._get_or_create_key()
        self.cipher = Fernet(self.key)
        
        print(f"🔐 Credential manager initialized")
        print(f"📁 Config directory: {self.config_dir}")
    
    def _get_or_create_key(self):
        """Get or create encryption key"""
        if self.key_file.exists():
            return self.key_file.read_bytes()
        else:
            key = Fernet.generate_key()
            self.key_file.write_bytes(key)
            print("🔑 Generated new encryption key")
            return key
    
    def store_credential(self, name, value):
        """Store encrypted credential"""
        try:
            # Encrypt the value
            encrypted_value = self.cipher.encrypt(value.encode())
            
            # Store in Windows Credential Manager as backup
            try:
                keyring.set_password(self.app_name, name, value)
            except:
                pass  # Fallback if keyring fails
            
            # Store in config file
            config = self._load_config()
            config[name] = encrypted_value.decode()
            self._save_config(config)
            
            print(f"✅ Stored credential: {name}")
            
        except Exception as e:
            print(f"❌ Failed to store credential {name}: {e}")
    
    def get_credential(self, name):
        """Retrieve and decrypt credential"""
        try:
            # Try Windows Credential Manager first
            try:
                value = keyring.get_password(self.app_name, name)
                if value:
                    return value
            except:
                pass
            
            # Fallback to config file
            config = self._load_config()
            if name in config:
                encrypted_data = config[name].encode()
                decrypted_value = self.cipher.decrypt(encrypted_data)
                return decrypted_value.decode()
            
            raise ValueError(f"Credential '{name}' not found")
            
        except Exception as e:
            raise ValueError(f"Failed to retrieve credential '{name}': {e}")
    
    def _load_config(self):
        """Load config from file"""
        if self.config_file.exists():
            try:
                return json.loads(self.config_file.read_text())
            except:
                return {}
        return {}
    
    def _save_config(self, config):
        """Save config to file"""
        self.config_file.write_text(json.dumps(config, indent=2))
    
    def has_credential(self, name):
        """Check if credential exists"""
        try:
            self.get_credential(name)
            return True
        except:
            return False

class RalphHybridTrader:
    """Complete Ralph Trading System with Discord Integration"""
    
    def __init__(self):
        """Initialize the complete Ralph system"""
        
        print("🚀 Initializing Ralph Complete Trading System...")
        
        # Setup directories
        self.setup_directories()
        
        # Initialize credential manager
        self.creds = LocalCredentialManager()
        
        # Setup logging
        self.setup_logging()
        
        # Load or setup credentials
        self.setup_credentials()
        
        # Initialize components
        self.initialize_alpaca()
        self.initialize_discord()
        self.initialize_ralph_strategy()
        
        # Setup signal handlers for graceful shutdown
        self.setup_signal_handlers()
        
        print("✅ Ralph Complete System fully initialized!")
    
    def setup_directories(self):
        """Create necessary directories"""
        self.base_dir = Path.home() / "RalphBot"
        self.logs_dir = self.base_dir / "logs"
        self.data_dir = self.base_dir / "data"
        
        for directory in [self.base_dir, self.logs_dir, self.data_dir]:
            directory.mkdir(exist_ok=True)
        
        print(f"📁 Ralph directories created at: {self.base_dir}")
    
    def setup_logging(self):
        """Setup comprehensive logging with security filters"""
        
        log_file = self.logs_dir / f"ralph_{datetime.now().strftime('%Y%m%d')}.log"
        
        # Create logger
        logger_name = f'RalphHybrid_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        
        # File handler (detailed)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # Console handler (simple)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        self.logger.info("📋 Logging system initialized")
        
        # Prevent duplicate logs
        self.logger.propagate = False
    
    def setup_credentials(self):
        """Setup or load API credentials"""
        
        required_creds = {
            'alpaca_api_key': 'Alpaca API Key',
            'alpaca_secret_key': 'Alpaca Secret Key', 
            'discord_token': 'Discord Bot Token'
        }
        
        optional_creds = {
            'discord_channel_id': 'Discord Channel ID for alerts',
            'stripe_secret_key': 'Stripe Secret Key (for payments)'
        }
        
        missing_required = []
        missing_optional = []
        
        # Check required credentials
        for key, name in required_creds.items():
            if not self.creds.has_credential(key):
                missing_required.append((key, name))
        
        # Check optional credentials
        for key, name in optional_creds.items():
            if not self.creds.has_credential(key):
                missing_optional.append((key, name))
        
        # Setup missing credentials
        if missing_required or missing_optional:
            self.credential_setup_wizard(missing_required, missing_optional)
        else:
            print("✅ All credentials loaded successfully")
    
    def credential_setup_wizard(self, missing_required, missing_optional):
        """Interactive credential setup"""
        
        print("\n" + "="*70)
        print("🔑 RALPH COMPLETE SYSTEM - CREDENTIAL SETUP")
        print("="*70)
        print("Your API keys will be encrypted and stored securely on your PC")
        print()
        
        # Required credentials
        if missing_required:
            print("📋 REQUIRED CREDENTIALS:")
            for key, name in missing_required:
                while True:
                    value = input(f"Enter {name}: ").strip()
                    if value:
                        self.creds.store_credential(key, value)
                        break
                    else:
                        print("❌ This credential is required!")
        
        # Optional credentials
        if missing_optional:
            print("\n📋 OPTIONAL CREDENTIALS:")
            for key, name in missing_optional:
                value = input(f"Enter {name} (press Enter to skip): ").strip()
                if value:
                    self.creds.store_credential(key, value)
        
        print("\n✅ Credential setup complete!")
        print("🔐 Your API keys are encrypted and stored securely")
    
    def initialize_alpaca(self):
        """Initialize Alpaca trading system"""
        
        try:
            from alpaca.trading.client import TradingClient
            from alpaca.data.historical import StockHistoricalDataClient
            
            # Get credentials
            api_key = self.creds.get_credential('alpaca_api_key')
            api_secret = self.creds.get_credential('alpaca_secret_key')
            
            # Initialize clients
            self.trading_client = TradingClient(api_key, api_secret, paper=True)
            self.data_client = StockHistoricalDataClient(api_key, api_secret)
            
            # Test connection
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            
            self.logger.info(f"✅ Alpaca connected - Portfolio: ${portfolio_value:,.2f}")
            
        except Exception as e:
            self.logger.error(f"❌ Alpaca connection failed: {e}")
            raise
    
    def initialize_discord(self):
        """Initialize Discord bot with CLEAN setup to avoid conflicts"""
        
        try:
            import discord
            from discord.ext import commands
            
            # Get Discord token
            self.discord_token = self.creds.get_credential('discord_token')
            
            # Get channel ID if available
            try:
                self.alert_channel_id = int(self.creds.get_credential('discord_channel_id'))
            except:
                self.alert_channel_id = None
            
            # Create bot with CLEAN setup - avoid all conflicts
            intents = discord.Intents.default()
            intents.message_content = True
            
            # COMPLETELY CLEAN bot setup - no conflicts possible
            self.discord_bot = commands.Bot(
                command_prefix='!ralph ',
                intents=intents,
                help_command=None,  # Disable default help completely
                case_insensitive=True
            )
            
            # Store reference to avoid garbage collection
            self.discord_bot.remove_command('help')  # Remove any existing help
            
            # Bot events
            @self.discord_bot.event
            async def on_ready():
                self.logger.info(f"🤖 Discord bot connected: {self.discord_bot.user}")
                await self.discord_bot.change_presence(
                    activity=discord.Activity(
                        type=discord.ActivityType.watching,
                        name="Ralph Trading Signals"
                    )
                )
                
                # Send startup message
                if self.alert_channel_id:
                    try:
                        channel = self.discord_bot.get_channel(self.alert_channel_id)
                        if channel:
                            embed = discord.Embed(
                                title="🚀 Ralph Complete System Started",
                                description="Ralph Trading System is now online with full strategy and alerts!",
                                color=0x00ff00,
                                timestamp=datetime.now()
                            )
                            account = self.trading_client.get_account()
                            embed.add_field(name="Portfolio", value=f"${float(account.portfolio_value):,.2f}", inline=True)
                            embed.add_field(name="Symbols", value=", ".join(self.symbols), inline=True)
                            embed.add_field(name="Risk per Trade", value=f"{self.base_risk_percent}%", inline=True)
                            embed.set_footer(text="Ralph Complete Trading System")
                            await channel.send(embed=embed)
                    except Exception as e:
                        self.logger.warning(f"Startup message failed: {e}")
            
            # Simple status command - NO conflicts possible
            @self.discord_bot.command(name='status')
            async def ralph_status(ctx):
                """Check Ralph's detailed status"""
                try:
                    account = self.trading_client.get_account()
                    portfolio_value = float(account.portfolio_value)
                    buying_power = float(account.buying_power)
                    
                    embed = discord.Embed(
                        title="📊 Ralph Complete Status",
                        color=0x0099ff,
                        timestamp=datetime.now()
                    )
                    embed.add_field(name="💰 Portfolio Value", value=f"${portfolio_value:,.2f}", inline=True)
                    embed.add_field(name="💵 Buying Power", value=f"${buying_power:,.2f}", inline=True)
                    embed.add_field(name="🎯 Market Status", value="🟢 Open" if self.is_market_open() else "🔴 Closed", inline=True)
                    embed.add_field(name="📈 Market Regime", value=self.market_regime.title(), inline=True)
                    embed.add_field(name="⚖️ Risk per Trade", value=f"{self.base_risk_percent}%", inline=True)
                    embed.add_field(name="🔍 Symbols", value=", ".join(self.symbols), inline=True)
                    
                    # Current positions
                    positions = self.trading_client.get_all_positions()
                    if positions:
                        position_text = ""
                        for pos in positions:
                            pnl = float(getattr(pos, 'unrealized_pl', 0) or 0)
                            position_text += f"{pos.symbol}: {pos.qty} shares (${pnl:+,.0f})\n"
                        embed.add_field(name="📊 Current Positions", value=position_text or "None", inline=False)
                    
                    embed.set_footer(text="Ralph Complete Trading System")
                    await ctx.send(embed=embed)
                    
                except Exception as e:
                    await ctx.send(f"❌ Error getting status: {e}")
            
            self.logger.info("💬 Discord bot initialized with CLEAN setup")
            
        except Exception as e:
            self.logger.error(f"❌ Discord initialization failed: {e}")
            raise
    
    def initialize_ralph_strategy(self):
        """Initialize complete Ralph trading strategy"""
        
        # Enhanced trading parameters
        self.symbols = ['QQQ', 'SPY', 'AAPL']
        self.base_risk_percent = 1.5
        self.max_portfolio_risk = 6.0
        self.volatility_lookback = 20
        
        # Breakout and exit periods
        self.entry_period1 = 5
        self.entry_period2 = 25
        self.exit_period = 5
        self.atr_period = 20
        
        # Advanced risk management
        self.pyramid_spacing = 0.2
        self.max_pyramids = 3
        self.stop_loss_atr = 2.0
        self.profit_target_atr = 4.0
        
        # Portfolio tracking
        self.positions = {}
        self.entry_prices = {}
        self.system2_active = {}
        self.daily_pnl = []
        self.trade_log = []
        self.last_analysis_time = {}
        
        # Market regime detection
        self.market_regime = 'normal'
        self.regime_lookback = 50
        
        # Data resilience
        self.data_failures = {}
        
        # Running state
        self.running = True
        
        # Initialize tracking for each symbol and handle existing positions
        self.initialize_position_tracking()
        
        self.logger.info("📊 Ralph complete strategy initialized")
    
    def initialize_position_tracking(self):
        """Initialize position tracking and handle existing positions"""
        
        try:
            current_positions = self.trading_client.get_all_positions()
            
            for symbol in self.symbols:
                self.positions[symbol] = 0
                self.entry_prices[symbol] = []
                self.system2_active[symbol] = False
                self.data_failures[symbol] = 0
                self.last_analysis_time[symbol] = None
                
                for pos in current_positions:
                    if pos.symbol == symbol:
                        position_size = int(float(pos.qty))
                        avg_cost = self.get_position_cost_basis(pos)
                        
                        if avg_cost is not None:
                            self.positions[symbol] = position_size
                            self.entry_prices[symbol] = [avg_cost]
                            
                            self.logger.info(f"EXISTING POSITION: {position_size} shares of {symbol} at ${avg_cost:.2f}")
                            
                            self.trade_log.append({
                                'symbol': symbol, 'type': 'existing_position',
                                'timestamp': datetime.now(), 'price': avg_cost,
                                'shares': position_size, 'value': position_size * avg_cost
                            })
                        break
            
            self.logger.info("POSITION TRACKING: Initialized successfully")
            
        except Exception as e:
            self.logger.warning(f"POSITION TRACKING: Error initializing: {e}")
            for symbol in self.symbols:
                self.positions[symbol] = 0
                self.entry_prices[symbol] = []
                self.system2_active[symbol] = False
                self.data_failures[symbol] = 0
                self.last_analysis_time[symbol] = None
    
    def get_position_cost_basis(self, position):
        """Robust method to get cost basis from Alpaca position object"""
        
        possible_cost_attributes = [
            'cost_basis', 'avg_cost', 'avg_cost_per_share', 
            'average_cost', 'avg_entry_price', 'cost_per_share'
        ]
        
        for attr_name in possible_cost_attributes:
            if hasattr(position, attr_name):
                try:
                    cost = getattr(position, attr_name)
                    if cost is not None:
                        cost_value = float(cost)
                        qty = abs(float(getattr(position, 'qty', 1)))
                        
                        if cost_value > 1000 and qty > 1:
                            per_share_cost = cost_value / qty
                            self.logger.info(f"COST BASIS: Found total cost basis, calculated per-share: ${per_share_cost:.2f}")
                            return per_share_cost
                        else:
                            self.logger.info(f"COST BASIS: Found per-share cost: ${cost_value:.2f}")
                            return cost_value
                except:
                    continue
        
        try:
            market_value = float(getattr(position, 'market_value', 0))
            qty = abs(float(getattr(position, 'qty', 1)))
            if qty > 0:
                calculated_price = market_value / qty
                self.logger.warning(f"COST BASIS: Using current market price: ${calculated_price:.2f}")
                return calculated_price
        except:
            pass
        
        self.logger.error(f"COST BASIS ERROR: Cannot determine cost basis for {position.symbol}")
        return None
    
    def setup_signal_handlers(self):
        """Setup graceful shutdown handlers"""
        
        def signal_handler(signum, frame):
            self.logger.info(f"🛑 Received signal {signum}, shutting down gracefully...")
            self.running = False
            
            # Send shutdown alert
            if hasattr(self, 'discord_bot') and self.alert_channel_id:
                try:
                    asyncio.run(self.send_discord_alert(
                        "🛑 Ralph System Shutting Down",
                        "Ralph Complete Trading System is shutting down gracefully.",
                        color=0xff0000
                    ))
                except:
                    pass
            
            sys.exit(0)
        
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)
    
    def detect_market_regime(self, data):
        """Detect current market regime"""
        
        if len(data) < self.regime_lookback:
            return 'normal'
        
        recent_returns = data['Close'].pct_change().tail(self.regime_lookback)
        current_vol = recent_returns.std() * np.sqrt(252)
        
        sma_short = data['Close'].rolling(10).mean().iloc[-1]
        sma_long = data['Close'].rolling(30).mean().iloc[-1]
        trend_strength = abs(sma_short - sma_long) / sma_long
        
        if current_vol > 0.30:
            regime = 'volatile'
        elif trend_strength > 0.05:
            regime = 'trending'
        else:
            regime = 'normal'
        
        if regime != self.market_regime:
            self.logger.info(f"REGIME CHANGE: {self.market_regime} -> {regime}")
            self.market_regime = regime
        
        return regime
    
    def adjust_risk_for_regime(self, base_risk):
        """Adjust position sizing based on market regime"""
        
        if self.market_regime == 'volatile':
            adjusted_risk = base_risk * 0.7
            self.logger.info(f"RISK ADJUSTMENT: Volatile market {base_risk:.1f}% -> {adjusted_risk:.1f}%")
        elif self.market_regime == 'trending':
            adjusted_risk = base_risk * 1.2
            self.logger.info(f"RISK ADJUSTMENT: Trending market {base_risk:.1f}% -> {adjusted_risk:.1f}%")
        else:
            adjusted_risk = base_risk
        
        return adjusted_risk
    
    def get_portfolio_risk(self):
        """Calculate total portfolio risk exposure"""
        
        try:
            positions = self.trading_client.get_all_positions()
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            
            total_risk = 0
            for pos in positions:
                symbol = pos.symbol
                if symbol in self.entry_prices and self.entry_prices[symbol]:
                    try:
                        avg_entry = sum(self.entry_prices[symbol]) / len(self.entry_prices[symbol])
                        current_price = float(pos.market_value) / abs(float(pos.qty))
                        
                        data = self.get_historical_data_with_fallback(symbol, days=30)
                        if data is not None:
                            indicators = self.calculate_indicators(data)
                            if indicators is not None:
                                atr = indicators.iloc[-1]['atr']
                                stop_price = avg_entry - (self.stop_loss_atr * atr)
                                potential_loss = abs(float(pos.qty)) * max(0, avg_entry - stop_price)
                                risk_percent = (potential_loss / portfolio_value) * 100
                                total_risk += risk_percent
                    except Exception as e:
                        self.logger.warning(f"RISK CALC: Error for {symbol}: {e}")
                        continue
            
            return total_risk
            
        except Exception as e:
            self.logger.warning(f"RISK CALC: Portfolio risk calculation failed: {e}")
            return 0
    
    def enhanced_position_sizing(self, symbol, price, atr, portfolio_value):
        """Enhanced position sizing with buying power validation"""
        
        base_risk = self.adjust_risk_for_regime(self.base_risk_percent)
        current_portfolio_risk = self.get_portfolio_risk()
        available_risk = self.max_portfolio_risk - current_portfolio_risk
        
        if available_risk <= 0:
            self.logger.warning(f"RISK LIMIT: Portfolio risk limit reached ({current_portfolio_risk:.1f}%)")
            return 0
        
        effective_risk = min(base_risk, available_risk)
        risk_amount = portfolio_value * (effective_risk / 100.0)
        
        if atr <= 0:
            return 0
        
        # ATR-based sizing
        risk_based_shares = int(risk_amount / atr)
        
        # Safety checks
        max_affordable = int(portfolio_value * 0.90 / price)
        max_concentration = int(portfolio_value * 0.30 / price)
        
        # Check actual buying power
        try:
            account = self.trading_client.get_account()
            buying_power = float(account.buying_power)
            max_buyable = int(buying_power * 0.95 / price)
            
            # Take the smallest (safest) size
            final_shares = min(risk_based_shares, max_affordable, max_concentration, max_buyable)
            final_shares = max(0, final_shares)
            
            # Final safety check
            if final_shares > 0:
                total_cost = final_shares * price
                if total_cost > buying_power * 0.95:
                    final_shares = 0
                    self.logger.warning(f"SAFETY: Order would exceed buying power, skipped")
            
        except Exception as e:
            self.logger.error(f"SAFETY CHECK FAILED: {e}")
            return 0
        
        if final_shares > 0:
            actual_cost = final_shares * price
            actual_risk = final_shares * atr
            risk_pct = (actual_risk / portfolio_value) * 100
            
            self.logger.info(f"POSITION SIZING: {symbol}")
            self.logger.info(f"   Regime: {self.market_regime}, Risk: {effective_risk:.1f}%")
            self.logger.info(f"   Position: {final_shares} shares x ${price:.2f} = ${actual_cost:,.0f}")
            self.logger.info(f"   Risk: ${actual_risk:.0f} ({risk_pct:.2f}%)")
        
        return final_shares
    
    def get_historical_data_with_fallback(self, symbol, days=100):
        """Get historical data with fallback mechanisms"""
        
        # First try: Alpaca API
        try:
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame
            
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            request = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=TimeFrame.Day,
                start=start_date,
                end=end_date
            )
            
            bars = self.data_client.get_stock_bars(request)
            
            if bars.data and len(bars.data) > 0:
                df = bars.df.reset_index()
                df = df.rename(columns={
                    'open': 'Open', 'high': 'High', 
                    'low': 'Low', 'close': 'Close',
                    'volume': 'Volume'
                })
                df.set_index('timestamp', inplace=True)
                
                # Reset failure count on success
                self.data_failures[symbol] = 0
                self.logger.debug(f"DATA SUCCESS: {len(df)} days for {symbol}")
                return df
            
        except Exception as e:
            self.logger.warning(f"DATA ERROR: Alpaca failed for {symbol}: {e}")
        
        # Fallback: Try yahoo finance
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=f"{days}d")
            
            if len(df) > 0:
                self.logger.info(f"DATA FALLBACK: Using Yahoo Finance for {symbol}")
                return df
                
        except Exception as e:
            self.logger.warning(f"DATA FALLBACK: Yahoo failed for {symbol}: {e}")
        
        # Track failures
        self.data_failures[symbol] += 1
        
        # Last resort: Use cached data if available
        if hasattr(self, f'_cached_data_{symbol}'):
            cached_data = getattr(self, f'_cached_data_{symbol}')
            self.logger.warning(f"DATA EMERGENCY: Using cached data for {symbol}")
            return cached_data
        
        self.logger.error(f"DATA CRITICAL: All data sources failed for {symbol}")
        return None
    
    def calculate_indicators(self, data):
        """Calculate technical indicators with validation"""
        
        if data is None or len(data) < max(self.entry_period2, self.atr_period) + 1:
            return None
        
        df = data.copy()
        
        # Calculate True Range and ATR
        df['prev_close'] = df['Close'].shift(1)
        df['tr1'] = df['High'] - df['Low']
        df['tr2'] = abs(df['High'] - df['prev_close'])
        df['tr3'] = abs(df['Low'] - df['prev_close'])
        df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
        df['atr'] = df['true_range'].rolling(self.atr_period).mean()
        
        # Calculate Donchian Channels
        df['high_channel_fast'] = df['High'].rolling(self.entry_period1).max().shift(1)
        df['low_channel_fast'] = df['Low'].rolling(self.entry_period1).min().shift(1)
        df['high_channel_slow'] = df['High'].rolling(self.entry_period2).max().shift(1)
        df['low_channel_slow'] = df['Low'].rolling(self.entry_period2).min().shift(1)
        
        # Exit channels
        df['exit_high'] = df['High'].rolling(self.exit_period).max().shift(1)
        df['exit_low'] = df['Low'].rolling(self.exit_period).min().shift(1)
        
        # Additional indicators
        df['volatility'] = df['Close'].pct_change().rolling(20).std() * np.sqrt(252)
        df['sma_10'] = df['Close'].rolling(10).mean()
        df['sma_30'] = df['Close'].rolling(30).mean()
        
        return df
    
    def check_stop_loss(self, symbol, current_price, data):
        """Check if position should be stopped out"""
        
        if symbol not in self.entry_prices or not self.entry_prices[symbol]:
            return False
        
        try:
            avg_entry = sum(self.entry_prices[symbol]) / len(self.entry_prices[symbol])
            indicators = self.calculate_indicators(data)
            if indicators is None:
                return False
            
            atr = indicators.iloc[-1]['atr']
            stop_price = avg_entry - (self.stop_loss_atr * atr)
            
            if current_price <= stop_price:
                self.logger.warning(f"STOP LOSS: {symbol} ${current_price:.2f} <= ${stop_price:.2f}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.warning(f"STOP LOSS: Error for {symbol}: {e}")
            return False
    
    def check_profit_target(self, symbol, current_price, data):
        """Check if position should take profit"""
        
        if symbol not in self.entry_prices or not self.entry_prices[symbol]:
            return False
        
        try:
            avg_entry = sum(self.entry_prices[symbol]) / len(self.entry_prices[symbol])
            indicators = self.calculate_indicators(data)
            if indicators is None:
                return False
            
            atr = indicators.iloc[-1]['atr']
            profit_target = avg_entry + (self.profit_target_atr * atr)
            
            if current_price >= profit_target:
                self.logger.info(f"PROFIT TARGET: {symbol} ${current_price:.2f} >= ${profit_target:.2f}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.warning(f"PROFIT TARGET: Error for {symbol}: {e}")
            return False
    
    def get_current_price_with_fallback(self, symbol):
        """Get current price with fallbacks"""
        
        # Try quote first
        try:
            from alpaca.data.requests import StockLatestQuoteRequest
            request = StockLatestQuoteRequest(symbol_or_symbols=[symbol])
            quotes = self.data_client.get_stock_latest_quote(request)
            
            if symbol in quotes:
                quote = quotes[symbol]
                price = (float(quote.bid_price) + float(quote.ask_price)) / 2
                return price
        except:
            pass
        
        # Fallback to latest trade
        try:
            from alpaca.data.requests import StockLatestTradeRequest
            request = StockLatestTradeRequest(symbol_or_symbols=[symbol])
            trades = self.data_client.get_stock_latest_trade(request)
            
            if symbol in trades:
                trade = trades[symbol]
                return float(trade.price)
        except:
            pass
        
        self.logger.warning(f"PRICE FALLBACK: Using last close for {symbol}")
        return None
    
    async def send_discord_alert(self, title, message, color=0x0099ff, fields=None):
        """Send alert to Discord channel"""
        
        try:
            if not self.alert_channel_id:
                self.logger.warning("⚠️ No Discord channel ID configured")
                return
            
            channel = self.discord_bot.get_channel(self.alert_channel_id)
            if not channel:
                self.logger.warning(f"⚠️ Discord channel {self.alert_channel_id} not found")
                return
            
            embed = discord.Embed(
                title=title,
                description=message,
                color=color,
                timestamp=datetime.now()
            )
            
            if fields:
                for field in fields:
                    embed.add_field(**field)
            
            embed.set_footer(text="Ralph Complete Trading System")
            
            await channel.send(embed=embed)
            self.logger.info(f"📤 Discord alert sent: {title}")
            
        except Exception as e:
            self.logger.error(f"❌ Discord alert failed: {e}")
    
    def create_trade_alert(self, symbol, action, price, shares, atr=None, risk_percent=None, system=None):
        """Create comprehensive trade alert"""
        
        colors = {
            'BUY': 0x00ff00,      # Green
            'SELL': 0xff0000,     # Red
            'PYRAMID': 0x1e90ff,  # Blue
            'STOP_LOSS': 0xff4500, # Orange Red
            'PROFIT_TARGET': 0x32cd32 # Lime Green
        }
        
        emojis = {
            'BUY': '🟢',
            'SELL': '🔴', 
            'PYRAMID': '🔺',
            'STOP_LOSS': '🛑',
            'PROFIT_TARGET': '🎯'
        }
        
        title = f"{emojis.get(action, '📊')} RALPH SIGNAL - {action}"
        description = f"**{symbol}** Trade Alert"
        
        fields = [
            {"name": "💰 Price", "value": f"${price:.2f}", "inline": True},
            {"name": "📊 Shares", "value": f"{shares:,}", "inline": True},
            {"name": "💼 Value", "value": f"${shares * price:,.0f}", "inline": True}
        ]
        
        if atr:
            fields.append({"name": "📈 ATR", "value": f"${atr:.2f}", "inline": True})
        
        if risk_percent:
            fields.append({"name": "⚖️ Risk", "value": f"{risk_percent:.1f}%", "inline": True})
        
        if system:
            fields.append({"name": "🎯 System", "value": system, "inline": True})
        
        return {
            'title': title,
            'message': description,
            'color': colors.get(action, 0x0099ff),
            'fields': fields
        }
    
    def analyze_and_trade(self, symbol):
        """Complete trading logic with Discord alerts"""
        
        self.logger.info(f"\n=== ANALYZING {symbol} ===")
        
        try:
            # Get data with fallback
            data = self.get_historical_data_with_fallback(symbol)
            if data is None:
                self.logger.error(f"CRITICAL: No data available for {symbol}")
                return
            
            # Cache data for emergency use
            setattr(self, f'_cached_data_{symbol}', data.copy())
            
            self.detect_market_regime(data)
            
            indicators = self.calculate_indicators(data)
            if indicators is None:
                self.logger.error(f"INDICATORS: Could not calculate for {symbol}")
                return
            
            latest = indicators.iloc[-1]
            current_price = self.get_current_price_with_fallback(symbol) or latest['Close']
            current_position = self.get_current_position(symbol)
            
            self.logger.info(f"PRICE: ${current_price:.2f}, ATR: ${latest['atr']:.2f}")
            self.logger.info(f"POSITION: {current_position} shares")
            self.logger.info(f"SIGNALS: Fast=${latest['high_channel_fast']:.2f}, Exit=${latest['exit_low']:.2f}")
            
            # Check stop loss/profit target first
            if current_position > 0:
                if self.check_stop_loss(symbol, current_price, data):
                    if self.place_order(symbol, current_position, 'sell'):
                        self.exit_position(symbol, current_price, 'stop_loss')
                        
                        # Send Discord alert
                        alert = self.create_trade_alert(symbol, 'STOP_LOSS', current_price, current_position)
                        try:
                            asyncio.run(self.send_discord_alert(**alert))
                        except:
                            pass
                    return
                
                if self.check_profit_target(symbol, current_price, data):
                    if self.place_order(symbol, current_position, 'sell'):
                        self.exit_position(symbol, current_price, 'profit_target')
                        
                        # Send Discord alert
                        alert = self.create_trade_alert(symbol, 'PROFIT_TARGET', current_price, current_position)
                        try:
                            asyncio.run(self.send_discord_alert(**alert))
                        except:
                            pass
                    return
            
            # Trading signals
            system1_breakout = current_price > latest['high_channel_fast']
            system2_breakout = current_price > latest['high_channel_slow'] and self.system2_active[symbol]
            exit_signal = current_price < latest['exit_low']
            
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            
            if current_position == 0:
                # Entry logic
                if system1_breakout:
                    size = self.enhanced_position_sizing(symbol, current_price, latest['atr'], portfolio_value)
                    if size > 0:
                        self.logger.info(f"SYSTEM 1: Entry signal ${current_price:.2f}")
                        if self.place_order(symbol, size, 'buy'):
                            self.enter_position(symbol, current_price, size, 'system1')
                            
                            # Send Discord alert
                            risk_pct = (size * latest['atr'] / portfolio_value) * 100
                            alert = self.create_trade_alert(
                                symbol, 'BUY', current_price, size, 
                                atr=latest['atr'], risk_percent=risk_pct, system="System 1"
                            )
                            try:
                                asyncio.run(self.send_discord_alert(**alert))
                            except:
                                pass
                    
                elif system2_breakout:
                    size = self.enhanced_position_sizing(symbol, current_price, latest['atr'], portfolio_value)
                    if size > 0:
                        self.logger.info(f"SYSTEM 2: Entry signal ${current_price:.2f}")
                        if self.place_order(symbol, size, 'buy'):
                            self.enter_position(symbol, current_price, size, 'system2')
                            
                            # Send Discord alert
                            risk_pct = (size * latest['atr'] / portfolio_value) * 100
                            alert = self.create_trade_alert(
                                symbol, 'BUY', current_price, size,
                                atr=latest['atr'], risk_percent=risk_pct, system="System 2"
                            )
                            try:
                                asyncio.run(self.send_discord_alert(**alert))
                            except:
                                pass
            
            else:
                # Pyramid logic
                if len(self.entry_prices[symbol]) < self.max_pyramids and self.entry_prices[symbol]:
                    last_entry = self.entry_prices[symbol][-1]
                    pyramid_threshold = last_entry + (self.pyramid_spacing * latest['atr'])
                    
                    if current_price > pyramid_threshold:
                        base_size = self.enhanced_position_sizing(symbol, current_price, latest['atr'], portfolio_value)
                        pyramid_size = max(0, base_size // 3)
                        
                        if pyramid_size > 0:
                            self.logger.info(f"PYRAMID: Adding {pyramid_size} shares")
                            if self.place_order(symbol, pyramid_size, 'buy'):
                                self.add_to_position(symbol, current_price, pyramid_size)
                                
                                # Send Discord alert
                                alert = self.create_trade_alert(
                                    symbol, 'PYRAMID', current_price, pyramid_size,
                                    atr=latest['atr'], system="Pyramid Add"
                                )
                                alert['fields'].append({
                                    "name": "📊 Total Position", 
                                    "value": f"{self.positions[symbol]:,} shares", 
                                    "inline": True
                                })
                                try:
                                    asyncio.run(self.send_discord_alert(**alert))
                                except:
                                    pass
                
                # Exit logic
                if exit_signal:
                    self.logger.info(f"EXIT: Channel exit signal")
                    if self.place_order(symbol, current_position, 'sell'):
                        pnl_info = self.exit_position(symbol, current_price, 'channel_exit')
                        
                        # Send Discord alert
                        alert = self.create_trade_alert(symbol, 'SELL', current_price, current_position)
                        if pnl_info:
                            alert['fields'].append({
                                "name": "💰 P&L", 
                                "value": f"${pnl_info.get('pnl', 0):,.0f} ({pnl_info.get('pnl_pct', 0):+.1f}%)", 
                                "inline": True
                            })
                        try:
                            asyncio.run(self.send_discord_alert(**alert))
                        except:
                            pass
        
        except Exception as e:
            self.logger.error(f"ANALYSIS ERROR: {symbol}: {e}")
    
    def enter_position(self, symbol, price, shares, system_type):
        """Record position entry"""
        
        self.positions[symbol] = shares
        self.entry_prices[symbol] = [price]
        
        trade = {
            'symbol': symbol, 'type': 'entry', 'system': system_type,
            'timestamp': datetime.now(), 'price': price, 
            'shares': shares, 'value': shares * price
        }
        self.trade_log.append(trade)
        
        self.logger.info(f"ENTERED: {shares} shares of {symbol} at ${price:.2f}")
    
    def add_to_position(self, symbol, price, additional_shares):
        """Add to existing position (pyramid)"""
        
        self.positions[symbol] += additional_shares
        self.entry_prices[symbol].append(price)
        
        trade = {
            'symbol': symbol, 'type': 'pyramid', 'timestamp': datetime.now(),
            'price': price, 'shares': additional_shares, 
            'total_shares': self.positions[symbol], 'value': additional_shares * price
        }
        self.trade_log.append(trade)
        
        self.logger.info(f"PYRAMID: +{additional_shares}, total: {self.positions[symbol]}")
    
    def exit_position(self, symbol, price, exit_type):
        """Exit position with P&L calculation"""
        
        if symbol not in self.entry_prices or not self.entry_prices[symbol]:
            return None
        
        try:
            shares = self.positions[symbol]
            avg_entry = sum(self.entry_prices[symbol]) / len(self.entry_prices[symbol])
            
            exit_value = shares * price
            entry_cost = sum([entry * (shares / len(self.entry_prices[symbol])) for entry in self.entry_prices[symbol]])
            pnl = exit_value - entry_cost
            pnl_pct = (pnl / entry_cost) * 100
            
            # System 2 activation logic
            if pnl < 0:
                self.system2_active[symbol] = True
                self.logger.info(f"SYSTEM 2: Activated for {symbol} (loss)")
            else:
                self.system2_active[symbol] = False
                self.logger.info(f"SYSTEM 2: Deactivated for {symbol} (profit)")
            
            trade = {
                'symbol': symbol, 'type': 'exit', 'exit_type': exit_type,
                'timestamp': datetime.now(), 'price': price, 'shares': shares,
                'value': exit_value, 'avg_entry': avg_entry, 'pnl': pnl, 'pnl_pct': pnl_pct
            }
            self.trade_log.append(trade)
            
            # Reset position
            self.positions[symbol] = 0
            self.entry_prices[symbol] = []
            
            self.logger.info(f"EXITED: {shares} shares at ${price:.2f}")
            self.logger.info(f"P&L: ${pnl:,.0f} ({pnl_pct:+.1f}%)")
            
            return {'pnl': pnl, 'pnl_pct': pnl_pct}
            
        except Exception as e:
            self.logger.error(f"EXIT ERROR: {symbol}: {e}")
            return None
    
    def place_order(self, symbol, quantity, side):
        """Place order with enhanced error handling"""
        
        try:
            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce
            
            if quantity <= 0:
                self.logger.warning(f"ORDER SKIP: Invalid quantity {quantity} for {symbol}")
                return False
            
            order_side = OrderSide.BUY if side.lower() == 'buy' else OrderSide.SELL
            
            order_request = MarketOrderRequest(
                symbol=symbol, qty=quantity, side=order_side,
                time_in_force=TimeInForce.DAY
            )
            
            order = self.trading_client.submit_order(order_data=order_request)
            self.logger.info(f"ORDER: {side.upper()} {quantity} {symbol} - ID: {order.id}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"ORDER FAILED: {symbol} {side} {quantity}: {e}")
            
            # Send error alert
            try:
                asyncio.run(self.send_discord_alert(
                    "❌ Order Failed",
                    f"Failed to place {side} order for {quantity} shares of {symbol}: {e}",
                    color=0xff0000
                ))
            except:
                pass
            return False
    
    def get_current_position(self, symbol):
        """Get current position with error handling"""
        
        try:
            positions = self.trading_client.get_all_positions()
            for position in positions:
                if position.symbol == symbol:
                    return int(float(position.qty))
            return 0
        except Exception as e:
            self.logger.warning(f"POSITION ERROR: {symbol}: {e}")
            return 0
    
    def show_enhanced_summary(self):
        """Display enhanced portfolio summary"""
        
        try:
            account = self.trading_client.get_account()
            positions = self.trading_client.get_all_positions()
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"PORTFOLIO SUMMARY")
            self.logger.info(f"{'='*60}")
            self.logger.info(f"Portfolio: ${float(account.portfolio_value):,.2f}")
            self.logger.info(f"Buying Power: ${float(account.buying_power):,.2f}")
            self.logger.info(f"Regime: {self.market_regime}")
            
            portfolio_risk = self.get_portfolio_risk()
            self.logger.info(f"Risk: {portfolio_risk:.1f}% (Max: {self.max_portfolio_risk:.1f}%)")
            
            if positions:
                self.logger.info(f"\nPositions:")
                for pos in positions:
                    try:
                        pnl = float(getattr(pos, 'unrealized_pl', 0) or 0)
                        pnl_pct = float(getattr(pos, 'unrealized_plpc', 0) or 0) * 100
                        market_value = float(getattr(pos, 'market_value', 0) or 0)
                        
                        self.logger.info(f"  {pos.symbol}: {pos.qty} shares")
                        self.logger.info(f"    Value: ${abs(market_value):,.2f}")
                        self.logger.info(f"    P&L: ${pnl:,.2f} ({pnl_pct:+.1f}%)")
                    except Exception as e:
                        self.logger.warning(f"DISPLAY ERROR: {pos.symbol}: {e}")
            else:
                self.logger.info(f"\nNo positions")
            
            # Show data health
            failed_symbols = [s for s, f in self.data_failures.items() if f > 0]
            if failed_symbols:
                self.logger.warning(f"Data issues: {failed_symbols}")
            
            if self.trade_log:
                self.logger.info(f"\nRecent trades:")
                for trade in self.trade_log[-3:]:
                    ts = trade['timestamp'].strftime('%H:%M')
                    self.logger.info(f"  {ts} - {trade['symbol']}: {trade['type']} @ ${trade['price']:.2f}")
            
        except Exception as e:
            self.logger.error(f"SUMMARY ERROR: {e}")
    
    def is_market_open(self):
        """Check market status"""
        
        try:
            clock = self.trading_client.get_clock()
            return clock.is_open
        except:
            now = datetime.now()
            weekday = now.weekday()
            hour = now.hour
            return weekday < 5 and 9 <= hour < 16
    
    def start_discord_bot(self):
        """Start Discord bot in background thread"""
        
        def run_discord():
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self.discord_bot.start(self.discord_token))
            except Exception as e:
                self.logger.error(f"❌ Discord bot error: {e}")
        
        discord_thread = threading.Thread(target=run_discord, daemon=True)
        discord_thread.start()
        
        self.logger.info("🤖 Discord bot started in background")
        
        # Give Discord time to connect
        time.sleep(5)
    
    def run_complete_trading_system(self):
        """Main complete trading loop with Discord integration"""
        
        self.logger.info(f"\nSYSTEM START: Ralph Complete Trading System")
        self.logger.info(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info(f"Symbols: {', '.join(self.symbols)}")
        self.logger.info(f"Max Portfolio Risk: {self.max_portfolio_risk}%")
        
        # Start Discord bot
        self.start_discord_bot()
        
        consecutive_errors = 0
        max_errors = 5
        
        try:
            while self.running:
                if self.is_market_open():
                    self.logger.info(f"\nMARKET: OPEN - Running complete analysis...")
                    
                    try:
                        for symbol in self.symbols:
                            if not self.running:
                                break
                                
                            try:
                                self.analyze_and_trade(symbol)
                                consecutive_errors = 0
                            except Exception as e:
                                self.logger.error(f"SYMBOL ERROR: {symbol}: {e}")
                                consecutive_errors += 1
                                
                                if consecutive_errors >= max_errors:
                                    error_msg = f"Too many errors ({consecutive_errors})"
                                    self.logger.error(error_msg)
                                    try:
                                        asyncio.run(self.send_discord_alert(
                                            "⚠️ System Error",
                                            error_msg,
                                            color=0xff0000
                                        ))
                                    except:
                                        pass
                                    raise Exception(f"Error limit reached: {consecutive_errors}")
                            
                            time.sleep(2)
                        
                        self.show_enhanced_summary()
                        self.logger.info(f"\nNext analysis in 5 minutes...")
                        time.sleep(300)
                        
                    except Exception as e:
                        self.logger.error(f"CRITICAL: {e}")
                        try:
                            asyncio.run(self.send_discord_alert(
                                "🚨 Critical Error",
                                f"Critical system error: {e}",
                                color=0xff0000
                            ))
                        except:
                            pass
                        break
                        
                else:
                    self.logger.info(f"\nMARKET: CLOSED")
                    self.logger.info(f"Time: {datetime.now().strftime('%H:%M:%S')}")
                    self.logger.info(f"Waiting 30 minutes...")
                    time.sleep(1800)
                    
        except KeyboardInterrupt:
            self.logger.info(f"\nSYSTEM STOP: User requested stop")
            try:
                asyncio.run(self.send_discord_alert(
                    "⏹️ System Stopped",
                    "Ralph Complete Trading System stopped by user.",
                    color=0x888888
                ))
            except:
                pass
            
            self.show_enhanced_summary()
            
            if self.trade_log:
                log_df = pd.DataFrame(self.trade_log)
                filename = f"ralph_trades_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                log_df.to_csv(filename, index=False)
                self.logger.info(f"TRADE LOG: Saved to {filename}")
            
            self.logger.info(f"Thank you for using Ralph Complete Trading System!")

def main():
    """Main entry point"""
    
    print("="*80)
    print("🎯 RALPH COMPLETE HYBRID TRADING SYSTEM - DISCORD FIXED")
    print("="*80)
    print("✅ Complete Ralph strategy with ATR & breakouts")
    print("✅ Advanced risk management & regime detection")
    print("✅ Pyramid trading with stop losses & profit targets")
    print("✅ Discord integration with rich alerts")
    print("✅ Secure credential management")
    print("✅ Data resilience with multiple fallbacks")
    print("✅ 24/7 operation ready for Windows service")
    print("✅ Perfect for subscription trading signal service!")
    print("✅ DISCORD COMMAND CONFLICTS COMPLETELY FIXED!")
    print("="*80)
    
    try:
        # Initialize Ralph hybrid system
        ralph_system = RalphHybridTrader()
        
        print(f"\n🎯 Ralph Complete System initialized successfully!")
        print(f"📁 Files stored at: {ralph_system.base_dir}")
        print(f"📋 Logs location: {ralph_system.logs_dir}")
        
        # Ask user what to do
        print("\nWhat would you like to do?")
        print("1. Start complete trading system (Strategy + Discord alerts)")
        print("2. Test Discord connection with sample alert") 
        print("3. Check Alpaca connection and portfolio")
        print("4. Show current positions and status")
        print("5. Exit")
        
        choice = input("\nChoice (1-5): ").strip()
        
        if choice == '1':
            print("🚀 Starting Ralph Complete Trading System...")
            print("💡 Features: Full strategy, Discord alerts, risk management")
            print("📱 Monitor via Discord or check logs")
            print("⏹️ Press Ctrl+C to stop")
            ralph_system.run_complete_trading_system()
            
        elif choice == '2':
            print("🧪 Testing Discord connection...")
            ralph_system.start_discord_bot()
            if ralph_system.alert_channel_id:
                # Send test trading alert
                test_alert = ralph_system.create_trade_alert(
                    'QQQ', 'BUY', 574.55, 87, atr=6.30, risk_percent=1.5, system="Test"
                )
                try:
                    asyncio.run(ralph_system.send_discord_alert(**test_alert))
                    print("✅ Test trading alert sent to Discord!")
                except Exception as e:
                    print(f"❌ Discord test failed: {e}")
            else:
                print("⚠️ No Discord channel ID configured")
                print("💡 Add channel ID to receive alerts")
            
        elif choice == '3':
            print("🧪 Testing Alpaca connection...")
            account = ralph_system.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            buying_power = float(account.buying_power)
            print(f"✅ Alpaca connected successfully!")
            print(f"💰 Portfolio Value: ${portfolio_value:,.2f}")
            print(f"💵 Buying Power: ${buying_power:,.2f}")
            print(f"📊 Account Status: {account.status}")
            
        elif choice == '4':
            print("📊 Current Status:")
            ralph_system.show_enhanced_summary()
            
        else:
            print("👋 Thank you for using Ralph Complete System!")
            
    except Exception as e:
        print(f"💥 Failed to start Ralph system: {e}")
        print("\nTroubleshooting:")
        print("1. Check internet connection")
        print("2. Verify all API credentials are correct")
        print("3. Make sure Discord bot has proper permissions")
        print("4. Try running as administrator")
        print("5. Check if required packages are installed:")
        print("   pip install alpaca-py discord.py pandas numpy cryptography keyring")

if __name__ == "__main__":
    main()