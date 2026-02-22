#!/usr/bin/env python3
"""
TYPHON V1 - Example Usage
Demonstrates how to use Typhon with real/simulated data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
sys.path.append('.')

from typhon_v1 import Typhon, Config

# ============================================================================
# DATA GENERATION (Replace with real data source)
# ============================================================================

def generate_sample_data(ticker: str, days: int = 60, 
                         volume_spike: bool = False) -> pd.DataFrame:
    """
    Generate sample OHLCV data for testing
    
    In production, replace this with:
    - yfinance: df = yf.download(ticker, period='60d')
    - Alpaca: client.get_bars(ticker, ...)
    - Polygon: client.get_aggs(ticker, ...)
    """
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    
    # Base parameters
    base_price = 100.0
    base_volume = 1_000_000
    
    # Generate random walk for price
    returns = np.random.normal(0.001, 0.02, days)
    prices = base_price * np.exp(np.cumsum(returns))
    
    # Generate volume with occasional spikes
    volumes = np.random.normal(base_volume, base_volume * 0.3, days)
    volumes = np.abs(volumes)  # No negative volume
    
    # Add volume spike to recent data if requested
    if volume_spike:
        spike_day = -1  # Last day
        volumes[spike_day] = base_volume * np.random.uniform(2.5, 4.0)
        # Price movement with spike
        returns[spike_day] = np.random.uniform(0.02, 0.05)  # 2-5% move
    
    # Create OHLC from close
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ticker,
        'Open': prices * np.random.uniform(0.99, 1.01, days),
        'High': prices * np.random.uniform(1.00, 1.03, days),
        'Low': prices * np.random.uniform(0.97, 1.00, days),
        'Close': prices,
        'Volume': volumes.astype(int)
    })
    
    return df


def generate_test_universe() -> dict:
    """Generate a test universe of tickers with different patterns"""
    
    print("📊 Generating test data...")
    
    tickers_data = {
        # Normal tickers (no signal)
        'NORMAL1': generate_sample_data('NORMAL1', volume_spike=False),
        'NORMAL2': generate_sample_data('NORMAL2', volume_spike=False),
        'NORMAL3': generate_sample_data('NORMAL3', volume_spike=False),
        
        # Tickers with volume spikes (should generate signals)
        'SPIKE1': generate_sample_data('SPIKE1', volume_spike=True),
        'SPIKE2': generate_sample_data('SPIKE2', volume_spike=True),
        'SPIKE3': generate_sample_data('SPIKE3', volume_spike=True),
    }
    
    print(f"✅ Generated {len(tickers_data)} test tickers\n")
    
    return tickers_data


# ============================================================================
# REAL DATA INTEGRATION EXAMPLES
# ============================================================================

def example_yfinance_integration():
    """
    Example: Using yfinance for real data
    
    Install: pip install yfinance
    """
    try:
        import yfinance as yf
        
        print("📡 Fetching real data from Yahoo Finance...")
        
        tickers = ['AAPL', 'TSLA', 'NVDA', 'AMD', 'META']
        tickers_data = {}
        
        for ticker in tickers:
            df = yf.download(ticker, period='60d', progress=False)
            df = df.reset_index()
            df['Ticker'] = ticker
            tickers_data[ticker] = df
        
        print(f"✅ Fetched {len(tickers_data)} tickers\n")
        
        return tickers_data
    
    except ImportError:
        print("⚠️  yfinance not installed. Run: pip install yfinance")
        return None
    except Exception as e:
        print(f"❌ Error fetching data: {e}")
        return None


def example_alpaca_integration():
    """
    Example: Using Alpaca for real-time data
    
    Install: pip install alpaca-trade-api
    Get keys: https://alpaca.markets
    """
    example_code = """
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from datetime import datetime, timedelta
    
    # Initialize client
    client = StockHistoricalDataClient(
        api_key="YOUR_API_KEY",
        secret_key="YOUR_SECRET_KEY"
    )
    
    # Fetch data
    tickers = ['AAPL', 'TSLA', 'NVDA']
    tickers_data = {}
    
    for ticker in tickers:
        request = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=datetime.now() - timedelta(days=60),
            end=datetime.now()
        )
        
        bars = client.get_stock_bars(request)
        df = bars.df.reset_index()
        df['Ticker'] = ticker
        tickers_data[ticker] = df
    
    return tickers_data
    """
    
    print("💡 Alpaca Integration Example:")
    print(example_code)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_basic_example():
    """Run basic example with simulated data"""
    
    print("\n" + "="*100)
    print("🌪️  TYPHON V1 - BASIC EXAMPLE")
    print("="*100 + "\n")
    
    # Initialize Typhon
    config = Config()
    config.MIN_QUALITY_SCORE = 50  # Lower threshold for demo
    typhon = Typhon(config)
    
    # Generate test data
    tickers_data = generate_test_universe()
    
    # Scan for signals
    print("🔍 Scanning market for volume signals...\n")
    signals = typhon.scan_market(tickers_data)
    
    # Display results
    typhon.display_signals(signals)
    
    # Show top signals
    if signals:
        print("\n📊 SIGNAL ANALYSIS:")
        print("-"*100)
        
        top_signals = typhon.get_top_signals(signals, n=3)
        
        for signal in top_signals:
            risk_reward = (signal.take_profit - signal.entry_price) / (signal.entry_price - signal.stop_loss)
            
            print(f"\n{signal.ticker}:")
            print(f"  Entry: ${signal.entry_price:.2f}")
            print(f"  Stop Loss: ${signal.stop_loss:.2f} ({((signal.stop_loss/signal.entry_price - 1)*100):.1f}%)")
            print(f"  Take Profit: ${signal.take_profit:.2f} ({((signal.take_profit/signal.entry_price - 1)*100):.1f}%)")
            print(f"  Risk/Reward: 1:{risk_reward:.1f}")
            print(f"  Pattern: {signal.pattern.value}")
        
        print("\n" + "-"*100)


def run_real_data_example():
    """Run example with real market data"""
    
    print("\n" + "="*100)
    print("🌪️  TYPHON V1 - REAL DATA EXAMPLE")
    print("="*100 + "\n")
    
    # Try to fetch real data
    tickers_data = example_yfinance_integration()
    
    if tickers_data is None:
        print("⚠️  Falling back to simulated data\n")
        run_basic_example()
        return
    
    # Initialize Typhon
    typhon = Typhon()
    
    # Scan for signals
    signals = typhon.scan_market(tickers_data)
    
    # Display results
    typhon.display_signals(signals)


def show_configuration():
    """Display current configuration"""
    
    print("\n" + "="*100)
    print("⚙️  TYPHON CONFIGURATION")
    print("="*100 + "\n")
    
    config = Config()
    
    print("Volume Thresholds:")
    print(f"  • Volume Ratio: {config.VOLUME_THRESHOLD}x average")
    print(f"  • Z-Score: {config.ZSCORE_THRESHOLD} standard deviations")
    
    print("\nFilters:")
    print(f"  • Minimum Price: ${config.MIN_PRICE}")
    print(f"  • Minimum Average Volume: {config.MIN_AVG_VOLUME:,}")
    
    print("\nAnalysis Periods:")
    print(f"  • Lookback Period: {config.LOOKBACK_PERIOD} days")
    print(f"  • Short-term Period: {config.SHORT_TERM_PERIOD} days")
    
    print("\nQuality Scoring:")
    print(f"  • Minimum Quality Score: {config.MIN_QUALITY_SCORE}/100")
    
    print("\nAlerts:")
    print(f"  • Cooldown Period: {config.ALERT_COOLDOWN}s")
    
    print("\n" + "="*100 + "\n")


# ============================================================================
# CLI INTERFACE
# ============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == 'config':
            show_configuration()
        
        elif command == 'real':
            run_real_data_example()
        
        elif command == 'demo':
            run_basic_example()
        
        elif command == 'help':
            print("\n🌪️  TYPHON V1 - Usage")
            print("-"*50)
            print("python example_usage.py demo   - Run with simulated data")
            print("python example_usage.py real   - Run with real market data")
            print("python example_usage.py config - Show configuration")
            print("python example_usage.py help   - Show this message")
            print()
        
        else:
            print(f"❌ Unknown command: {command}")
            print("Run 'python example_usage.py help' for usage")
    
    else:
        # Default: run basic example
        run_basic_example()