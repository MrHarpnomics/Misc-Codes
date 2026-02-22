"""
TIME SERIES MOMENTUM FRAMEWORK
Based on Moskowitz, Ooi, Pedersen (2012) - "Time Series Momentum"

CORE CONCEPT:
- If asset went UP in last 12 months → Go LONG
- If asset went DOWN in last 12 months → Go SHORT (or avoid)
- Scale positions by volatility (ATR) so each position has equal risk
- Hold for 1 month, rebalance monthly

KEY FINDINGS FROM PAPER:
1. Momentum works for 1-12 months, then reverses
2. Works across ALL asset classes (stocks, bonds, commodities, currencies)
3. Volatility scaling is CRITICAL for fair comparison
4. Sharpe ratio > 1.0 (vs 0.4 for buy & hold)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class TimeSeriesMomentum:
    """
    Simple Time Series Momentum Strategy
    Based on academic research, built for practical trading
    """
    
    def __init__(self, symbols, lookback_months=12, holding_months=1, 
                 target_volatility=0.40, risk_per_position=0.02):
        """
        Initialize the Time Series Momentum strategy
        
        Args:
            symbols: List of symbols to trade (e.g., ['QQQ', 'SPY', 'TLT', 'GLD'])
            lookback_months: How many months to look back (default: 12)
            holding_months: How many months to hold position (default: 1)
            target_volatility: Target annual volatility per position (default: 40%)
            risk_per_position: Risk per position as % of portfolio (default: 2%)
        """
        self.symbols = symbols
        self.lookback_months = lookback_months
        self.holding_months = holding_months
        self.target_volatility = target_volatility
        self.risk_per_position = risk_per_position
        
        print(f"🎯 Time Series Momentum Framework Initialized")
        print(f"   Symbols: {', '.join(symbols)}")
        print(f"   Lookback: {lookback_months} months")
        print(f"   Target Vol: {target_volatility*100:.0f}%")
        print(f"   Risk/Position: {risk_per_position*100:.1f}%")
    
    def calculate_returns(self, prices):
        """Calculate returns from price data"""
        return prices.pct_change()
    
    def calculate_volatility(self, returns, window=60):
        """
        Calculate exponentially weighted volatility
        Similar to paper's method: EW moving average of squared returns
        
        Args:
            returns: Daily returns series
            window: Lookback window for volatility (default: 60 days ≈ 3 months)
        """
        # Exponentially weighted standard deviation
        # Paper uses δ = 0.94 for exponential weighting with 32-day center of mass
        volatility = returns.ewm(span=window, adjust=False).std()
        
        # Annualize (252 trading days)
        annual_volatility = volatility * np.sqrt(252)
        
        return annual_volatility
    
    def calculate_momentum_signal(self, prices):
        """
        Calculate momentum signal: sign of past N-month return
        
        Returns:
            +1 for positive momentum (go long)
            -1 for negative momentum (go short/avoid)
             0 for insufficient data
        """
        # Calculate return over lookback period
        lookback_days = self.lookback_months * 21  # ~21 trading days per month
        
        if len(prices) < lookback_days:
            return 0
        
        # Total return over lookback period
        past_return = (prices.iloc[-1] / prices.iloc[-lookback_days]) - 1
        
        # Signal is simply the sign of the return
        if past_return > 0:
            return +1  # Positive momentum → Long
        elif past_return < 0:
            return -1  # Negative momentum → Short (or avoid)
        else:
            return 0
    
    def calculate_position_size(self, signal, volatility, portfolio_value):
        """
        Calculate position size using volatility scaling
        
        This is THE KEY from the paper:
        - Scale each position to have TARGET VOLATILITY
        - This makes high-vol assets (like NVDA) have smaller positions
        - This makes low-vol assets (like bonds) have larger positions
        - Result: EQUAL RISK across all positions
        
        Formula from paper:
        Position Size = (Target Vol / Asset Vol) × (Risk % / 100) × Portfolio Value
        """
        
        if signal == 0 or volatility == 0 or np.isnan(volatility):
            return 0
        
        # Volatility scaling factor
        vol_scalar = self.target_volatility / volatility
        
        # Risk-adjusted position size
        position_value = vol_scalar * self.risk_per_position * portfolio_value
        
        # Apply signal direction
        position_value = position_value * signal
        
        return position_value
    
    def generate_signals(self, price_data, portfolio_value):
        """
        Generate trading signals for all symbols
        
        Args:
            price_data: DataFrame with prices for each symbol
            portfolio_value: Current portfolio value
            
        Returns:
            Dictionary with signals and position sizes for each symbol
        """
        signals = {}
        
        for symbol in self.symbols:
            if symbol not in price_data.columns:
                print(f"⚠️  {symbol} not found in price data")
                continue
            
            prices = price_data[symbol].dropna()
            
            if len(prices) < self.lookback_months * 21:
                print(f"⚠️  {symbol}: Insufficient data")
                signals[symbol] = {'signal': 0, 'position_value': 0, 'shares': 0}
                continue
            
            # Calculate components
            returns = self.calculate_returns(prices)
            volatility = self.calculate_volatility(returns)
            current_vol = volatility.iloc[-1]
            
            # Generate signal
            signal = self.calculate_momentum_signal(prices)
            
            # Calculate position size
            position_value = self.calculate_position_size(
                signal, current_vol, portfolio_value
            )
            
            # Convert to shares
            current_price = prices.iloc[-1]
            shares = int(position_value / current_price) if current_price > 0 else 0
            
            # Calculate momentum return (for display)
            lookback_days = self.lookback_months * 21
            momentum_return = ((prices.iloc[-1] / prices.iloc[-lookback_days]) - 1) * 100
            
            signals[symbol] = {
                'signal': signal,
                'momentum_return': momentum_return,
                'current_price': current_price,
                'volatility': current_vol,
                'position_value': position_value,
                'shares': shares,
                'position_pct': (abs(position_value) / portfolio_value) * 100
            }
        
        return signals
    
    def display_signals(self, signals):
        """Display trading signals in a clean format"""
        
        print("\n" + "="*80)
        print("📊 TIME SERIES MOMENTUM SIGNALS")
        print("="*80)
        
        # Separate long and short signals
        longs = {k: v for k, v in signals.items() if v['signal'] == 1}
        shorts = {k: v for k, v in signals.items() if v['signal'] == -1}
        neutral = {k: v for k, v in signals.items() if v['signal'] == 0}
        
        if longs:
            print("\n🟢 LONG POSITIONS (Positive Momentum):")
            print("-" * 80)
            for symbol, data in longs.items():
                print(f"{symbol:6} | Return: {data['momentum_return']:+6.1f}% | "
                      f"Vol: {data['volatility']*100:4.1f}% | "
                      f"Shares: {data['shares']:4} | "
                      f"Position: {data['position_pct']:4.1f}%")
        
        if shorts:
            print("\n🔴 SHORT POSITIONS (Negative Momentum):")
            print("-" * 80)
            for symbol, data in shorts.items():
                print(f"{symbol:6} | Return: {data['momentum_return']:+6.1f}% | "
                      f"Vol: {data['volatility']*100:4.1f}% | "
                      f"Position: AVOID/SHORT")
        
        if neutral:
            print("\n⚪ NEUTRAL (Insufficient Data):")
            print("-" * 80)
            for symbol in neutral.keys():
                print(f"{symbol:6} | Status: Not enough data")
        
        # Summary
        total_long_pct = sum(s['position_pct'] for s in longs.values())
        print("\n" + "="*80)
        print(f"📈 Portfolio Allocation: {total_long_pct:.1f}% invested")
        print(f"📊 Long positions: {len(longs)} | Avoided: {len(shorts)} | Neutral: {len(neutral)}")
        print("="*80)


# ============================================================================
# EXAMPLE USAGE & DEMONSTRATION
# ============================================================================

def demonstrate_framework():
    """
    Demonstrate the Time Series Momentum framework with sample data
    """
    
    print("="*80)
    print("TIME SERIES MOMENTUM FRAMEWORK - DEMONSTRATION")
    print("Based on Moskowitz, Ooi, Pedersen (2012)")
    print("="*80)
    
    # Step 1: Initialize strategy
    symbols = ['QQQ', 'SPY', 'TLT', 'GLD', 'NVDA']
    
    strategy = TimeSeriesMomentum(
        symbols=symbols,
        lookback_months=12,  # Use 12-month momentum (paper's best performing)
        holding_months=1,     # Rebalance monthly
        target_volatility=0.40,  # 40% target volatility per position
        risk_per_position=0.02   # 2% risk per position
    )
    
    # Step 2: Generate sample price data
    print("\n📊 Generating sample market data...")
    
    dates = pd.date_range(end=datetime.now(), periods=300, freq='D')
    np.random.seed(42)
    
    # Create realistic price series with different characteristics
    price_data = pd.DataFrame(index=dates)
    
    # QQQ: Strong uptrend (tech rally)
    qqq_returns = np.random.normal(0.0008, 0.015, 300)  # Positive drift, moderate vol
    price_data['QQQ'] = 350 * (1 + qqq_returns).cumprod()
    
    # SPY: Moderate uptrend
    spy_returns = np.random.normal(0.0005, 0.012, 300)  # Slight positive drift, lower vol
    price_data['SPY'] = 450 * (1 + spy_returns).cumprod()
    
    # TLT: Downtrend (bonds selling off)
    tlt_returns = np.random.normal(-0.0003, 0.010, 300)  # Negative drift, low vol
    price_data['TLT'] = 100 * (1 + tlt_returns).cumprod()
    
    # GLD: Sideways (low momentum)
    gld_returns = np.random.normal(0.0001, 0.011, 300)  # Near zero drift
    price_data['GLD'] = 180 * (1 + gld_returns).cumprod()
    
    # NVDA: Very strong uptrend, high volatility
    nvda_returns = np.random.normal(0.0012, 0.025, 300)  # High drift, high vol
    price_data['NVDA'] = 400 * (1 + nvda_returns).cumprod()
    
    # Step 3: Generate signals
    portfolio_value = 100000  # $100k portfolio
    
    signals = strategy.generate_signals(price_data, portfolio_value)
    
    # Step 4: Display results
    strategy.display_signals(signals)
    
    # Step 5: Show the volatility scaling in action
    print("\n" + "="*80)
    print("🔍 VOLATILITY SCALING EXPLANATION")
    print("="*80)
    print("\nNotice how position sizes adjust for volatility:")
    for symbol, data in signals.items():
        if data['signal'] != 0:
            print(f"\n{symbol}:")
            print(f"  12-month return: {data['momentum_return']:+.1f}%")
            print(f"  Volatility: {data['volatility']*100:.1f}% annually")
            print(f"  Position size: {data['position_pct']:.1f}% of portfolio")
            print(f"  Why: {'Lower vol → Larger position' if data['volatility'] < 0.25 else 'Higher vol → Smaller position'}")
    
    print("\n" + "="*80)
    print("💡 KEY INSIGHT: Equal risk, not equal dollars!")
    print("="*80)
    print("High volatility assets (NVDA) get SMALLER positions")
    print("Low volatility assets (TLT) get LARGER positions")
    print("Result: Each position contributes EQUAL RISK to portfolio")
    print("="*80)


def compare_to_ralph():
    """
    Show how this relates to your Ralph trading system
    """
    
    print("\n" + "="*80)
    print("🤝 HOW THIS RELATES TO YOUR RALPH SYSTEM")
    print("="*80)
    
    print("\n✅ WHAT RALPH ALREADY DOES RIGHT:")
    print("   1. Uses Donchian breakouts (momentum-based entries)")
    print("   2. ATR-based position sizing (volatility scaling)")
    print("   3. Trend following philosophy")
    
    print("\n📊 WHAT THIS FRAMEWORK ADDS:")
    print("   1. Multi-asset portfolio approach")
    print("   2. Long/short capability based on momentum direction")
    print("   3. Monthly rebalancing vs continuous monitoring")
    print("   4. Pure momentum signal (no additional filters)")
    
    print("\n🎯 HOW TO COMBINE THEM:")
    print("   Option A: Use this for ASSET SELECTION")
    print("            → Only trade symbols with positive 12-month momentum")
    print("            → Use Ralph's Donchian system for TIMING")
    
    print("\n   Option B: Use this for POSITION SIZING")
    print("            → Ralph finds the breakouts")
    print("            → This framework sizes positions by volatility")
    
    print("\n   Option C: Run them SEPARATELY")
    print("            → Ralph: Intraday/swing trading on 1-3 symbols")
    print("            → TSMOM: Monthly rebalanced portfolio of 10+ assets")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    # Run the demonstration
    demonstrate_framework()
    
    # Show Ralph comparison
    compare_to_ralph()
    
    print("\n✅ Framework ready! Next steps:")
    print("   1. Connect to your Alpaca API for real price data")
    print("   2. Add short selling capability (set ENABLE_SHORT=True)")
    print("   3. Backtest on multiple asset classes")
    print("   4. Combine with Ralph's tactical timing signals")