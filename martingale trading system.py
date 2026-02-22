import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random

class MarketSimulator:
    """Simulates realistic market price movements"""
    
    def __init__(self, volatility=0.02, trend=0.0001, spread=0.0002):
        """
        Initialize market simulator
        volatility: daily volatility (2% default)
        trend: slight upward drift (0.01% default) 
        spread: bid-ask spread (0.02% default, ~2 pips in forex)
        """
        self.volatility = volatility
        self.trend = trend
        self.spread = spread
        self.price = 100.0  # Starting price
        
    def get_next_price(self):
        """Generate next price using geometric Brownian motion"""
        # Random walk with slight trend and volatility
        daily_return = np.random.normal(self.trend, self.volatility)
        self.price *= (1 + daily_return)
        return self.price
    
    def execute_trade(self, direction, size):
        """
        Execute a trade with spread costs
        Returns entry price including spread
        """
        if direction == 'long':
            # Buy at ask (higher price)
            return self.price * (1 + self.spread/2)
        else:  # short
            # Sell at bid (lower price)
            return self.price * (1 - self.spread/2)

class MartingaleTrader:
    """Implements Martingale strategy for trading"""
    
    def __init__(self, initial_capital=10000, base_position_size=100, 
                 stop_loss_pct=0.01, take_profit_pct=0.01, max_position=3200):
        """
        Initialize the Martingale trader
        initial_capital: starting account balance
        base_position_size: initial position size in dollars
        stop_loss_pct: stop loss as percentage (1% default)
        take_profit_pct: take profit as percentage (1% default)
        max_position: maximum allowed position size
        """
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.base_position = base_position_size
        self.current_position = base_position_size
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_position = max_position
        
        # Trading statistics
        self.trades = []
        self.capital_history = [initial_capital]
        self.position_history = []
        self.consecutive_losses = 0
        self.max_consecutive_losses = 0
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        
    def place_trade(self, market, direction='long'):
        """Place a trade using Martingale position sizing"""
        
        if self.capital < self.current_position:
            return False, "Insufficient capital"
        
        if self.current_position > self.max_position:
            self.current_position = self.max_position  # Cap at max position
            
        # Enter position
        entry_price = market.execute_trade(direction, self.current_position)
        
        # Set stop loss and take profit levels
        if direction == 'long':
            stop_loss = entry_price * (1 - self.stop_loss_pct)
            take_profit = entry_price * (1 + self.take_profit_pct)
        else:
            stop_loss = entry_price * (1 + self.stop_loss_pct)
            take_profit = entry_price * (1 - self.take_profit_pct)
        
        # Simulate price movement until stop or target hit
        max_iterations = 100  # Prevent infinite loops
        for _ in range(max_iterations):
            current_price = market.get_next_price()
            
            # Check if stop loss hit
            if (direction == 'long' and current_price <= stop_loss) or \
               (direction == 'short' and current_price >= stop_loss):
                # Loss - apply Martingale
                loss = self.current_position * self.stop_loss_pct
                self.capital -= loss
                self.losing_trades += 1
                self.consecutive_losses += 1
                self.max_consecutive_losses = max(self.max_consecutive_losses, 
                                                self.consecutive_losses)
                
                # Record trade
                self.trades.append({
                    'type': 'LOSS',
                    'entry': entry_price,
                    'exit': stop_loss,
                    'position_size': self.current_position,
                    'pnl': -loss,
                    'capital': self.capital
                })
                
                # Double position for next trade (Martingale)
                self.current_position = min(self.current_position * 2, self.max_position)
                
                self.capital_history.append(self.capital)
                self.position_history.append(self.current_position)
                self.total_trades += 1
                return True, "Loss"
            
            # Check if take profit hit
            if (direction == 'long' and current_price >= take_profit) or \
               (direction == 'short' and current_price <= take_profit):
                # Win - reset position size
                profit = self.current_position * self.take_profit_pct
                self.capital += profit
                self.winning_trades += 1
                self.consecutive_losses = 0
                
                # Record trade
                self.trades.append({
                    'type': 'WIN',
                    'entry': entry_price,
                    'exit': take_profit,
                    'position_size': self.current_position,
                    'pnl': profit,
                    'capital': self.capital
                })
                
                # Reset position size after win
                self.current_position = self.base_position
                
                self.capital_history.append(self.capital)
                self.position_history.append(self.current_position)
                self.total_trades += 1
                return True, "Win"
        
        return False, "Trade timeout"

class ForexMartingaleTrader:
    """Specialized version for Forex with leverage"""
    
    def __init__(self, initial_capital=10000, leverage=50):
        """
        Forex-specific Martingale trader with leverage
        leverage: typical forex leverage (50:1 default)
        """
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.leverage = leverage
        self.base_lot_size = 0.01  # micro lot
        self.current_lot_size = 0.01
        self.max_lot_size = 1.0  # standard lot
        
        self.trades_history = []
        self.balance_history = [initial_capital]
        self.margin_calls = 0
        
    def calculate_margin_required(self, lot_size, price):
        """Calculate margin required for position"""
        position_value = lot_size * 100000 * price  # 1 lot = 100,000 units
        return position_value / self.leverage
    
    def check_margin_call(self, unrealized_loss):
        """Check if margin call would be triggered"""
        equity = self.capital + unrealized_loss
        return equity < self.initial_capital * 0.2  # 20% margin call level

def run_basic_simulation():
    """Run basic Martingale trading simulation"""
    print("=" * 80)
    print("MARTINGALE STRATEGY IN FINANCIAL MARKETS")
    print("=" * 80)
    
    # Create market and trader
    market = MarketSimulator(volatility=0.015, trend=0.0)
    trader = MartingaleTrader(
        initial_capital=10000,
        base_position_size=100,
        stop_loss_pct=0.01,
        take_profit_pct=0.01,
        max_position=3200
    )
    
    print(f"Initial Capital: ${trader.initial_capital:,.2f}")
    print(f"Base Position: ${trader.base_position}")
    print(f"Stop Loss: {trader.stop_loss_pct*100:.1f}%")
    print(f"Take Profit: {trader.take_profit_pct*100:.1f}%")
    print(f"Max Position: ${trader.max_position}")
    print("-" * 80)
    
    # Run trades
    num_trades = 50
    for i in range(num_trades):
        # Alternate between long and short for variety
        direction = 'long' if random.random() > 0.5 else 'short'
        success, result = trader.place_trade(market, direction)
        
        if not success:
            print(f"\nTrade {i+1}: STOPPED - {result}")
            print(f"Account blown at ${trader.capital:.2f}")
            break
            
        if (i+1) % 10 == 0 or trader.current_position >= 800:
            trade = trader.trades[-1]
            print(f"Trade {i+1:3d}: {trade['type']:4s} | "
                  f"Position: ${trade['position_size']:6.0f} | "
                  f"P&L: ${trade['pnl']:+7.2f} | "
                  f"Balance: ${trade['capital']:10,.2f}")
    
    print("\n" + "=" * 80)
    print("SIMULATION RESULTS")
    print("=" * 80)
    print(f"Total Trades: {trader.total_trades}")
    print(f"Winning Trades: {trader.winning_trades} ({trader.winning_trades/max(1,trader.total_trades)*100:.1f}%)")
    print(f"Losing Trades: {trader.losing_trades} ({trader.losing_trades/max(1,trader.total_trades)*100:.1f}%)")
    print(f"Max Consecutive Losses: {trader.max_consecutive_losses}")
    print(f"Starting Capital: ${trader.initial_capital:,.2f}")
    print(f"Final Capital: ${trader.capital:,.2f}")
    print(f"Net P&L: ${trader.capital - trader.initial_capital:+,.2f}")
    print(f"Return: {(trader.capital/trader.initial_capital - 1)*100:+.1f}%")
    
    return trader

def plot_results(trader):
    """Create visualization of trading results"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Capital over time
    ax1 = axes[0]
    ax1.plot(trader.capital_history, linewidth=2, color='blue')
    ax1.axhline(y=trader.initial_capital, color='gray', linestyle='--', 
                label=f'Initial (${trader.initial_capital:,.0f})', alpha=0.7)
    ax1.axhline(y=0, color='red', linestyle='-', alpha=0.3)
    ax1.fill_between(range(len(trader.capital_history)), 
                     trader.capital_history, trader.initial_capital,
                     where=[c < trader.initial_capital for c in trader.capital_history],
                     color='red', alpha=0.2, label='Drawdown')
    ax1.set_ylabel('Account Balance ($)', fontsize=11)
    ax1.set_title('Martingale Trading Strategy - Account Balance Over Time', 
                  fontsize=13, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Position sizes over time
    ax2 = axes[1]
    ax2.plot(trader.position_history, linewidth=1, color='orange')
    ax2.axhline(y=trader.base_position, color='green', linestyle='--', 
                label=f'Base Position (${trader.base_position})', alpha=0.7)
    ax2.axhline(y=trader.max_position, color='red', linestyle='--',
                label=f'Max Position (${trader.max_position})', alpha=0.7)
    ax2.set_ylabel('Position Size ($)', fontsize=11)
    ax2.set_title('Position Sizing (Doubling After Losses)', fontsize=12)
    ax2.set_yscale('log')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # Trade P&L distribution
    ax3 = axes[2]
    if trader.trades:
        pnls = [t['pnl'] for t in trader.trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        
        x = range(len(pnls))
        colors = ['green' if p > 0 else 'red' for p in pnls]
        ax3.bar(x, pnls, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax3.set_xlabel('Trade Number', fontsize=11)
        ax3.set_ylabel('Profit/Loss ($)', fontsize=11)
        ax3.set_title('Individual Trade P&L', fontsize=12)
        
        # Add statistics text
        avg_win = np.mean(wins) if wins else 0
        avg_loss = np.mean(losses) if losses else 0
        win_rate = len(wins) / len(pnls) * 100 if pnls else 0
        
        stats_text = f'Win Rate: {win_rate:.1f}%\nAvg Win: ${avg_win:.2f}\nAvg Loss: ${avg_loss:.2f}'
        ax3.text(0.02, 0.98, stats_text, transform=ax3.transAxes,
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/martingale_trading_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nChart saved as 'martingale_trading_results.png'")

def monte_carlo_simulation(num_simulations=100):
    """Run Monte Carlo simulation to test strategy robustness"""
    print("\n" + "=" * 80)
    print("MONTE CARLO SIMULATION - 100 TRADING ACCOUNTS")
    print("=" * 80)
    
    results = []
    blown_accounts = 0
    
    for sim in range(num_simulations):
        market = MarketSimulator(volatility=0.015, trend=0.0)
        trader = MartingaleTrader(
            initial_capital=10000,
            base_position_size=100,
            stop_loss_pct=0.01,
            take_profit_pct=0.01,
            max_position=3200
        )
        
        # Run 50 trades or until account blown
        for _ in range(50):
            direction = 'long' if random.random() > 0.5 else 'short'
            success, _ = trader.place_trade(market, direction)
            if not success:
                blown_accounts += 1
                break
        
        final_return = (trader.capital / trader.initial_capital - 1) * 100
        results.append({
            'final_capital': trader.capital,
            'return_pct': final_return,
            'max_consecutive_losses': trader.max_consecutive_losses,
            'total_trades': trader.total_trades
        })
        
        if (sim + 1) % 20 == 0:
            print(f"Completed {sim + 1} simulations...")
    
    # Analyze results
    returns = [r['return_pct'] for r in results]
    profitable = sum(1 for r in returns if r > 0)
    
    print("\n" + "-" * 80)
    print("MONTE CARLO RESULTS:")
    print(f"Profitable accounts: {profitable}/{num_simulations} ({profitable/num_simulations*100:.1f}%)")
    print(f"Blown accounts (insufficient capital): {blown_accounts}")
    print(f"Average return: {np.mean(returns):.2f}%")
    print(f"Median return: {np.median(returns):.2f}%")
    print(f"Best return: {max(returns):.2f}%")
    print(f"Worst return: {min(returns):.2f}%")
    print(f"Standard deviation: {np.std(returns):.2f}%")
    
    # Risk metrics
    sorted_returns = sorted(returns)
    var_95 = sorted_returns[int(0.05 * len(sorted_returns))]
    print(f"\nValue at Risk (95%): {var_95:.2f}%")
    print("(5% chance of losing more than this)")
    
    # Plot distribution
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.hist(returns, bins=30, edgecolor='black', alpha=0.7)
    plt.axvline(x=0, color='red', linestyle='--', label='Break-even')
    plt.axvline(x=np.mean(returns), color='blue', linestyle='--', label=f'Mean ({np.mean(returns):.1f}%)')
    plt.xlabel('Return (%)')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Returns ({num_simulations} Simulations)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    max_losses = [r['max_consecutive_losses'] for r in results]
    plt.hist(max_losses, bins=range(min(max_losses), max(max_losses) + 2), 
             edgecolor='black', alpha=0.7, color='orange')
    plt.xlabel('Maximum Consecutive Losses')
    plt.ylabel('Frequency')
    plt.title('Distribution of Maximum Consecutive Losses')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/martingale_monte_carlo.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nMonte Carlo chart saved as 'martingale_monte_carlo.png'")
    
    return results

def compare_with_simple_strategy():
    """Compare Martingale with a simple fixed-position strategy"""
    print("\n" + "=" * 80)
    print("COMPARISON: MARTINGALE VS FIXED POSITION SIZE")
    print("=" * 80)
    
    # Run both strategies on the same market data
    market_data = [MarketSimulator(volatility=0.015, trend=0.0).get_next_price() 
                   for _ in range(1000)]
    
    # Martingale strategy
    market1 = MarketSimulator(volatility=0.015, trend=0.0)
    martingale = MartingaleTrader(initial_capital=10000, base_position_size=100)
    
    # Fixed position strategy (always bet same amount)
    market2 = MarketSimulator(volatility=0.015, trend=0.0)
    fixed = MartingaleTrader(initial_capital=10000, base_position_size=100)
    fixed.max_position = 100  # Never increase position size
    
    # Run 30 trades for each
    for _ in range(30):
        martingale.place_trade(market1, 'long')
        fixed.place_trade(market2, 'long')
    
    print(f"MARTINGALE STRATEGY:")
    print(f"  Final Capital: ${martingale.capital:,.2f}")
    print(f"  Return: {(martingale.capital/martingale.initial_capital - 1)*100:+.1f}%")
    print(f"  Max Consecutive Losses: {martingale.max_consecutive_losses}")
    print(f"  Risk (Max Position): ${max([t['position_size'] for t in martingale.trades])}")
    
    print(f"\nFIXED POSITION STRATEGY:")
    print(f"  Final Capital: ${fixed.capital:,.2f}")
    print(f"  Return: {(fixed.capital/fixed.initial_capital - 1)*100:+.1f}%")
    print(f"  Max Consecutive Losses: {fixed.max_consecutive_losses}")
    print(f"  Risk (Max Position): ${max([t['position_size'] for t in fixed.trades])}")

# Main execution
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("     MARTINGALE TRADING STRATEGY SIMULATOR")
    print("     WARNING: FOR EDUCATIONAL PURPOSES ONLY!")
    print("=" * 80)
    
    # Run basic simulation
    trader = run_basic_simulation()
    plot_results(trader)
    
    # Run Monte Carlo
    monte_carlo_results = monte_carlo_simulation(100)
    
    # Compare strategies
    compare_with_simple_strategy()
    
    # Final warnings
    print("\n" + "=" * 80)
    print("⚠️  CRITICAL WARNINGS ABOUT MARTINGALE IN TRADING:")
    print("=" * 80)
    print("1. LEVERAGE AMPLIFIES RISK: Forex/futures leverage can lead to instant ruin")
    print("2. MARKETS CAN TREND: Unlike roulette, markets can trend against you indefinitely")
    print("3. MARGIN CALLS: Brokers will force-close positions before strategy recovers")
    print("4. TRANSACTION COSTS: Spreads, commissions, and slippage eat into profits")
    print("5. PSYCHOLOGICAL DAMAGE: Massive drawdowns cause emotional trading mistakes")
    print("6. BLACK SWAN EVENTS: Market crashes, flash crashes, gaps can wipe accounts instantly")
    print("7. CORRELATION RISK: Multiple positions can all lose simultaneously")
    print("\n💀 NEVER USE REAL MONEY WITH MARTINGALE STRATEGIES IN TRADING! 💀")
    print("Professional traders use proper risk management: 1-2% risk per trade maximum!")