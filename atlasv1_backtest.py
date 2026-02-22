"""
ATLAS INSTITUTIONAL-GRADE BACKTESTING SYSTEM
Professional statistical arbitrage backtester with Monte Carlo simulation
Comprehensive metrics including Sharpe, Sortino, Calmar, and risk analytics
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
from scipy import stats
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import json
from dataclasses import dataclass
import seaborn as sns

# Statistical imports
from statsmodels.tsa.stattools import coint, adfuller
import statsmodels.api as sm

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class BacktestConfig:
    """Configuration for institutional backtesting"""
    
    # Pairs to test
    PAIRS = [
        ('QQQ', 'SPY'),    # Tech vs Market
        ('AMD', 'NVDA'),   # Semiconductors
        ('JPM', 'BAC'),    # Banks
        ('XLF', 'KRE'),    # Financial ETFs
        ('AAPL', 'MSFT'),  # Tech giants
    ]
    
    # Strategy parameters
    LOOKBACK_WINDOW = 60      # Rolling window for calculations
    ENTRY_Z_SCORE = 2.0        # Entry threshold
    EXIT_Z_SCORE = 0.5         # Exit threshold
    EMERGENCY_EXIT_Z = 3.5     # Force exit threshold
    MIN_HALF_LIFE = 5          # Minimum mean reversion period
    MAX_HALF_LIFE = 30         # Maximum mean reversion period
    
    # Risk parameters
    MAX_POSITION_PCT = 0.05    # Max 5% per position
    MAX_LEVERAGE = 1.5         # Maximum leverage allowed
    TRANSACTION_COST = 0.0005  # 5 basis points per trade
    SLIPPAGE = 0.0002          # 2 basis points slippage
    
    # Monte Carlo parameters
    MC_SIMULATIONS = 1000      # Number of Monte Carlo runs
    MC_CONFIDENCE_LEVELS = [0.05, 0.25, 0.50, 0.75, 0.95]
    
    # Backtest parameters
    INITIAL_CAPITAL = 100000   # Starting capital
    REBALANCE_FREQUENCY = 1    # Rebalance daily


class DataGenerator:
    """Generate realistic market data for backtesting"""
    
    @staticmethod
    def generate_correlated_pairs(n_days: int = 252*2) -> Dict[str, pd.DataFrame]:
        """Generate realistic correlated price data for pairs"""
        
        np.random.seed(42)  # For reproducibility
        dates = pd.date_range(end=datetime.now(), periods=n_days, freq='D')
        
        data = {}
        
        # Market factor
        market_returns = np.random.normal(0.0004, 0.012, n_days)
        market_prices = 100 * np.exp(np.cumsum(market_returns))
        
        # QQQ-SPY pair (highly correlated ETFs)
        qqq_returns = market_returns + np.random.normal(0.0001, 0.005, n_days)
        spy_returns = market_returns + np.random.normal(0, 0.003, n_days)
        data['QQQ'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(qqq_returns)),
            'Returns': qqq_returns
        }, index=dates)
        data['SPY'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(spy_returns)),
            'Returns': spy_returns
        }, index=dates)
        
        # AMD-NVDA pair (semiconductor competitors)
        sector_returns = np.random.normal(0.0005, 0.025, n_days)
        amd_returns = sector_returns + np.random.normal(0, 0.015, n_days)
        nvda_returns = sector_returns + np.random.normal(0.0001, 0.018, n_days)
        data['AMD'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(amd_returns)),
            'Returns': amd_returns
        }, index=dates)
        data['NVDA'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(nvda_returns)),
            'Returns': nvda_returns
        }, index=dates)
        
        # JPM-BAC pair (major banks)
        bank_factor = np.random.normal(0.0003, 0.015, n_days)
        jpm_returns = bank_factor + np.random.normal(0, 0.008, n_days)
        bac_returns = bank_factor + np.random.normal(-0.0001, 0.01, n_days)
        data['JPM'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(jpm_returns)),
            'Returns': jpm_returns
        }, index=dates)
        data['BAC'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(bac_returns)),
            'Returns': bac_returns
        }, index=dates)
        
        # XLF-KRE pair (financial ETFs)
        xlf_returns = bank_factor * 0.7 + market_returns * 0.3 + np.random.normal(0, 0.005, n_days)
        kre_returns = bank_factor * 0.8 + np.random.normal(0, 0.007, n_days)
        data['XLF'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(xlf_returns)),
            'Returns': xlf_returns
        }, index=dates)
        data['KRE'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(kre_returns)),
            'Returns': kre_returns
        }, index=dates)
        
        # AAPL-MSFT pair (tech giants)
        tech_factor = np.random.normal(0.0006, 0.018, n_days)
        aapl_returns = tech_factor + np.random.normal(0.0001, 0.012, n_days)
        msft_returns = tech_factor + np.random.normal(0, 0.01, n_days)
        data['AAPL'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(aapl_returns)),
            'Returns': aapl_returns
        }, index=dates)
        data['MSFT'] = pd.DataFrame({
            'Close': 100 * np.exp(np.cumsum(msft_returns)),
            'Returns': msft_returns
        }, index=dates)
        
        return data


class StatisticalArbitrage:
    """Core statistical arbitrage strategy implementation"""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.pair_params = {}
    
    def calculate_hedge_ratio(self, prices1: pd.Series, prices2: pd.Series) -> float:
        """Calculate optimal hedge ratio using OLS"""
        try:
            model = sm.OLS(prices1, sm.add_constant(prices2)).fit()
            return model.params.iloc[1]
        except Exception as e:
            return 1.0  # Default to 1:1 ratio
    
    def calculate_half_life(self, spread: pd.Series) -> float:
        """Calculate mean reversion half-life"""
        try:
            spread_lag = spread.shift(1)
            spread_diff = spread.diff()
            
            # Create DataFrame to handle alignment automatically
            df = pd.DataFrame({
                'spread_diff': spread_diff,
                'spread_lag': spread_lag
            }).dropna()
            
            if len(df) < 20:
                return 15
            
            model = sm.OLS(df['spread_diff'], sm.add_constant(df['spread_lag'])).fit()
            theta = -model.params.iloc[1]
            
            if theta > 0:
                half_life = np.log(2) / theta
                return float(np.clip(half_life, self.config.MIN_HALF_LIFE, self.config.MAX_HALF_LIFE))
            return 15.0
        except Exception as e:
            return 15.0
    
    def test_cointegration(self, prices1: pd.Series, prices2: pd.Series) -> Tuple[bool, float]:
        """Test for cointegration between two price series"""
        try:
            score, pvalue, _ = coint(prices1, prices2)
            return pvalue < 0.05, float(pvalue)
        except Exception as e:
            return False, 1.0
    
    def calculate_spread_metrics(self, prices1: pd.Series, prices2: pd.Series) -> Optional[Dict]:
        """Calculate all spread metrics for a pair"""
        
        try:
            # Ensure we have enough data
            if len(prices1) < 30 or len(prices2) < 30:
                return None
            
            # Test cointegration
            is_cointegrated, pvalue = self.test_cointegration(prices1, prices2)
            
            if not is_cointegrated:
                return None
            
            # Calculate hedge ratio
            hedge_ratio = self.calculate_hedge_ratio(prices1, prices2)
            
            # Create spread
            spread = prices1 - hedge_ratio * prices2
            
            # Calculate half-life
            half_life = self.calculate_half_life(spread)
            
            # Calculate rolling statistics
            window = int(self.config.LOOKBACK_WINDOW)
            spread_mean = spread.rolling(window=window).mean()
            spread_std = spread.rolling(window=window).std()
            
            # Calculate z-score (avoid division by zero)
            zscore = pd.Series(index=spread.index, dtype=float)
            valid_std = spread_std > 0
            zscore[valid_std] = (spread[valid_std] - spread_mean[valid_std]) / spread_std[valid_std]
            zscore[~valid_std] = 0
            
            return {
                'hedge_ratio': float(hedge_ratio),
                'half_life': float(half_life),
                'spread': spread,
                'zscore': zscore,
                'spread_mean': spread_mean,
                'spread_std': spread_std,
                'cointegration_pvalue': float(pvalue)
            }
            
        except Exception as e:
            # Log the error if you have a logger
            # print(f"Error calculating spread metrics: {e}")
            return None


class BacktestEngine:
    """Professional backtesting engine with comprehensive analytics"""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.strategy = StatisticalArbitrage(config)
        
    def run_backtest(self, data: Dict[str, pd.DataFrame]) -> Dict:
        """Run complete backtest on historical data"""
        
        # Initialize portfolio
        capital = self.config.INITIAL_CAPITAL
        positions = {}  # Current positions
        trades = []     # Trade history
        daily_pnl = []  # Daily P&L
        portfolio_values = []
        
        # Get date range
        dates = data[list(data.keys())[0]].index
        
        print(f"Running backtest from {dates[0].date()} to {dates[-1].date()}")
        print(f"Initial capital: ${capital:,.0f}")
        print("-" * 60)
        
        # Main backtest loop
        for i in range(self.config.LOOKBACK_WINDOW, len(dates)):
            date = dates[i]
            daily_trades = 0
            daily_profit = 0
            
            # Check each pair
            for symbol1, symbol2 in self.config.PAIRS:
                if symbol1 not in data or symbol2 not in data:
                    continue
                
                # Get historical prices up to current date
                prices1 = data[symbol1]['Close'][:i+1]
                prices2 = data[symbol2]['Close'][:i+1]
                
                # Calculate spread metrics
                metrics = self.strategy.calculate_spread_metrics(
                    prices1.iloc[-self.config.LOOKBACK_WINDOW:],
                    prices2.iloc[-self.config.LOOKBACK_WINDOW:]
                )
                
                if metrics is None:
                    continue
                
                pair_key = f"{symbol1}_{symbol2}"
                current_zscore = metrics['zscore'].iloc[-1]
                
                if np.isnan(current_zscore):
                    continue
                
                # Position management
                if pair_key in positions:
                    position = positions[pair_key]
                    
                    # Check exit conditions
                    should_exit = False
                    exit_reason = ""
                    
                    if abs(current_zscore) > self.config.EMERGENCY_EXIT_Z:
                        should_exit = True
                        exit_reason = "emergency"
                    elif position['direction'] == 'long' and current_zscore > -self.config.EXIT_Z_SCORE:
                        should_exit = True
                        exit_reason = "target"
                    elif position['direction'] == 'short' and current_zscore < self.config.EXIT_Z_SCORE:
                        should_exit = True
                        exit_reason = "target"
                    
                    if should_exit:
                        # Calculate P&L
                        entry_spread = position['entry_spread']
                        exit_spread = prices1.iloc[-1] - metrics['hedge_ratio'] * prices2.iloc[-1]
                        
                        if position['direction'] == 'long':
                            spread_return = (exit_spread - entry_spread) / abs(entry_spread)
                        else:
                            spread_return = (entry_spread - exit_spread) / abs(entry_spread)
                        
                        # Apply transaction costs
                        gross_pnl = position['size'] * spread_return
                        transaction_cost = position['size'] * (self.config.TRANSACTION_COST + self.config.SLIPPAGE)
                        net_pnl = gross_pnl - transaction_cost
                        
                        # Record trade
                        trades.append({
                            'date': date,
                            'pair': pair_key,
                            'direction': position['direction'],
                            'entry_date': position['entry_date'],
                            'exit_date': date,
                            'entry_zscore': position['entry_zscore'],
                            'exit_zscore': current_zscore,
                            'gross_pnl': gross_pnl,
                            'net_pnl': net_pnl,
                            'exit_reason': exit_reason
                        })
                        
                        capital += net_pnl
                        daily_profit += net_pnl
                        daily_trades += 1
                        
                        # Remove position
                        del positions[pair_key]
                
                else:
                    # Check entry conditions
                    position_size = capital * self.config.MAX_POSITION_PCT
                    
                    if current_zscore > self.config.ENTRY_Z_SCORE and len(positions) < 3:
                        # Short the spread
                        positions[pair_key] = {
                            'direction': 'short',
                            'entry_date': date,
                            'entry_spread': prices1.iloc[-1] - metrics['hedge_ratio'] * prices2.iloc[-1],
                            'entry_zscore': current_zscore,
                            'size': position_size,
                            'hedge_ratio': metrics['hedge_ratio']
                        }
                        
                        # Transaction cost
                        capital -= position_size * self.config.TRANSACTION_COST
                        daily_trades += 1
                        
                    elif current_zscore < -self.config.ENTRY_Z_SCORE and len(positions) < 3:
                        # Long the spread
                        positions[pair_key] = {
                            'direction': 'long',
                            'entry_date': date,
                            'entry_spread': prices1.iloc[-1] - metrics['hedge_ratio'] * prices2.iloc[-1],
                            'entry_zscore': current_zscore,
                            'size': position_size,
                            'hedge_ratio': metrics['hedge_ratio']
                        }
                        
                        # Transaction cost
                        capital -= position_size * self.config.TRANSACTION_COST
                        daily_trades += 1
            
            # Record daily metrics
            portfolio_values.append(capital)
            daily_pnl.append(daily_profit)
        
        # Calculate performance metrics
        returns = pd.Series(portfolio_values).pct_change().dropna()
        
        metrics = self.calculate_performance_metrics(
            returns=returns,
            trades=trades,
            initial_capital=self.config.INITIAL_CAPITAL,
            final_capital=capital
        )
        
        return {
            'metrics': metrics,
            'trades': trades,
            'portfolio_values': portfolio_values,
            'daily_pnl': daily_pnl,
            'returns': returns
        }
    
    def calculate_performance_metrics(self, returns: pd.Series, trades: List, 
                                     initial_capital: float, final_capital: float) -> Dict:
        """Calculate comprehensive performance metrics"""
        
        # Basic metrics
        total_return = (final_capital / initial_capital - 1) * 100
        n_trades = len(trades)
        
        if n_trades > 0:
            winning_trades = [t for t in trades if t['net_pnl'] > 0]
            losing_trades = [t for t in trades if t['net_pnl'] < 0]
            win_rate = len(winning_trades) / n_trades * 100
            
            avg_win = np.mean([t['net_pnl'] for t in winning_trades]) if winning_trades else 0
            avg_loss = np.mean([t['net_pnl'] for t in losing_trades]) if losing_trades else 0
            
            profit_factor = abs(sum(t['net_pnl'] for t in winning_trades) / 
                              sum(t['net_pnl'] for t in losing_trades)) if losing_trades else np.inf
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
        
        # Risk metrics
        if len(returns) > 1 and returns.std() > 0:
            sharpe_ratio = np.sqrt(252) * returns.mean() / returns.std()
            
            # Sortino ratio (downside deviation)
            downside_returns = returns[returns < 0]
            sortino_ratio = np.sqrt(252) * returns.mean() / downside_returns.std() if len(downside_returns) > 0 else 0
            
            # Max drawdown
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            max_drawdown = drawdown.min() * 100
            
            # Calmar ratio
            calmar_ratio = total_return / abs(max_drawdown) if max_drawdown != 0 else 0
            
            # Value at Risk (95% confidence)
            var_95 = np.percentile(returns, 5) * 100
            
            # Expected Shortfall (CVaR)
            cvar_95 = returns[returns <= np.percentile(returns, 5)].mean() * 100
            
        else:
            sharpe_ratio = 0
            sortino_ratio = 0
            max_drawdown = 0
            calmar_ratio = 0
            var_95 = 0
            cvar_95 = 0
        
        return {
            'total_return': total_return,
            'n_trades': n_trades,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'var_95': var_95,
            'cvar_95': cvar_95,
            'avg_daily_return': returns.mean() * 100 if len(returns) > 0 else 0,
            'volatility': returns.std() * np.sqrt(252) * 100 if len(returns) > 0 else 0
        }


class MonteCarloSimulator:
    """Monte Carlo simulation for strategy robustness testing"""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.engine = BacktestEngine(config)
        
    def run_monte_carlo(self, n_simulations: int = None) -> Dict:
        """Run Monte Carlo simulation"""
        
        if n_simulations is None:
            n_simulations = self.config.MC_SIMULATIONS
        
        print(f"\nRunning {n_simulations} Monte Carlo simulations...")
        print("-" * 60)
        
        results = {
            'sharpe_ratios': [],
            'total_returns': [],
            'max_drawdowns': [],
            'win_rates': [],
            'calmar_ratios': []
        }
        
        for i in range(n_simulations):
            if (i + 1) % 100 == 0:
                print(f"  Completed {i + 1}/{n_simulations} simulations")
            
            # Generate synthetic data with similar properties
            synthetic_data = self.generate_synthetic_market_data()
            
            # Run backtest
            backtest_result = self.engine.run_backtest(synthetic_data)
            metrics = backtest_result['metrics']
            
            # Store results
            results['sharpe_ratios'].append(metrics['sharpe_ratio'])
            results['total_returns'].append(metrics['total_return'])
            results['max_drawdowns'].append(metrics['max_drawdown'])
            results['win_rates'].append(metrics['win_rate'])
            results['calmar_ratios'].append(metrics['calmar_ratio'])
        
        # Calculate statistics
        stats = self.calculate_monte_carlo_statistics(results)
        
        return {
            'raw_results': results,
            'statistics': stats
        }
    
    def generate_synthetic_market_data(self) -> Dict[str, pd.DataFrame]:
        """Generate synthetic market data with realistic properties"""
        
        n_days = 252 * 2  # 2 years
        dates = pd.date_range(end=datetime.now(), periods=n_days, freq='D')
        
        # Generate with random parameters for variety
        correlation = np.random.uniform(0.3, 0.9)
        volatility_scale = np.random.uniform(0.8, 1.2)
        
        data = {}
        
        # Generate correlated pairs with random walk
        for symbol1, symbol2 in self.config.PAIRS:
            # Common factor
            common_factor = np.random.normal(0.0003, 0.01 * volatility_scale, n_days)
            
            # Individual components
            returns1 = correlation * common_factor + np.sqrt(1 - correlation**2) * np.random.normal(0, 0.015 * volatility_scale, n_days)
            returns2 = correlation * common_factor + np.sqrt(1 - correlation**2) * np.random.normal(0, 0.012 * volatility_scale, n_days)
            
            # Convert to prices
            prices1 = 100 * np.exp(np.cumsum(returns1))
            prices2 = 100 * np.exp(np.cumsum(returns2))
            
            data[symbol1] = pd.DataFrame({'Close': prices1, 'Returns': returns1}, index=dates)
            data[symbol2] = pd.DataFrame({'Close': prices2, 'Returns': returns2}, index=dates)
        
        return data
    
    def calculate_monte_carlo_statistics(self, results: Dict) -> Dict:
        """Calculate statistics from Monte Carlo results"""
        
        stats = {}
        
        for metric_name, values in results.items():
            values = np.array(values)
            
            stats[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'percentiles': {}
            }
            
            # Calculate percentiles
            for p in self.config.MC_CONFIDENCE_LEVELS:
                stats[metric_name]['percentiles'][f'p{int(p*100)}'] = np.percentile(values, p * 100)
        
        # Calculate probabilities
        sharpe_values = np.array(results['sharpe_ratios'])
        stats['probability_metrics'] = {
            'prob_sharpe_above_1': np.mean(sharpe_values > 1.0) * 100,
            'prob_sharpe_above_1.5': np.mean(sharpe_values > 1.5) * 100,
            'prob_sharpe_above_2': np.mean(sharpe_values > 2.0) * 100,
            'prob_positive_return': np.mean(np.array(results['total_returns']) > 0) * 100,
            'prob_drawdown_below_10': np.mean(np.array(results['max_drawdowns']) > -10) * 100
        }
        
        return stats


def print_backtest_results(results: Dict):
    """Print formatted backtest results"""
    
    metrics = results['metrics']
    
    print("\n" + "="*80)
    print("BACKTEST RESULTS")
    print("="*80)
    
    print("\n📊 PERFORMANCE METRICS:")
    print("-" * 40)
    print(f"Total Return:        {metrics['total_return']:+.2f}%")
    print(f"Sharpe Ratio:        {metrics['sharpe_ratio']:.3f}")
    print(f"Sortino Ratio:       {metrics['sortino_ratio']:.3f}")
    print(f"Calmar Ratio:        {metrics['calmar_ratio']:.3f}")
    print(f"Max Drawdown:        {metrics['max_drawdown']:.2f}%")
    
    print("\n📈 TRADING STATISTICS:")
    print("-" * 40)
    print(f"Total Trades:        {metrics['n_trades']}")
    print(f"Win Rate:            {metrics['win_rate']:.1f}%")
    print(f"Profit Factor:       {metrics['profit_factor']:.2f}")
    print(f"Average Win:         ${metrics['avg_win']:.2f}")
    print(f"Average Loss:        ${metrics['avg_loss']:.2f}")
    
    print("\n📉 RISK METRICS:")
    print("-" * 40)
    print(f"Daily Volatility:    {metrics['volatility']:.2f}%")
    print(f"Value at Risk (95%): {metrics['var_95']:.2f}%")
    print(f"CVaR (95%):          {metrics['cvar_95']:.2f}%")
    print(f"Avg Daily Return:    {metrics['avg_daily_return']:.3f}%")


def print_monte_carlo_results(mc_results: Dict):
    """Print formatted Monte Carlo results"""
    
    stats = mc_results['statistics']
    
    print("\n" + "="*80)
    print("MONTE CARLO SIMULATION RESULTS")
    print("="*80)
    
    print("\n📊 SHARPE RATIO DISTRIBUTION:")
    print("-" * 40)
    sharpe_stats = stats['sharpe_ratios']
    print(f"Mean:                {sharpe_stats['mean']:.3f}")
    print(f"Std Dev:             {sharpe_stats['std']:.3f}")
    print(f"5th Percentile:      {sharpe_stats['percentiles']['p5']:.3f}")
    print(f"25th Percentile:     {sharpe_stats['percentiles']['p25']:.3f}")
    print(f"Median:              {sharpe_stats['percentiles']['p50']:.3f}")
    print(f"75th Percentile:     {sharpe_stats['percentiles']['p75']:.3f}")
    print(f"95th Percentile:     {sharpe_stats['percentiles']['p95']:.3f}")
    
    print("\n📈 RETURN DISTRIBUTION:")
    print("-" * 40)
    return_stats = stats['total_returns']
    print(f"Mean Return:         {return_stats['mean']:.2f}%")
    print(f"Std Dev:             {return_stats['std']:.2f}%")
    print(f"5th Percentile:      {return_stats['percentiles']['p5']:.2f}%")
    print(f"Median:              {return_stats['percentiles']['p50']:.2f}%")
    print(f"95th Percentile:     {return_stats['percentiles']['p95']:.2f}%")
    
    print("\n🎯 PROBABILITY ANALYSIS:")
    print("-" * 40)
    prob = stats['probability_metrics']
    print(f"P(Sharpe > 1.0):     {prob['prob_sharpe_above_1']:.1f}%")
    print(f"P(Sharpe > 1.5):     {prob['prob_sharpe_above_1.5']:.1f}%")
    print(f"P(Sharpe > 2.0):     {prob['prob_sharpe_above_2']:.1f}%")
    print(f"P(Positive Return):  {prob['prob_positive_return']:.1f}%")
    print(f"P(DD < 10%):         {prob['prob_drawdown_below_10']:.1f}%")


def save_results_to_file(backtest_results: Dict, mc_results: Dict, filename: str = "atlas_backtest_results.json"):
    """Save all results to JSON file"""
    
    # Convert numpy arrays to lists for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Series):
            return obj.tolist()
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        return obj
    
    # Prepare data for saving
    save_data = {
        'backtest': {
            'metrics': backtest_results['metrics'],
            'n_trades': len(backtest_results['trades']),
            'sample_trades': backtest_results['trades'][:10] if backtest_results['trades'] else []
        },
        'monte_carlo': {
            'statistics': mc_results['statistics']
        },
        'timestamp': datetime.now().isoformat(),
        'config': {
            'initial_capital': BacktestConfig.INITIAL_CAPITAL,
            'pairs': BacktestConfig.PAIRS
        }
    }
    
    # Convert all numpy types
    import json
    
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            return super().default(obj)
    
    # Save to file
    with open(filename, 'w') as f:
        json.dump(save_data, f, indent=2, cls=NumpyEncoder)
    
    print(f"\n✅ Results saved to {filename}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("ATLAS STATISTICAL ARBITRAGE - INSTITUTIONAL BACKTEST")
    print("="*80)
    print("Professional-grade backtesting with Monte Carlo simulation")
    print("-"*80)
    
    # Initialize configuration
    config = BacktestConfig()
    
    print("\n📋 Configuration:")
    print(f"  Pairs: {len(config.PAIRS)}")
    print(f"  Initial Capital: ${config.INITIAL_CAPITAL:,}")
    print(f"  Entry Z-Score: {config.ENTRY_Z_SCORE}")
    print(f"  Exit Z-Score: {config.EXIT_Z_SCORE}")
    print(f"  Transaction Cost: {config.TRANSACTION_COST*10000:.1f} bps")
    
    # Generate realistic data
    print("\n📊 Generating market data...")
    data_generator = DataGenerator()
    market_data = data_generator.generate_correlated_pairs()
    print(f"  Generated {len(market_data)} symbols with 2 years of data")
    
    # Run backtest
    print("\n🔄 Running backtest...")
    engine = BacktestEngine(config)
    backtest_results = engine.run_backtest(market_data)
    
    # Print backtest results
    print_backtest_results(backtest_results)
    
    # Run Monte Carlo simulation
    simulator = MonteCarloSimulator(config)
    mc_results = simulator.run_monte_carlo(n_simulations=1000)
    
    # Print Monte Carlo results
    print_monte_carlo_results(mc_results)
    
    # Risk Assessment
    print("\n" + "="*80)
    print("RISK ASSESSMENT")
    print("="*80)
    
    sharpe = backtest_results['metrics']['sharpe_ratio']
    mc_mean_sharpe = mc_results['statistics']['sharpe_ratios']['mean']
    
    if sharpe > 2.0:
        assessment = "EXCELLENT - Institutional quality"
        color = "✅"
    elif sharpe > 1.5:
        assessment = "VERY GOOD - Professional grade"
        color = "✅"
    elif sharpe > 1.0:
        assessment = "GOOD - Acceptable for deployment"
        color = "⚠️"
    else:
        assessment = "NEEDS IMPROVEMENT - Review parameters"
        color = "❌"
    
    print(f"\n{color} Overall Assessment: {assessment}")
    print(f"   Backtest Sharpe: {sharpe:.3f}")
    print(f"   Monte Carlo Mean Sharpe: {mc_mean_sharpe:.3f}")
    print(f"   Confidence in Results: {mc_results['statistics']['probability_metrics']['prob_sharpe_above_1']:.1f}%")
    
    # Trading recommendations
    print("\n💡 RECOMMENDATIONS:")
    print("-" * 40)
    
    if sharpe > 1.5:
        print("✅ Strategy is ready for paper trading")
        print("✅ Consider starting with 50% of intended capital")
        print("✅ Monitor for 2 weeks before going live")
    else:
        print("⚠️ Continue optimizing parameters")
        print("⚠️ Consider tighter entry thresholds")
        print("⚠️ Review pair selection for better cointegration")
    
    # Save results
    save_results_to_file(backtest_results, mc_results)
    
    print("\n" + "="*80)
    print("BACKTEST COMPLETE")
    print("="*80)
    