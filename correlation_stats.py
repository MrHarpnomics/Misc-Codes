"""
Professional Pairs Trading System - Institutional-Grade Analytics
Advanced statistical arbitrage with comprehensive risk analysis
Combines pairs trading logic with professional risk management metrics
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, optimize
from scipy.stats import norm, t, jarque_bera, anderson
from statsmodels.tsa.stattools import coint, adfuller
from sklearn.linear_model import LinearRegression
from itertools import product
import warnings
warnings.filterwarnings('ignore')

class ProfessionalPairsTrading:
    def __init__(self, symbol1='XLF', symbol2='XLK', start_date='2020-01-01', 
                 end_date=None, initial_capital=100000):
        self.symbol1 = symbol1
        self.symbol2 = symbol2
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.initial_capital = initial_capital
        
        # Strategy Parameters (optimizable)
        self.correlation_window = 60
        self.zscore_window = 20
        self.entry_threshold = 2.0
        self.exit_threshold = 0.5
        self.stop_loss_threshold = 3.5
        
        # Professional risk parameters
        self.risk_free_rate = None
        self.leverage_limit = 2.0
        self.var_confidence = 0.99
        
        # Position tracking
        self.positions = {symbol1: 0, symbol2: 0}
        self.cash = initial_capital
        
        # Data containers
        self.treasury_data = None
        self.benchmark_data = None
        self.optimization_results = []
        self.daily_returns = []
        
    def fetch_data(self):
        """Download price data including benchmark and risk-free rates"""
        print(f"Fetching {self.symbol1}, {self.symbol2}, benchmark, and treasury data...")
        
        try:
            # Extended start for proper calculation
            extended_start = datetime.strptime(self.start_date, '%Y-%m-%d') - timedelta(days=100)
            
            # Download pair data
            data1 = yf.download(self.symbol1, start=extended_start, end=self.end_date, progress=False)
            data2 = yf.download(self.symbol2, start=extended_start, end=self.end_date, progress=False)
            
            # Download SPY as benchmark
            spy = yf.Ticker('SPY')
            self.benchmark_data = spy.history(start=extended_start, end=self.end_date)
            
            # Download 13-week Treasury Bill rate
            treasury = yf.Ticker('^IRX')
            self.treasury_data = treasury.history(start=extended_start, end=self.end_date)
            
            # Calculate daily risk-free rate
            if len(self.treasury_data) > 0:
                self.risk_free_rate = (self.treasury_data['Close'].mean() / 100) / 252
            else:
                self.risk_free_rate = 0.05 / 252  # 5% annual fallback
            
            # Extract prices properly
            if isinstance(data1.columns, pd.MultiIndex):
                if ('Adj Close', self.symbol1) in data1.columns:
                    prices1 = data1[('Adj Close', self.symbol1)].dropna()
                    prices2 = data2[('Adj Close', self.symbol2)].dropna()
                else:
                    prices1 = data1[('Close', self.symbol1)].dropna()
                    prices2 = data2[('Close', self.symbol2)].dropna()
            else:
                if 'Adj Close' in data1.columns:
                    prices1 = data1['Adj Close'].dropna()
                    prices2 = data2['Adj Close'].dropna()
                else:
                    prices1 = data1['Close'].dropna()
                    prices2 = data2['Close'].dropna()
            
            # Align dates
            common_dates = prices1.index.intersection(prices2.index)
            prices1 = prices1.loc[common_dates]
            prices2 = prices2.loc[common_dates]
            
            # Create combined dataframe
            self.price_data = pd.DataFrame({
                self.symbol1: prices1,
                self.symbol2: prices2
            })
            
            print(f"Data fetched: {len(self.price_data)} trading days")
            print(f"Period: {self.price_data.index[0].date()} to {self.price_data.index[-1].date()}")
            print(f"Risk-free rate: {self.risk_free_rate*252:.2%} annualized")
            
            return self.price_data
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def test_cointegration(self):
        """Professional cointegration testing with detailed statistics"""
        clean_data = self.price_data.dropna()
        series1 = clean_data[self.symbol1]
        series2 = clean_data[self.symbol2]
        
        # Engle-Granger cointegration test
        score, p_value, _ = coint(series1, series2)
        
        # ADF test on spread
        spread = series1 - series2
        adf_score, adf_p_value, _, _, critical_values, _ = adfuller(spread.dropna())
        
        # Additional spread statistics
        spread_stats = {
            'mean': spread.mean(),
            'std': spread.std(),
            'skewness': spread.skew(),
            'kurtosis': spread.kurtosis(),
            'jarque_bera_stat': jarque_bera(spread.dropna())[0],
            'jarque_bera_p': jarque_bera(spread.dropna())[1]
        }
        
        results = {
            'eg_score': score,
            'eg_p_value': p_value,
            'adf_score': adf_score,
            'adf_p_value': adf_p_value,
            'adf_critical_values': critical_values,
            'is_cointegrated': p_value < 0.05,
            'cointegration_strength': 'Strong' if p_value < 0.01 else 'Moderate' if p_value < 0.05 else 'Weak',
            'spread_statistics': spread_stats
        }
        
        print(f"Professional Cointegration Analysis for {self.symbol1}-{self.symbol2}:")
        print(f"   Engle-Granger p-value: {p_value:.6f}")
        print(f"   ADF p-value: {adf_p_value:.6f}")
        print(f"   ADF Critical Values: 1%={critical_values['1%']:.3f}, 5%={critical_values['5%']:.3f}")
        print(f"   Cointegrated: {'Yes' if p_value < 0.05 else 'No'} ({results['cointegration_strength']})")
        print(f"   Spread Normality: {'Normal' if spread_stats['jarque_bera_p'] > 0.05 else 'Non-Normal'}")
        
        self.cointegration_results = results
        return results
    
    def calculate_indicators(self):
        """Calculate technical indicators with advanced statistics"""
        df = self.price_data.copy()
        
        # Basic spread calculations
        df['spread'] = df[self.symbol1] - df[self.symbol2]
        df['price_ratio'] = df[self.symbol1] / df[self.symbol2]
        df['log_ratio'] = np.log(df[self.symbol1]) - np.log(df[self.symbol2])
        
        # Rolling statistics
        df['correlation'] = df[self.symbol1].rolling(self.correlation_window).corr(df[self.symbol2])
        df['spread_mean'] = df['spread'].rolling(self.zscore_window).mean()
        df['spread_std'] = df['spread'].rolling(self.zscore_window).std()
        df['zscore'] = (df['spread'] - df['spread_mean']) / df['spread_std']
        
        # Advanced volatility measures
        df[f'{self.symbol1}_returns'] = df[self.symbol1].pct_change()
        df[f'{self.symbol2}_returns'] = df[self.symbol2].pct_change()
        df[f'{self.symbol1}_volatility'] = df[f'{self.symbol1}_returns'].rolling(20).std() * np.sqrt(252)
        df[f'{self.symbol2}_volatility'] = df[f'{self.symbol2}_returns'].rolling(20).std() * np.sqrt(252)
        
        # Rolling correlation statistics
        df['correlation_mean'] = df['correlation'].rolling(60).mean()
        df['correlation_std'] = df['correlation'].rolling(60).std()
        
        # Hedge ratio calculation with advanced regression
        def rolling_hedge_ratio(window):
            ratios = []
            r_squared = []
            for i in range(len(df)):
                if i < window:
                    ratios.append(np.nan)
                    r_squared.append(np.nan)
                else:
                    y = df[self.symbol1].iloc[i-window:i]
                    x = df[self.symbol2].iloc[i-window:i].values.reshape(-1, 1)
                    if len(x) > 0:
                        reg = LinearRegression().fit(x, y)
                        ratios.append(reg.coef_[0])
                        r_squared.append(reg.score(x, y))
                    else:
                        ratios.append(np.nan)
                        r_squared.append(np.nan)
            return ratios, r_squared
        
        ratios, r_squared = rolling_hedge_ratio(self.correlation_window)
        df['hedge_ratio'] = ratios
        df['hedge_r_squared'] = r_squared
        
        # Market regime detection
        df['regime_volatility'] = df['spread'].rolling(20).std()
        df['regime_trend'] = df['spread'].rolling(20).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0])
        
        self.technical_data = df
        return df
    
    def generate_signals(self):
        """Generate trading signals with regime awareness"""
        df = self.technical_data.copy()
        df['signal'] = 0
        df['position_type'] = 'none'
        df['signal_strength'] = 1.0
        
        for i in range(1, len(df)):
            current_zscore = df['zscore'].iloc[i]
            prev_signal = df['signal'].iloc[i-1]
            correlation = df['correlation'].iloc[i]
            hedge_r_squared = df['hedge_r_squared'].iloc[i]
            
            # Adjust signal strength based on correlation and hedge quality
            signal_strength = 1.0
            if not pd.isna(correlation) and correlation > 0.7:
                signal_strength *= 1.2
            if not pd.isna(hedge_r_squared) and hedge_r_squared > 0.8:
                signal_strength *= 1.1
                
            df.loc[df.index[i], 'signal_strength'] = signal_strength
            
            # Entry signals with regime awareness
            if current_zscore > self.entry_threshold and prev_signal == 0:
                df.loc[df.index[i], 'signal'] = -1  # Short symbol1, Long symbol2
                df.loc[df.index[i], 'position_type'] = f'short_{self.symbol1}_long_{self.symbol2}'
            elif current_zscore < -self.entry_threshold and prev_signal == 0:
                df.loc[df.index[i], 'signal'] = 1   # Long symbol1, Short symbol2
                df.loc[df.index[i], 'position_type'] = f'long_{self.symbol1}_short_{self.symbol2}'
            
            # Exit signals
            elif abs(current_zscore) < self.exit_threshold and prev_signal != 0:
                df.loc[df.index[i], 'signal'] = 0
                df.loc[df.index[i], 'position_type'] = 'close'
            
            # Stop loss
            elif abs(current_zscore) > self.stop_loss_threshold and prev_signal != 0:
                df.loc[df.index[i], 'signal'] = 0
                df.loc[df.index[i], 'position_type'] = 'stop_loss'
            
            # Hold position
            else:
                df.loc[df.index[i], 'signal'] = prev_signal
                df.loc[df.index[i], 'position_type'] = df['position_type'].iloc[i-1]
        
        self.signals_data = df
        return df
    
    def calculate_optimal_position_size(self, current_equity, current_volatility, signal_strength=1.0):
        """Advanced position sizing using multiple methods"""
        target_volatility = 0.15  # 15% annual target
        
        # Method 1: Volatility targeting
        if current_volatility > 0:
            vol_adjustment = target_volatility / current_volatility
        else:
            vol_adjustment = 1.0
        
        # Method 2: Kelly Criterion (if we have trade history)
        kelly_fraction = 0.02  # Default 2%
        if len(self.trades_history) > 10:
            trade_pnls = [trade['pnl'] for trade in self.trades_history if 'pnl' in trade and trade['pnl'] != 0]
            if trade_pnls:
                wins = [pnl for pnl in trade_pnls if pnl > 0]
                losses = [abs(pnl) for pnl in trade_pnls if pnl < 0]
                
                if wins and losses:
                    win_rate = len(wins) / len(trade_pnls)
                    avg_win = np.mean(wins)
                    avg_loss = np.mean(losses)
                    
                    if avg_loss > 0:
                        b = avg_win / avg_loss
                        kelly_fraction = max(0, min((win_rate * b - (1 - win_rate)) / b, 0.25))
        
        # Combine methods
        position_fraction = min(kelly_fraction * vol_adjustment * signal_strength, 0.45)
        return position_fraction
    
    def backtest_strategy(self):
        """Professional backtest with comprehensive tracking"""
        df = self.signals_data.copy()
        
        portfolio_values = []
        positions = {self.symbol1: 0, self.symbol2: 0}
        cash = self.initial_capital
        trades = []
        
        for i, (date, row) in enumerate(df.iterrows()):
            price1 = row[self.symbol1]
            price2 = row[self.symbol2]
            signal = row['signal']
            position_type = row['position_type']
            signal_strength = row.get('signal_strength', 1.0)
            
            # Calculate portfolio value
            portfolio_value = cash + (positions[self.symbol1] * price1) + (positions[self.symbol2] * price2)
            portfolio_values.append(portfolio_value)
            
            # Calculate daily return
            if len(portfolio_values) > 1:
                daily_return = (portfolio_value - portfolio_values[-2]) / portfolio_values[-2]
            else:
                daily_return = 0
            self.daily_returns.append(daily_return)
            
            # Execute trades with advanced position sizing
            if position_type.startswith(('short_', 'long_')) and positions[self.symbol1] == 0:
                # Calculate volatility for position sizing
                recent_vol = df[f'{self.symbol1}_volatility'].iloc[max(0, i-20):i].mean()
                if pd.isna(recent_vol):
                    recent_vol = 0.20  # Default 20% volatility
                
                position_fraction = self.calculate_optimal_position_size(
                    portfolio_value, recent_vol, signal_strength
                )
                
                available_capital = portfolio_value * position_fraction
                
                hedge_ratio = row.get('hedge_ratio', 1.0)
                if pd.isna(hedge_ratio):
                    hedge_ratio = 1.0
                
                if 'short_' + self.symbol1 in position_type:
                    shares1 = -int(available_capital / price1)
                    shares2 = int(available_capital * hedge_ratio / price2)
                else:
                    shares1 = int(available_capital / price1)
                    shares2 = -int(available_capital * hedge_ratio / price2)
                
                cost1 = shares1 * price1
                cost2 = shares2 * price2
                
                positions[self.symbol1] += shares1
                positions[self.symbol2] += shares2
                cash -= (cost1 + cost2)
                
                trades.append({
                    'date': date, 'type': 'entry', 'position_type': position_type,
                    'shares1': shares1, 'shares2': shares2,
                    'price1': price1, 'price2': price2, 'zscore': row['zscore'],
                    'correlation': row.get('correlation', np.nan),
                    'signal_strength': signal_strength,
                    'position_fraction': position_fraction
                })
            
            elif position_type in ['close', 'stop_loss'] and (positions[self.symbol1] != 0 or positions[self.symbol2] != 0):
                proceeds1 = positions[self.symbol1] * price1
                proceeds2 = positions[self.symbol2] * price2
                
                # Find matching entry trade for P&L calculation
                entry_trade = None
                for trade in reversed(trades):
                    if trade['type'] == 'entry':
                        entry_trade = trade
                        break
                
                if entry_trade:
                    pnl1 = (price1 - entry_trade['price1']) * entry_trade['shares1']
                    pnl2 = (price2 - entry_trade['price2']) * entry_trade['shares2']
                    total_pnl = pnl1 + pnl2
                else:
                    total_pnl = 0
                
                cash += (proceeds1 + proceeds2)
                
                trades.append({
                    'date': date, 'type': 'exit', 'position_type': position_type,
                    'shares1': -positions[self.symbol1], 'shares2': -positions[self.symbol2],
                    'price1': price1, 'price2': price2, 'zscore': row['zscore'],
                    'pnl': total_pnl,
                    'holding_period': (date - entry_trade['date']).days if entry_trade else 0
                })
                
                positions[self.symbol1] = 0
                positions[self.symbol2] = 0
        
        df['portfolio_value'] = portfolio_values
        df['strategy_returns'] = self.daily_returns
        
        self.backtest_results = df
        self.trades_history = trades
        self.final_portfolio_value = portfolio_values[-1]
        
        return df
    
    def calculate_professional_metrics(self):
        """Calculate comprehensive institutional-grade performance metrics"""
        if not self.backtest_results is not None:
            print("No backtest results. Run backtest first.")
            return None
        
        df = self.backtest_results
        returns = pd.Series(self.daily_returns[1:])  # Skip first zero return
        
        # Basic performance
        initial_equity = self.initial_capital
        final_equity = self.final_portfolio_value
        total_return = (final_equity - initial_equity) / initial_equity
        
        # Annualized metrics
        num_days = len(returns)
        years = num_days / 252
        annual_return = (1 + total_return) ** (1/years) - 1 if years > 0 else 0
        
        # === DRAWDOWN ANALYSIS ===
        equity_values = df['portfolio_value'].values
        peaks = np.maximum.accumulate(equity_values)
        drawdowns = (equity_values - peaks) / peaks
        max_drawdown = np.min(drawdowns)
        
        # Drawdown durations
        in_drawdown = drawdowns < 0
        drawdown_periods = []
        current_period = 0
        
        for is_dd in in_drawdown:
            if is_dd:
                current_period += 1
            else:
                if current_period > 0:
                    drawdown_periods.append(current_period)
                    current_period = 0
        
        avg_drawdown_duration = np.mean(drawdown_periods) if drawdown_periods else 0
        max_drawdown_duration = max(drawdown_periods) if drawdown_periods else 0
        
        # === RISK METRICS ===
        volatility = returns.std() * np.sqrt(252)
        excess_returns = returns - self.risk_free_rate
        sharpe_ratio = (excess_returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
        
        # Sortino ratio
        downside_returns = returns[returns < 0]
        downside_deviation = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = ((returns.mean() - self.risk_free_rate) * 252) / downside_deviation if downside_deviation > 0 else 0
        
        # Calmar ratio
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # === BENCHMARK COMPARISON ===
        if self.benchmark_data is not None and len(self.benchmark_data) > 0:
            benchmark_aligned = self.benchmark_data.reindex(df.index)
            benchmark_returns = benchmark_aligned['Close'].pct_change().fillna(0)
            
            active_returns = returns - benchmark_returns[:len(returns)]
            tracking_error = active_returns.std() * np.sqrt(252)
            information_ratio = (active_returns.mean() * 252) / tracking_error if tracking_error > 0 else 0
            
            # Beta and Alpha
            if len(benchmark_returns) > 0 and benchmark_returns.std() > 0:
                covariance = np.cov(returns[:len(benchmark_returns)], benchmark_returns)[0,1]
                variance_benchmark = benchmark_returns.var()
                beta = covariance / variance_benchmark if variance_benchmark > 0 else 0
                benchmark_annual = benchmark_returns.mean() * 252
                alpha = annual_return - (self.risk_free_rate * 252 + beta * (benchmark_annual - self.risk_free_rate * 252))
            else:
                beta = 0
                alpha = annual_return
        else:
            information_ratio = 0
            beta = 0
            alpha = annual_return
        
        # === ADVANCED RISK METRICS ===
        # Omega ratio
        threshold = self.risk_free_rate
        gains = returns[returns > threshold] - threshold
        losses = threshold - returns[returns <= threshold]
        omega_ratio = gains.sum() / losses.sum() if losses.sum() > 0 else float('inf')
        
        # Ulcer Index
        dd_squared = drawdowns ** 2
        ulcer_index = np.sqrt(dd_squared.mean()) * 100
        
        # Value at Risk and Conditional VaR
        var_95 = np.percentile(returns, 5)
        var_99 = np.percentile(returns, 1)
        cvar_95 = returns[returns <= var_95].mean()
        cvar_99 = returns[returns <= var_99].mean()
        
        # Gain to Pain ratio
        sum_returns = returns.sum()
        sum_negative_returns = abs(returns[returns < 0].sum())
        gain_to_pain = sum_returns / sum_negative_returns if sum_negative_returns > 0 else float('inf')
        
        # === STATISTICAL TESTS ===
        jarque_bera_stat, jarque_bera_p = jarque_bera(returns.dropna())
        is_normal = jarque_bera_p > 0.05
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        # === TRADE ANALYSIS ===
        trade_pairs = self.match_trade_pairs()
        trade_pnls = [t['pnl'] for t in trade_pairs if 'pnl' in t]
        
        if trade_pnls:
            winning_trades = [pnl for pnl in trade_pnls if pnl > 0]
            losing_trades = [pnl for pnl in trade_pnls if pnl < 0]
            
            win_rate = len(winning_trades) / len(trade_pnls)
            avg_win = np.mean(winning_trades) if winning_trades else 0
            avg_loss = np.mean(losing_trades) if losing_trades else 0
            profit_factor = abs(sum(winning_trades) / sum(losing_trades)) if losing_trades else float('inf')
            payoff_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
            expected_value = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)
            
            # Kelly Criterion
            if win_rate > 0 and payoff_ratio != float('inf'):
                kelly_fraction = (win_rate * payoff_ratio - (1 - win_rate)) / payoff_ratio
                kelly_fraction = max(0, min(kelly_fraction, 0.25))
            else:
                kelly_fraction = 0
        else:
            win_rate = avg_win = avg_loss = profit_factor = payoff_ratio = 0
            expected_value = kelly_fraction = 0
        
        # Buy-and-hold comparison
        bh1_return = (df[self.symbol1].iloc[-1] / df[self.symbol1].iloc[0]) - 1
        bh2_return = (df[self.symbol2].iloc[-1] / df[self.symbol2].iloc[0]) - 1
        equal_weight_bh = (bh1_return + bh2_return) / 2
        
        metrics = {
            # Performance
            'total_return': total_return,
            'annual_return': annual_return,
            'final_equity': final_equity,
            
            # Risk
            'max_drawdown': max_drawdown,
            'avg_drawdown_duration': avg_drawdown_duration,
            'max_drawdown_duration': max_drawdown_duration,
            'volatility': volatility,
            
            # Risk-adjusted returns
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'information_ratio': information_ratio,
            'omega_ratio': omega_ratio,
            
            # Market correlation
            'beta': beta,
            'alpha': alpha,
            
            # Advanced risk
            'ulcer_index': ulcer_index,
            'var_95': var_95,
            'var_99': var_99,
            'cvar_95': cvar_95,
            'cvar_99': cvar_99,
            'gain_to_pain': gain_to_pain,
            
            # Statistical properties
            'skewness': skewness,
            'kurtosis': kurtosis,
            'is_normal': is_normal,
            'jarque_bera_p': jarque_bera_p,
            
            # Trade analysis
            'total_trades': len(trade_pnls),
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'payoff_ratio': payoff_ratio,
            'expected_value': expected_value,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'kelly_fraction': kelly_fraction,
            
            # Benchmarks
            'bh1_return': bh1_return,
            'bh2_return': bh2_return,
            'equal_weight_bh': equal_weight_bh,
            'alpha_vs_bh': total_return - equal_weight_bh,
            
            # Risk-free rate
            'risk_free_rate': self.risk_free_rate * 252
        }
        
        self.performance_metrics = metrics
        return metrics
    
    def match_trade_pairs(self):
        """Match entry/exit trades with comprehensive tracking"""
        trades = pd.DataFrame(self.trades_history)
        if len(trades) == 0:
            return []
        
        trade_pairs = []
        i = 0
        
        while i < len(trades) - 1:
            if trades.iloc[i]['type'] == 'entry' and i + 1 < len(trades) and trades.iloc[i+1]['type'] == 'exit':
                entry = trades.iloc[i]
                exit = trades.iloc[i+1]
                
                trade_pairs.append({
                    'entry_date': entry['date'],
                    'exit_date': exit['date'],
                    'pnl': exit.get('pnl', 0),
                    'duration': exit.get('holding_period', 0),
                    'entry_zscore': entry['zscore'],
                    'exit_zscore': exit['zscore'],
                    'entry_correlation': entry.get('correlation', np.nan),
                    'signal_strength': entry.get('signal_strength', 1.0)
                })
                i += 2
            else:
                i += 1
        
        return trade_pairs
    
    def advanced_monte_carlo(self, num_simulations=10000):
        """Advanced Monte Carlo simulation with multiple methodologies"""
        print(f"Running advanced Monte Carlo ({num_simulations:,} simulations)...")
        
        if len(self.daily_returns) < 50:
            print("Insufficient data for Monte Carlo analysis")
            return None
        
        returns = np.array(self.daily_returns[1:])  # Skip first zero
        results = {'bootstrap': [], 'parametric': [], 'block_bootstrap': []}
        
        # === BOOTSTRAP METHOD ===
        for sim in range(num_simulations):
            simulated_returns = np.random.choice(returns, size=len(returns), replace=True)
            
            equity_curve = [self.initial_capital]
            for ret in simulated_returns:
                new_equity = equity_curve[-1] * (1 + ret)
                equity_curve.append(new_equity)
            
            final_equity = equity_curve[-1]
            total_return = (final_equity - self.initial_capital) / self.initial_capital
            
            # Calculate max drawdown
            peaks = np.maximum.accumulate(equity_curve)
            drawdowns = (np.array(equity_curve) - peaks) / peaks
            max_dd = np.min(drawdowns)
            
            results['bootstrap'].append({
                'total_return': total_return,
                'max_drawdown': max_dd,
                'final_equity': final_equity
            })
        
        # === PARAMETRIC METHOD ===
        # Fit t-distribution to returns
        params = t.fit(returns)
        df_param, loc, scale = params
        
        for sim in range(num_simulations):
            simulated_returns = t.rvs(df_param, loc=loc, scale=scale, size=len(returns))
            
            equity_curve = [self.initial_capital]
            for ret in simulated_returns:
                new_equity = equity_curve[-1] * (1 + ret)
                equity_curve.append(max(new_equity, 0))
            
            final_equity = equity_curve[-1]
            total_return = (final_equity - self.initial_capital) / self.initial_capital
            
            peaks = np.maximum.accumulate(equity_curve)
            drawdowns = (np.array(equity_curve) - peaks) / peaks
            max_dd = np.min(drawdowns)
            
            results['parametric'].append({
                'total_return': total_return,
                'max_drawdown': max_dd,
                'final_equity': final_equity
            })
        
        # === BLOCK BOOTSTRAP METHOD ===
        block_size = int(np.sqrt(len(returns)))
        num_blocks = len(returns) // block_size
        
        for sim in range(num_simulations):
            simulated_returns = []
            for _ in range(num_blocks):
                start_idx = np.random.randint(0, len(returns) - block_size)
                block = returns[start_idx:start_idx + block_size]
                simulated_returns.extend(block)
            
            simulated_returns = simulated_returns[:len(returns)]
            
            equity_curve = [self.initial_capital]
            for ret in simulated_returns:
                new_equity = equity_curve[-1] * (1 + ret)
                equity_curve.append(new_equity)
            
            final_equity = equity_curve[-1]
            total_return = (final_equity - self.initial_capital) / self.initial_capital
            
            peaks = np.maximum.accumulate(equity_curve)
            drawdowns = (np.array(equity_curve) - peaks) / peaks
            max_dd = np.min(drawdowns)
            
            results['block_bootstrap'].append({
                'total_return': total_return,
                'max_drawdown': max_dd,
                'final_equity': final_equity
            })
        
        # Analyze results
        analysis = {}
        for method, method_results in results.items():
            df_results = pd.DataFrame(method_results)
            
            analysis[method] = {
                'mean_return': df_results['total_return'].mean(),
                'std_return': df_results['total_return'].std(),
                'median_return': df_results['total_return'].median(),
                'var_95': df_results['total_return'].quantile(0.05),
                'var_99': df_results['total_return'].quantile(0.01),
                'probability_loss': (df_results['total_return'] < 0).mean(),
                'mean_drawdown': df_results['max_drawdown'].mean(),
                'worst_drawdown_95': df_results['max_drawdown'].quantile(0.95)
            }
        
        print("Advanced Monte Carlo complete")
        return {'raw_results': results, 'analysis': analysis, 'num_simulations': num_simulations}
    
    def optimize_parameters(self, param_ranges=None):
        """Parameter optimization with professional metrics"""
        if param_ranges is None:
            param_ranges = {
                'entry_threshold': [1.5, 2.0, 2.5, 3.0],
                'exit_threshold': [0.2, 0.5, 0.8, 1.0],
                'zscore_window': [15, 20, 30, 40],
                'correlation_window': [40, 60, 80, 100]
            }
        
        print(f"Professional parameter optimization for {self.symbol1}-{self.symbol2}...")
        print(f"Testing {np.prod([len(v) for v in param_ranges.values()])} combinations...")
        
        best_sharpe = -999
        best_params = None
        results = []
        
        param_combinations = list(product(*param_ranges.values()))
        
        for i, params in enumerate(param_combinations):
            self.entry_threshold = params[0]
            self.exit_threshold = params[1]
            self.zscore_window = params[2]
            self.correlation_window = params[3]
            
            try:
                self.calculate_indicators()
                self.generate_signals()
                self.backtest_strategy()
                metrics = self.calculate_professional_metrics()
                
                if metrics:
                    results.append({
                        'entry_threshold': params[0],
                        'exit_threshold': params[1],
                        'zscore_window': params[2],
                        'correlation_window': params[3],
                        'sharpe_ratio': metrics['sharpe_ratio'],
                        'total_return': metrics['total_return'],
                        'max_drawdown': metrics['max_drawdown'],
                        'win_rate': metrics['win_rate'],
                        'alpha_vs_bh': metrics['alpha_vs_bh'],
                        'calmar_ratio': metrics['calmar_ratio']
                    })
                    
                    if metrics['sharpe_ratio'] > best_sharpe:
                        best_sharpe = metrics['sharpe_ratio']
                        best_params = params
                
                if (i + 1) % 20 == 0:
                    print(f"   Completed {i + 1}/{len(param_combinations)} combinations...")
                    
            except Exception as e:
                continue
        
        self.optimization_results = pd.DataFrame(results)
        
        if best_params:
            self.entry_threshold = best_params[0]
            self.exit_threshold = best_params[1]
            self.zscore_window = best_params[2]
            self.correlation_window = best_params[3]
            
            print(f"Professional optimization complete!")
            print(f"Best parameters: Entry={best_params[0]}, Exit={best_params[1]}")
            print(f"Z-score window={best_params[2]}, Correlation window={best_params[3]}")
            print(f"Best Sharpe ratio: {best_sharpe:.3f}")
        
        return self.optimization_results
    
    def generate_professional_report(self, mc_results=None):
        """Generate institutional-grade trading report"""
        metrics = self.calculate_professional_metrics()
        if not metrics:
            return
        
        print("\n" + "="*120)
        print("📊 PROFESSIONAL PAIRS TRADING STRATEGY - INSTITUTIONAL RISK ANALYSIS")
        print("="*120)
        
        print(f"\n📈 STRATEGY DETAILS")
        print(f"   Pair: {self.symbol1} vs {self.symbol2}")
        print(f"   Period: {self.start_date} to {self.price_data.index[-1].strftime('%Y-%m-%d')}")
        print(f"   Initial Capital: ${self.initial_capital:,.2f}")
        print(f"   Risk-Free Rate: {metrics['risk_free_rate']:.2%} (annualized)")
        print(f"   Cointegration: {self.cointegration_results['cointegration_strength']}")
        
        print(f"\n💰 PERFORMANCE METRICS")
        print(f"   Final Equity: ${metrics['final_equity']:,.2f}")
        print(f"   Total Return: {metrics['total_return']:+.2%}")
        print(f"   Annualized Return: {metrics['annual_return']:+.2%}")
        print(f"   Alpha vs Equal-Weight B&H: {metrics['alpha_vs_bh']:+.2%}")
        print(f"   Beta vs SPY: {metrics['beta']:.3f}")
        
        print(f"\n🛡️ RISK METRICS")
        print(f"   Maximum Drawdown: {metrics['max_drawdown']:-.2%}")
        print(f"   Average Drawdown Duration: {metrics['avg_drawdown_duration']:.0f} days")
        print(f"   Volatility (Annual): {metrics['volatility']:.2%}")
        print(f"   Ulcer Index: {metrics['ulcer_index']:.2f}")
        print(f"   Value at Risk (95%): {metrics['var_95']:-.2%} daily")
        print(f"   Conditional VaR (95%): {metrics['cvar_95']:-.2%} daily")
        
        print(f"\n📊 RISK-ADJUSTED RETURNS")
        print(f"   Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
        print(f"   Sortino Ratio: {metrics['sortino_ratio']:.3f}")
        print(f"   Calmar Ratio: {metrics['calmar_ratio']:.3f}")
        print(f"   Information Ratio: {metrics['information_ratio']:.3f}")
        print(f"   Omega Ratio: {metrics['omega_ratio']:.3f}")
        print(f"   Gain-to-Pain Ratio: {metrics['gain_to_pain']:.3f}")
        
        print(f"\n📈 TRADE STATISTICS")
        print(f"   Total Trades: {metrics['total_trades']}")
        print(f"   Win Rate: {metrics['win_rate']:.1%}")
        print(f"   Profit Factor: {metrics['profit_factor']:.2f}")
        print(f"   Payoff Ratio: {metrics['payoff_ratio']:.2f}")
        print(f"   Expected Value per Trade: ${metrics['expected_value']:,.2f}")
        
        print(f"\n📐 STATISTICAL PROPERTIES")
        print(f"   Skewness: {metrics['skewness']:.3f}")
        print(f"   Kurtosis: {metrics['kurtosis']:.3f}")
        print(f"   Distribution: {'Normal' if metrics['is_normal'] else 'Non-Normal'} (p={metrics['jarque_bera_p']:.4f})")
        
        print(f"\n📊 BENCHMARK COMPARISON")
        print(f"   {self.symbol1} Buy & Hold: {metrics['bh1_return']:+.2%}")
        print(f"   {self.symbol2} Buy & Hold: {metrics['bh2_return']:+.2%}")
        print(f"   Equal-Weight Portfolio: {metrics['equal_weight_bh']:+.2%}")
        
        winner = "Pairs Strategy" if metrics['alpha_vs_bh'] > 0 else "Buy & Hold"
        alpha_mag = abs(metrics['alpha_vs_bh'])
        print(f"   🏆 WINNER: {winner} (+{alpha_mag:.2%})")
        
        print(f"\n💡 OPTIMAL POSITION SIZING")
        print(f"   Kelly Criterion Fraction: {metrics['kelly_fraction']:.1%}")
        
        # Monte Carlo results
        if mc_results:
            print(f"\n🎲 MONTE CARLO ANALYSIS ({mc_results['num_simulations']:,} simulations)")
            
            for method in ['bootstrap', 'parametric', 'block_bootstrap']:
                if method in mc_results['analysis']:
                    analysis = mc_results['analysis'][method]
                    method_name = method.replace('_', ' ').title()
                    
                    print(f"\n   {method_name}:")
                    print(f"      Expected Return: {analysis['mean_return']:+.2%} ± {analysis['std_return']:.2%}")
                    print(f"      95% VaR: {analysis['var_95']:-.2%}")
                    print(f"      Probability of Loss: {analysis['probability_loss']:.1%}")
                    print(f"      Expected Max Drawdown: {analysis['mean_drawdown']:-.2%}")
        
        print("\n" + "="*120)
        print("📝 PROFESSIONAL ASSESSMENT")
        
        # Risk warnings
        if metrics['sharpe_ratio'] < 0.5:
            print("   ⚠️  Below-average risk-adjusted returns")
        if metrics['max_drawdown'] < -0.25:
            print("   ⚠️  High maximum drawdown detected")
        if not metrics['is_normal']:
            print("   ⚠️  Non-normal return distribution - tail risk considerations")
        if not self.cointegration_results['is_cointegrated']:
            print("   ⚠️  Pair not cointegrated - strategy may not be viable")
        
        print("="*120)
    
    def create_professional_dashboard(self, mc_results=None):
        """Create institutional-grade visualization dashboard"""
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        df = self.backtest_results
        
        # 1. Equity curve with profit/loss regions
        ax1 = fig.add_subplot(gs[0, :])
        equity_values = df['portfolio_value']
        
        ax1.plot(df.index, equity_values, linewidth=2, color='blue', label='Strategy')
        ax1.fill_between(df.index, self.initial_capital, equity_values,
                         where=(equity_values >= self.initial_capital),
                         color='green', alpha=0.3, label='Profit')
        ax1.fill_between(df.index, self.initial_capital, equity_values,
                         where=(equity_values < self.initial_capital),
                         color='red', alpha=0.3, label='Loss')
        
        # Add benchmarks
        bh1_values = self.initial_capital * (df[self.symbol1] / df[self.symbol1].iloc[0])
        bh2_values = self.initial_capital * (df[self.symbol2] / df[self.symbol2].iloc[0])
        equal_weight_bh = (bh1_values + bh2_values) / 2
        
        ax1.plot(df.index, equal_weight_bh, '--', alpha=0.7, label='Equal Weight B&H')
        
        ax1.set_title(f'{self.symbol1}-{self.symbol2} Professional Pairs Trading Analysis', 
                      fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Underwater curve (drawdown)
        ax2 = fig.add_subplot(gs[1, :])
        peaks = np.maximum.accumulate(equity_values)
        drawdowns = (equity_values - peaks) / peaks * 100
        
        ax2.fill_between(df.index, 0, drawdowns, color='red', alpha=0.7)
        ax2.axhline(y=-10, color='orange', linestyle='--', alpha=0.5, label='10% Warning')
        ax2.axhline(y=-20, color='red', linestyle='--', alpha=0.5, label='20% Critical')
        
        ax2.set_title('Underwater Curve (Drawdown %)', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Returns distribution with statistical overlays
        ax3 = fig.add_subplot(gs[2, 0])
        returns = pd.Series(self.daily_returns[1:])
        
        ax3.hist(returns, bins=50, density=True, alpha=0.7, color='blue', edgecolor='black')
        
        # Normal fit
        mu, sigma = returns.mean(), returns.std()
        x = np.linspace(returns.min(), returns.max(), 100)
        ax3.plot(x, norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal')
        
        # t-distribution fit
        params = t.fit(returns)
        ax3.plot(x, t.pdf(x, *params), 'g-', linewidth=2, label='t-Distribution')
        
        ax3.set_title('Returns Distribution', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Z-score and signals
        ax4 = fig.add_subplot(gs[2, 1])
        ax4.plot(df.index, df['zscore'], color='blue', alpha=0.7)
        ax4.axhline(y=self.entry_threshold, color='red', linestyle='--', alpha=0.5)
        ax4.axhline(y=-self.entry_threshold, color='red', linestyle='--', alpha=0.5)
        ax4.axhline(y=self.exit_threshold, color='green', linestyle='--', alpha=0.5)
        ax4.axhline(y=-self.exit_threshold, color='green', linestyle='--', alpha=0.5)
        
        ax4.set_title('Z-Score & Thresholds', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # 5. Rolling Sharpe ratio
        ax5 = fig.add_subplot(gs[2, 2])
        rolling_window = 60
        rolling_returns = returns.rolling(rolling_window)
        rolling_sharpe = (rolling_returns.mean() / rolling_returns.std()) * np.sqrt(252)
        
        ax5.plot(df.index[rolling_window:], rolling_sharpe.dropna(), color='purple')
        ax5.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax5.axhline(y=1, color='green', linestyle='--', alpha=0.5)
        
        ax5.set_title('Rolling Sharpe Ratio', fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        
        # 6. Monte Carlo results
        if mc_results:
            ax6 = fig.add_subplot(gs[3, :])
            
            colors = {'bootstrap': 'blue', 'parametric': 'red', 'block_bootstrap': 'green'}
            
            for method, color in colors.items():
                if method in mc_results['raw_results']:
                    results_df = pd.DataFrame(mc_results['raw_results'][method])
                    ax6.hist(results_df['total_return'], bins=50, alpha=0.5,
                            label=method.replace('_', ' ').title(), color=color, density=True)
            
            ax6.axvline(x=0, color='black', linestyle='--', linewidth=2, label='Break-even')
            ax6.set_title('Monte Carlo Return Distributions', fontsize=14, fontweight='bold')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
        
        plt.suptitle(f'Professional Pairs Trading Analysis - {self.symbol1} vs {self.symbol2}',
                     fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    def run_professional_analysis(self, optimize=True, monte_carlo=True):
        """Execute complete professional analysis"""
        print(f"Professional Pairs Trading Analysis: {self.symbol1} vs {self.symbol2}")
        print("=" * 80)
        
        # Fetch data
        if self.fetch_data() is None:
            return None
        
        # Test cointegration
        self.test_cointegration()
        
        # Optimize if requested
        if optimize:
            self.optimize_parameters()
        
        # Run analysis
        self.calculate_indicators()
        self.generate_signals()
        self.backtest_strategy()
        
        # Monte Carlo simulation
        mc_results = None
        if monte_carlo:
            mc_results = self.advanced_monte_carlo()
        
        # Generate reports and visualizations
        self.generate_professional_report(mc_results)
        self.create_professional_dashboard(mc_results)
        
        print("\nProfessional analysis complete!")
        return self

# Professional interface functions
def professional_pairs_analysis(symbol1, symbol2, start_date='2020-01-01', 
                               optimize=True, monte_carlo=True):
    """Run professional pairs trading analysis"""
    system = ProfessionalPairsTrading(symbol1, symbol2, start_date=start_date)
    return system.run_professional_analysis(optimize=optimize, monte_carlo=monte_carlo)

def compare_multiple_pairs(pairs_list, start_date='2020-01-01'):
    """Professional comparison of multiple pairs"""
    results = []
    
    for symbol1, symbol2 in pairs_list:
        print(f"\nAnalyzing {symbol1} vs {symbol2}")
        print("-" * 50)
        
        try:
            system = ProfessionalPairsTrading(symbol1, symbol2, start_date=start_date)
            system.run_professional_analysis(optimize=True, monte_carlo=False)
            
            if hasattr(system, 'performance_metrics'):
                metrics = system.performance_metrics
                cointegration = system.cointegration_results
                
                results.append({
                    'Pair': f"{symbol1}-{symbol2}",
                    'Total Return': f"{metrics['total_return']:.2%}",
                    'Alpha vs B&H': f"{metrics['alpha_vs_bh']:.2%}",
                    'Sharpe Ratio': f"{metrics['sharpe_ratio']:.3f}",
                    'Calmar Ratio': f"{metrics['calmar_ratio']:.3f}",
                    'Win Rate': f"{metrics['win_rate']:.1%}",
                    'Max Drawdown': f"{metrics['max_drawdown']:.2%}",
                    'Cointegration': cointegration['cointegration_strength'],
                    'P-Value': f"{cointegration['eg_p_value']:.4f}"
                })
        except Exception as e:
            print(f"Error analyzing {symbol1}-{symbol2}: {e}")
    
    if results:
        summary_df = pd.DataFrame(results)
        print("\n" + "="*100)
        print("PROFESSIONAL PAIRS COMPARISON SUMMARY")
        print("="*100)
        print(summary_df.to_string(index=False))
    
    return results

# Elite pairs from research
ELITE_PAIRS = [
    ('USO', 'XLE'),    # Oil vs Energy - Top performer
    ('JPM', 'BAC'),    # Major banks
    ('XLF', 'XLK'),    # Financials vs Technology
    ('GLD', 'TLT'),    # Gold vs Treasury bonds
    ('XLE', 'XLU'),    # Energy vs Utilities
    ('EWA', 'EWC'),    # Australia vs Canada
    ('MSTR', 'BTC'),   # Strategy vs BTC 
]

if __name__ == "__main__":
    print("Professional Pairs Trading System")
    print("=" * 60)
    
    print("\nEnter pair for professional analysis")

    print("Format: SYMBOL1,SYMBOL2")
    print("\nElite pairs from research:")
    for pair in ELITE_PAIRS:
        print(f"  {pair[0]},{pair[1]}")
    
    user_input = input("\nEnter your pair: ").strip().upper()
    
    try:
        if ',' in user_input:
            symbol1, symbol2 = user_input.split(',')
            symbol1 = symbol1.strip()
            symbol2 = symbol2.strip()
        else:
            print("Invalid format. Please use: SYMBOL1,SYMBOL2")
            exit()
        
        if not symbol1 or not symbol2 or symbol1 == symbol2:
            print("Invalid symbols provided.")
            exit()
        
        print(f"\nRunning professional analysis: {symbol1} vs {symbol2}")
        print("=" * 60)
        
        # Run professional analysis
        system = professional_pairs_analysis(symbol1, symbol2, optimize=True, monte_carlo=True)
        
    except KeyboardInterrupt:
        print("\nAnalysis cancelled by user.")
    except Exception as e:
        print(f"\nError: {e}")
        print("Please check that both symbols are valid.")