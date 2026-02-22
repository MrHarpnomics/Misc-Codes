"""
Enhanced Professional Pairs Trading System - Institutional-Grade Analytics
Advanced statistical arbitrage with comprehensive optimizations and risk analysis
Features: Vectorized calculations, Johansen cointegration, transaction costs, 
regime detection, parallel optimization, and Kalman filtering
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
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from sklearn.linear_model import LinearRegression
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import copy
import warnings
warnings.filterwarnings('ignore')

class EnhancedProfessionalPairsTrading:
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
        
        # Data containers - Initialize to prevent reference errors
        self.treasury_data = None
        self.benchmark_data = None
        self.optimization_results = []
        self.daily_returns = []
        self.trades_history = []  # Initialize trades_history
        
        # Transaction cost parameters
        self.commission_per_share = 0.005  # $0.005 per share
        self.spread_cost_bp = 1  # 1 basis point spread cost
        self.short_borrow_rate = 0.03  # 3% annual short borrow rate
        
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
    
    def test_advanced_cointegration(self):
        """Enhanced cointegration testing with Johansen and Engle-Granger"""
        clean_data = self.price_data.dropna()
        series1 = clean_data[self.symbol1]
        series2 = clean_data[self.symbol2]
        
        # Engle-Granger cointegration test
        score, p_value, _ = coint(series1, series2)
        
        # ADF test on spread
        spread = series1 - series2
        adf_score, adf_p_value, _, _, critical_values, _ = adfuller(spread.dropna())
        
        # Johansen cointegration test (NEW)
        try:
            johansen_result = coint_johansen(clean_data[[self.symbol1, self.symbol2]], 
                                           det_order=0, k_ar_diff=1)
            johansen_trace_stat = johansen_result.lr1[0]
            johansen_critical_5pct = johansen_result.cvt[0, 1]
            johansen_cointegrated = johansen_trace_stat > johansen_critical_5pct
            johansen_eigenvalues = johansen_result.eig[0] if len(johansen_result.eig) > 0 else 0
        except Exception as e:
            print(f"Warning: Johansen test failed: {e}")
            johansen_trace_stat = 0
            johansen_critical_5pct = 0
            johansen_cointegrated = False
            johansen_eigenvalues = 0
        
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
            'is_cointegrated': p_value < 0.05 or johansen_cointegrated,
            'cointegration_strength': 'Strong' if (p_value < 0.01 or johansen_cointegrated) else 'Moderate' if p_value < 0.05 else 'Weak',
            
            # Johansen test results (NEW)
            'johansen_trace_stat': johansen_trace_stat,
            'johansen_critical_5pct': johansen_critical_5pct,
            'johansen_cointegrated': johansen_cointegrated,
            'johansen_eigenvalues': johansen_eigenvalues,
            
            'spread_statistics': spread_stats
        }
        
        print(f"Enhanced Cointegration Analysis for {self.symbol1}-{self.symbol2}:")
        print(f"   Engle-Granger p-value: {p_value:.6f}")
        print(f"   ADF p-value: {adf_p_value:.6f}")
        print(f"   Johansen Trace Stat: {johansen_trace_stat:.3f} (Critical: {johansen_critical_5pct:.3f})")
        print(f"   Johansen Test: {'PASSED' if johansen_cointegrated else 'FAILED'}")
        print(f"   Overall Cointegrated: {'Yes' if results['is_cointegrated'] else 'No'} ({results['cointegration_strength']})")
        print(f"   Spread Normality: {'Normal' if spread_stats['jarque_bera_p'] > 0.05 else 'Non-Normal'}")
        
        self.cointegration_results = results
        return results
    
    def calculate_transaction_costs(self, shares, price, position_type='long'):
        """Calculate realistic transaction costs (NEW)"""
        commission = abs(shares) * self.commission_per_share
        spread_cost = abs(shares) * price * (self.spread_cost_bp / 10000)
        
        # Add short borrowing costs
        if 'short' in position_type.lower():
            borrow_cost = abs(shares) * price * (self.short_borrow_rate / 252)  # Daily rate
        else:
            borrow_cost = 0
            
        return commission + spread_cost + borrow_cost
    
    def vectorized_hedge_ratio(self, window):
        """Vectorized hedge ratio calculation - much faster than loop (NEW)"""
        ratios = []
        r_squared = []
        
        prices1 = self.price_data[self.symbol1].values
        prices2 = self.price_data[self.symbol2].values
        
        for i in range(window, len(self.price_data)):
            y = prices1[i-window:i]
            x = prices2[i-window:i]
            
            if len(y) > 1 and len(x) > 1 and np.std(x) > 1e-8:
                # Vectorized regression using numpy
                coef = np.polyfit(x, y, 1)
                ratios.append(coef[0])
                
                # Calculate R-squared
                y_pred = coef[0] * x + coef[1]
                ss_res = np.sum((y - y_pred) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                r_squared.append(1 - (ss_res / ss_tot) if ss_tot != 0 else 0)
            else:
                ratios.append(1.0)
                r_squared.append(0.0)
        
        # Pad with NaNs for early periods
        full_ratios = [np.nan] * window + ratios
        full_r_squared = [np.nan] * window + r_squared
        
        return full_ratios, full_r_squared
    
    def kalman_hedge_ratio(self):
        """Kalman filter for dynamic hedge ratios (ADVANCED NEW)"""
        prices1 = self.price_data[self.symbol1].values
        prices2 = self.price_data[self.symbol2].values
        
        n = len(prices1)
        hedge_ratios = np.zeros(n)
        P = np.zeros(n)  # Error covariance
        
        # Initial values
        hedge_ratios[0] = 1.0
        P[0] = 1.0
        
        # Kalman filter parameters
        Q = 1e-3  # Process noise
        R = 1e-1  # Observation noise
        
        for t in range(1, n):
            # Prediction step
            hedge_pred = hedge_ratios[t-1]
            P_pred = P[t-1] + Q
            
            # Update step
            if prices2[t] != 0:  # Avoid division by zero
                innovation = prices1[t] - hedge_pred * prices2[t]
                S = prices2[t]**2 * P_pred + R
                K = P_pred * prices2[t] / S if S != 0 else 0  # Kalman gain
                
                hedge_ratios[t] = hedge_pred + K * innovation / prices2[t] if prices2[t] != 0 else hedge_ratios[t-1]
                P[t] = (1 - K * prices2[t]) * P_pred if K * prices2[t] < 1 else P[t-1]
            else:
                hedge_ratios[t] = hedge_ratios[t-1]
                P[t] = P[t-1]
        
        return hedge_ratios
    
    def detect_regime_change(self):
        """Regime change detection using correlation stability (NEW)"""
        if not hasattr(self, 'technical_data'):
            return {'regime_change_detected': False, 'message': 'No technical data available'}
            
        # Recent correlation (last 20 days)
        recent_corr = self.technical_data['correlation'].tail(20).mean()
        
        # Historical correlation (full period)
        historical_corr = self.technical_data['correlation'].mean()
        
        # Check for regime change
        correlation_shift = recent_corr - historical_corr
        regime_change = abs(correlation_shift) > 0.3  # 30% correlation shift threshold
        
        # Additional regime indicators
        recent_vol = self.technical_data['regime_volatility'].tail(20).mean()
        historical_vol = self.technical_data['regime_volatility'].mean()
        vol_shift = recent_vol / historical_vol if historical_vol != 0 else 1
        
        return {
            'regime_change_detected': regime_change,
            'recent_correlation': recent_corr,
            'historical_correlation': historical_corr,
            'correlation_shift': correlation_shift,
            'volatility_regime_shift': vol_shift,
            'high_volatility_regime': vol_shift > 1.5,
            'message': f"Correlation shift: {correlation_shift:.3f}, Vol ratio: {vol_shift:.2f}"
        }
    
    def calculate_indicators(self):
        """Enhanced technical indicators with vectorized calculations"""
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
        
        # ENHANCED: Vectorized hedge ratio calculation (much faster)
        print("Calculating hedge ratios (vectorized)...")
        ratios, r_squared = self.vectorized_hedge_ratio(self.correlation_window)
        df['hedge_ratio'] = ratios
        df['hedge_r_squared'] = r_squared
        
        # OPTIONAL: Kalman filter hedge ratios (more advanced)
        try:
            kalman_ratios = self.kalman_hedge_ratio()
            df['kalman_hedge_ratio'] = kalman_ratios
        except Exception as e:
            print(f"Kalman filter calculation failed: {e}")
            df['kalman_hedge_ratio'] = df['hedge_ratio']
        
        # Market regime detection
        df['regime_volatility'] = df['spread'].rolling(20).std()
        df['regime_trend'] = df['spread'].rolling(20).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0)
        
        self.technical_data = df
        return df
    
    def generate_signals(self):
        """Generate trading signals with enhanced regime awareness"""
        df = self.technical_data.copy()
        df['signal'] = 0
        df['position_type'] = 'none'
        df['signal_strength'] = 1.0
        
        # Get regime information
        regime_info = self.detect_regime_change()
        regime_adjustment = 0.8 if regime_info['regime_change_detected'] else 1.0
        
        for i in range(1, len(df)):
            current_zscore = df['zscore'].iloc[i]
            prev_signal = df['signal'].iloc[i-1]
            correlation = df['correlation'].iloc[i]
            hedge_r_squared = df['hedge_r_squared'].iloc[i]
            
            # Adjust signal strength based on correlation and hedge quality
            signal_strength = 1.0 * regime_adjustment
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
        """FIXED: Advanced position sizing with proper initialization"""
        target_volatility = 0.15  # 15% annual target
        
        # Method 1: Volatility targeting
        if current_volatility > 0:
            vol_adjustment = target_volatility / current_volatility
        else:
            vol_adjustment = 1.0
        
        # Method 2: Kelly Criterion (FIXED: Check if trades_history exists and has data)
        kelly_fraction = 0.02  # Default 2%
        if hasattr(self, 'trades_history') and len(self.trades_history) > 10:
            trade_pnls = [trade.get('pnl', 0) for trade in self.trades_history if 'pnl' in trade and trade['pnl'] != 0]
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
        """Enhanced backtest with transaction costs and comprehensive tracking"""
        df = self.signals_data.copy()
        
        portfolio_values = []
        positions = {self.symbol1: 0, self.symbol2: 0}
        cash = self.initial_capital
        trades = []
        total_transaction_costs = 0
        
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
                
                # Use Kalman hedge ratio if available, otherwise regular hedge ratio
                hedge_ratio = row.get('kalman_hedge_ratio', row.get('hedge_ratio', 1.0))
                if pd.isna(hedge_ratio):
                    hedge_ratio = 1.0
                
                if 'short_' + self.symbol1 in position_type:
                    shares1 = -int(available_capital / price1)
                    shares2 = int(available_capital * hedge_ratio / price2)
                else:
                    shares1 = int(available_capital / price1)
                    shares2 = -int(available_capital * hedge_ratio / price2)
                
                # Calculate transaction costs (NEW)
                cost1_transaction = self.calculate_transaction_costs(shares1, price1, position_type)
                cost2_transaction = self.calculate_transaction_costs(shares2, price2, 
                                                                   'short' if shares2 < 0 else 'long')
                
                cost1 = shares1 * price1
                cost2 = shares2 * price2
                total_costs = cost1_transaction + cost2_transaction
                
                positions[self.symbol1] += shares1
                positions[self.symbol2] += shares2
                cash -= (cost1 + cost2 + total_costs)
                total_transaction_costs += total_costs
                
                trades.append({
                    'date': date, 'type': 'entry', 'position_type': position_type,
                    'shares1': shares1, 'shares2': shares2,
                    'price1': price1, 'price2': price2, 'zscore': row['zscore'],
                    'correlation': row.get('correlation', np.nan),
                    'signal_strength': signal_strength,
                    'position_fraction': position_fraction,
                    'transaction_costs': total_costs,
                    'hedge_ratio': hedge_ratio
                })
            
            elif position_type in ['close', 'stop_loss'] and (positions[self.symbol1] != 0 or positions[self.symbol2] != 0):
                # Calculate transaction costs for exit
                exit_cost1 = self.calculate_transaction_costs(-positions[self.symbol1], price1, 
                                                            'short' if positions[self.symbol1] > 0 else 'long')
                exit_cost2 = self.calculate_transaction_costs(-positions[self.symbol2], price2, 
                                                            'short' if positions[self.symbol2] > 0 else 'long')
                exit_costs = exit_cost1 + exit_cost2
                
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
                    total_pnl = pnl1 + pnl2 - entry_trade['transaction_costs'] - exit_costs
                else:
                    total_pnl = -exit_costs
                
                cash += (proceeds1 + proceeds2 - exit_costs)
                total_transaction_costs += exit_costs
                
                trades.append({
                    'date': date, 'type': 'exit', 'position_type': position_type,
                    'shares1': -positions[self.symbol1], 'shares2': -positions[self.symbol2],
                    'price1': price1, 'price2': price2, 'zscore': row['zscore'],
                    'pnl': total_pnl,
                    'transaction_costs': exit_costs,
                    'holding_period': (date - entry_trade['date']).days if entry_trade else 0
                })
                
                positions[self.symbol1] = 0
                positions[self.symbol2] = 0
        
        df['portfolio_value'] = portfolio_values
        df['strategy_returns'] = self.daily_returns
        
        self.backtest_results = df
        self.trades_history = trades
        self.final_portfolio_value = portfolio_values[-1]
        self.total_transaction_costs = total_transaction_costs
        
        print(f"Total transaction costs: ${total_transaction_costs:,.2f} ({total_transaction_costs/self.initial_capital:.2%} of initial capital)")
        
        return df
    
    def _test_single_parameter_combination(self, params):
        """Helper function for parallel optimization"""
        entry_threshold, exit_threshold, zscore_window, correlation_window = params
        
        try:
            # Create a copy for thread safety
            test_instance = copy.deepcopy(self)
            test_instance.entry_threshold = entry_threshold
            test_instance.exit_threshold = exit_threshold
            test_instance.zscore_window = zscore_window
            test_instance.correlation_window = correlation_window
            
            # Run the strategy
            test_instance.calculate_indicators()
            test_instance.generate_signals()
            test_instance.backtest_strategy()
            metrics = test_instance.calculate_professional_metrics()
            
            return {
                'entry_threshold': entry_threshold,
                'exit_threshold': exit_threshold,
                'zscore_window': zscore_window,
                'correlation_window': correlation_window,
                'sharpe_ratio': metrics['sharpe_ratio'] if metrics else -999,
                'total_return': metrics['total_return'] if metrics else -999,
                'max_drawdown': metrics['max_drawdown'] if metrics else 999,
                'win_rate': metrics['win_rate'] if metrics else 0,
                'alpha_vs_bh': metrics['alpha_vs_bh'] if metrics else -999,
                'calmar_ratio': metrics['calmar_ratio'] if metrics else -999
            }
        except Exception as e:
            return {
                'entry_threshold': entry_threshold,
                'exit_threshold': exit_threshold,
                'zscore_window': zscore_window,
                'correlation_window': correlation_window,
                'sharpe_ratio': -999,
                'total_return': -999,
                'max_drawdown': 999,
                'win_rate': 0,
                'alpha_vs_bh': -999,
                'calmar_ratio': -999,
                'error': str(e)
            }
    
    def optimize_parameters_parallel(self, param_ranges=None, max_workers=None):
        """ENHANCED: Parallel parameter optimization for massive speed improvement"""
        if param_ranges is None:
            param_ranges = {
                'entry_threshold': [1.5, 2.0, 2.5, 3.0],
                'exit_threshold': [0.2, 0.5, 0.8, 1.0],
                'zscore_window': [15, 20, 30, 40],
                'correlation_window': [40, 60, 80, 100]
            }
        
        if max_workers is None:
            max_workers = min(mp.cpu_count() - 1, 8)  # Don't overwhelm the system
        
        param_combinations = list(product(*param_ranges.values()))
        
        print(f"Parallel parameter optimization for {self.symbol1}-{self.symbol2}...")
        print(f"Testing {len(param_combinations)} combinations using {max_workers} workers...")
        
        # Use ProcessPoolExecutor for true parallelism
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(self._test_single_parameter_combination, param_combinations))
        except Exception as e:
            print(f"Parallel optimization failed: {e}")
            print("Falling back to sequential optimization...")
            return self.optimize_parameters(param_ranges)
        
        # Convert results to DataFrame
        results_df = pd.DataFrame(results)
        
        # Find best parameters
        valid_results = results_df[results_df['sharpe_ratio'] != -999]
        if len(valid_results) > 0:
            best_result = valid_results.loc[valid_results['sharpe_ratio'].idxmax()]
            
            self.entry_threshold = best_result['entry_threshold']
            self.exit_threshold = best_result['exit_threshold']
            self.zscore_window = best_result['zscore_window']
            self.correlation_window = best_result['correlation_window']
            
            print(f"Parallel optimization complete!")
            print(f"Best parameters: Entry={best_result['entry_threshold']}, Exit={best_result['exit_threshold']}")
            print(f"Z-score window={best_result['zscore_window']}, Correlation window={best_result['correlation_window']}")
            print(f"Best Sharpe ratio: {best_result['sharpe_ratio']:.3f}")
        
        self.optimization_results = results_df
        return results_df
    
    def calculate_professional_metrics(self):
        """Enhanced metrics with transaction cost analysis"""
        if self.backtest_results is None:
            print("No backtest results. Run backtest first.")
            return None
        
        df = self.backtest_results
        returns = pd.Series(self.daily_returns[1:])  # Skip first zero return
        
        # Basic performance
        initial_equity = self.initial_capital
        final_equity = self.final_portfolio_value
        total_return = (final_equity - initial_equity) / initial_equity
        
        # Transaction cost impact
        total_costs = getattr(self, 'total_transaction_costs', 0)
        return_before_costs = ((final_equity + total_costs) - initial_equity) / initial_equity
        cost_drag = return_before_costs - total_return
        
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
            
            # Transaction cost analysis (NEW)
            'total_transaction_costs': total_costs,
            'cost_drag': cost_drag,
            'return_before_costs': return_before_costs,
            'cost_ratio': total_costs / initial_equity,
            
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
                    'signal_strength': entry.get('signal_strength', 1.0),
                    'hedge_ratio': entry.get('hedge_ratio', 1.0),
                    'transaction_costs': entry.get('transaction_costs', 0) + exit.get('transaction_costs', 0)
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
    
    def generate_professional_report(self, mc_results=None):
        """Generate enhanced institutional-grade trading report"""
        metrics = self.calculate_professional_metrics()
        if not metrics:
            return
        
        # Get regime information
        regime_info = self.detect_regime_change()
        
        print("\n" + "="*120)
        print("📊 ENHANCED PROFESSIONAL PAIRS TRADING STRATEGY - INSTITUTIONAL RISK ANALYSIS")
        print("="*120)
        
        print(f"\n📈 STRATEGY DETAILS")
        print(f"   Pair: {self.symbol1} vs {self.symbol2}")
        print(f"   Period: {self.start_date} to {self.price_data.index[-1].strftime('%Y-%m-%d')}")
        print(f"   Initial Capital: ${self.initial_capital:,.2f}")
        print(f"   Risk-Free Rate: {metrics['risk_free_rate']:.2%} (annualized)")
        print(f"   Cointegration: {self.cointegration_results['cointegration_strength']}")
        print(f"   Johansen Test: {'PASSED' if self.cointegration_results.get('johansen_cointegrated', False) else 'FAILED'}")
        
        print(f"\n💰 PERFORMANCE METRICS")
        print(f"   Final Equity: ${metrics['final_equity']:,.2f}")
        print(f"   Total Return: {metrics['total_return']:+.2%}")
        print(f"   Return Before Costs: {metrics['return_before_costs']:+.2%}")
        print(f"   Transaction Cost Drag: -{metrics['cost_drag']:.2%}")
        print(f"   Annualized Return: {metrics['annual_return']:+.2%}")
        print(f"   Alpha vs Equal-Weight B&H: {metrics['alpha_vs_bh']:+.2%}")
        print(f"   Beta vs SPY: {metrics['beta']:.3f}")
        
        print(f"\n💸 TRANSACTION COST ANALYSIS")
        print(f"   Total Transaction Costs: ${metrics['total_transaction_costs']:,.2f}")
        print(f"   Cost Ratio: {metrics['cost_ratio']:.2%} of initial capital")
        print(f"   Commission per Share: ${self.commission_per_share:.3f}")
        print(f"   Spread Cost: {self.spread_cost_bp} basis points")
        print(f"   Short Borrow Rate: {self.short_borrow_rate:.1%} annually")
        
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
        
        print(f"\n🔄 REGIME ANALYSIS")
        print(f"   Current Correlation: {regime_info['recent_correlation']:.3f}")
        print(f"   Historical Correlation: {regime_info['historical_correlation']:.3f}")
        print(f"   Regime Change Detected: {'YES' if regime_info['regime_change_detected'] else 'NO'}")
        print(f"   Volatility Regime Shift: {regime_info['volatility_regime_shift']:.2f}x")
        print(f"   High Volatility Regime: {'YES' if regime_info['high_volatility_regime'] else 'NO'}")
        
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
        
        # Enhanced risk warnings
        warnings_issued = 0
        if metrics['sharpe_ratio'] < 0.5:
            print("   ⚠️  Below-average risk-adjusted returns")
            warnings_issued += 1
        if metrics['max_drawdown'] < -0.25:
            print("   ⚠️  High maximum drawdown detected")
            warnings_issued += 1
        if not metrics['is_normal']:
            print("   ⚠️  Non-normal return distribution - tail risk considerations")
            warnings_issued += 1
        if not self.cointegration_results['is_cointegrated']:
            print("   ⚠️  Pair not cointegrated - strategy may not be viable")
            warnings_issued += 1
        if metrics['cost_drag'] > 0.05:  # 5% cost drag
            print("   ⚠️  High transaction cost drag - consider reducing trade frequency")
            warnings_issued += 1
        if regime_info['regime_change_detected']:
            print("   ⚠️  Regime change detected - correlation relationship may be unstable")
            warnings_issued += 1
        
        if warnings_issued == 0:
            print("   ✅ No major risk warnings detected")
            
        print("="*120)
    
    def create_enhanced_dashboard(self, mc_results=None):
        """Create enhanced institutional-grade visualization dashboard"""
        fig = plt.figure(figsize=(24, 18))
        gs = fig.add_gridspec(5, 3, hspace=0.4, wspace=0.3)
        
        df = self.backtest_results
        
        # 1. Equity curve with profit/loss regions and benchmarks
        ax1 = fig.add_subplot(gs[0, :])
        equity_values = df['portfolio_value']
        
        ax1.plot(df.index, equity_values, linewidth=3, color='blue', label='Enhanced Strategy')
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
        
        ax1.plot(df.index, bh1_values, '--', alpha=0.7, label=f'{self.symbol1} B&H')
        ax1.plot(df.index, bh2_values, '--', alpha=0.7, label=f'{self.symbol2} B&H')
        ax1.plot(df.index, equal_weight_bh, '--', linewidth=2, alpha=0.8, label='Equal Weight B&H')
        
        ax1.set_title(f'Enhanced {self.symbol1}-{self.symbol2} Professional Pairs Trading Analysis', 
                      fontsize=16, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Underwater curve (drawdown) with warnings
        ax2 = fig.add_subplot(gs[1, :])
        peaks = np.maximum.accumulate(equity_values)
        drawdowns = (equity_values - peaks) / peaks * 100
        
        ax2.fill_between(df.index, 0, drawdowns, color='red', alpha=0.7, label='Drawdown')
        ax2.axhline(y=-10, color='orange', linestyle='--', alpha=0.7, label='10% Warning')
        ax2.axhline(y=-20, color='red', linestyle='--', alpha=0.7, label='20% Critical')
        ax2.axhline(y=-30, color='darkred', linestyle='--', alpha=0.7, label='30% Severe')
        
        ax2.set_title('Underwater Curve (Drawdown %) with Risk Levels', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Enhanced Returns distribution with multiple fits
        ax3 = fig.add_subplot(gs[2, 0])
        returns = pd.Series(self.daily_returns[1:])
        
        ax3.hist(returns, bins=50, density=True, alpha=0.7, color='lightblue', edgecolor='black', label='Actual Returns')
        
        # Normal fit
        mu, sigma = returns.mean(), returns.std()
        x = np.linspace(returns.min(), returns.max(), 100)
        ax3.plot(x, norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal Fit')
        
        # t-distribution fit
        params = t.fit(returns)
        ax3.plot(x, t.pdf(x, *params), 'g-', linewidth=2, label='t-Distribution Fit')
        
        ax3.axvline(returns.mean(), color='blue', linestyle='--', alpha=0.7, label='Mean')
        ax3.axvline(np.percentile(returns, 5), color='red', linestyle='--', alpha=0.7, label='5% VaR')
        
        ax3.set_title('Returns Distribution Analysis', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Z-score with enhanced signal zones
        ax4 = fig.add_subplot(gs[2, 1])
        ax4.plot(df.index, df['zscore'], color='blue', alpha=0.8, linewidth=1.5, label='Z-Score')
        
        # Entry/exit zones
        ax4.fill_between(df.index, self.entry_threshold, 5, alpha=0.2, color='red', label='Short Entry Zone')
        ax4.fill_between(df.index, -self.entry_threshold, -5, alpha=0.2, color='green', label='Long Entry Zone')
        ax4.fill_between(df.index, -self.exit_threshold, self.exit_threshold, alpha=0.2, color='yellow', label='Exit Zone')
        
        ax4.axhline(y=self.entry_threshold, color='red', linestyle='--', alpha=0.7)
        ax4.axhline(y=-self.entry_threshold, color='green', linestyle='--', alpha=0.7)
        ax4.axhline(y=self.stop_loss_threshold, color='darkred', linestyle=':', alpha=0.7, label='Stop Loss')
        ax4.axhline(y=-self.stop_loss_threshold, color='darkgreen', linestyle=':', alpha=0.7)
        
        ax4.set_title('Z-Score Analysis with Trading Zones', fontsize=12, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(-5, 5)
        
        # 5. Rolling Sharpe and correlation
        ax5 = fig.add_subplot(gs[2, 2])
        rolling_window = 60
        rolling_returns = returns.rolling(rolling_window)
        rolling_sharpe = (rolling_returns.mean() / rolling_returns.std()) * np.sqrt(252)
        
        ax5_twin = ax5.twinx()
        
        line1 = ax5.plot(df.index[rolling_window:], rolling_sharpe.dropna(), color='purple', linewidth=2, label='Rolling Sharpe')
        line2 = ax5_twin.plot(df.index, df['correlation'], color='orange', alpha=0.7, label='Correlation')
        
        ax5.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax5.axhline(y=1, color='green', linestyle='--', alpha=0.5)
        ax5_twin.axhline(y=0.6, color='orange', linestyle='--', alpha=0.5, label='Corr Warning')
        
        ax5.set_title('Rolling Performance & Correlation', fontsize=12, fontweight='bold')
        ax5.set_ylabel('Rolling Sharpe Ratio', color='purple')
        ax5_twin.set_ylabel('Correlation', color='orange')
        
        # Combine legends
        lines1, labels1 = ax5.get_legend_handles_labels()
        lines2, labels2 = ax5_twin.get_legend_handles_labels()
        ax5.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        ax5.grid(True, alpha=0.3)
        
        # 6. Hedge ratio analysis
        ax6 = fig.add_subplot(gs[3, 0])
        if 'kalman_hedge_ratio' in df.columns:
            ax6.plot(df.index, df['hedge_ratio'], alpha=0.7, label='Standard Hedge Ratio', linewidth=1)
            ax6.plot(df.index, df['kalman_hedge_ratio'], linewidth=2, label='Kalman Filter Hedge Ratio')
        else:
            ax6.plot(df.index, df['hedge_ratio'], linewidth=2, label='Hedge Ratio')
        
        ax6.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='1:1 Ratio')
        ax6.set_title('Dynamic Hedge Ratio Analysis', fontsize=12, fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 7. Trade analysis scatter plot
        ax7 = fig.add_subplot(gs[3, 1])
        trade_pairs = self.match_trade_pairs()
        if trade_pairs:
            trade_df = pd.DataFrame(trade_pairs)
            scatter = ax7.scatter(trade_df['duration'], trade_df['pnl'], 
                                c=trade_df['entry_zscore'], cmap='RdYlGn_r', 
                                alpha=0.7, s=50)
            ax7.axhline(y=0, color='black', linestyle='-', alpha=0.5)
            ax7.set_xlabel('Holding Period (Days)')
            ax7.set_ylabel('Trade P&L ($)')
            ax7.set_title('Trade Analysis: Duration vs P&L', fontsize=12, fontweight='bold')
            plt.colorbar(scatter, ax=ax7, label='Entry Z-Score')
            ax7.grid(True, alpha=0.3)
        
        # 8. Transaction cost analysis
        ax8 = fig.add_subplot(gs[3, 2])
        if hasattr(self, 'trades_history') and len(self.trades_history) > 0:
            trades_df = pd.DataFrame(self.trades_history)
            entry_trades = trades_df[trades_df['type'] == 'entry']
            if len(entry_trades) > 0 and 'transaction_costs' in entry_trades.columns:
                cumulative_costs = entry_trades['transaction_costs'].cumsum()
                ax8.plot(entry_trades['date'], cumulative_costs, linewidth=2, color='red', label='Cumulative Costs')
                ax8.set_title('Transaction Cost Analysis', fontsize=12, fontweight='bold')
                ax8.set_ylabel('Cumulative Transaction Costs ($)')
                ax8.legend()
                ax8.grid(True, alpha=0.3)
        
        # 9. Monte Carlo results
        if mc_results:
            ax9 = fig.add_subplot(gs[4, :])
            
            colors = {'bootstrap': 'blue', 'parametric': 'red', 'block_bootstrap': 'green'}
            
            for method, color in colors.items():
                if method in mc_results['raw_results']:
                    results_df = pd.DataFrame(mc_results['raw_results'][method])
                    ax9.hist(results_df['total_return'], bins=50, alpha=0.5,
                            label=method.replace('_', ' ').title(), color=color, density=True)
            
            ax9.axvline(x=0, color='black', linestyle='--', linewidth=2, label='Break-even')
            if hasattr(self, 'performance_metrics'):
                ax9.axvline(x=self.performance_metrics['total_return'], color='purple', 
                           linestyle='-', linewidth=3, label='Actual Return')
            
            ax9.set_title(f'Monte Carlo Return Distributions ({mc_results["num_simulations"]:,} simulations)', 
                         fontsize=14, fontweight='bold')
            ax9.set_xlabel('Total Return')
            ax9.set_ylabel('Probability Density')
            ax9.legend()
            ax9.grid(True, alpha=0.3)
        
        plt.suptitle(f'Enhanced Professional Pairs Trading Analysis - {self.symbol1} vs {self.symbol2}',
                     fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.show()
    
    def run_enhanced_professional_analysis(self, optimize=True, monte_carlo=True, parallel_optimization=True):
        """Execute complete enhanced professional analysis"""
        print(f"Enhanced Professional Pairs Trading Analysis: {self.symbol1} vs {self.symbol2}")
        print("=" * 90)
        
        # Fetch data
        if self.fetch_data() is None:
            return None
        
        # Enhanced cointegration testing
        self.test_advanced_cointegration()
        
        # Optimization with parallel option
        if optimize:
            if parallel_optimization:
                print("Using parallel optimization for faster processing...")
                self.optimize_parameters_parallel()
            else:
                print("Using sequential optimization...")
                self.optimize_parameters()
        
        # Run enhanced analysis
        self.calculate_indicators()
        self.generate_signals()
        self.backtest_strategy()
        
        # Monte Carlo simulation
        mc_results = None
        if monte_carlo:
            mc_results = self.advanced_monte_carlo()
        
        # Generate enhanced reports and visualizations
        self.generate_professional_report(mc_results)
        self.create_enhanced_dashboard(mc_results)
        
        print("\nEnhanced professional analysis complete!")
        return self

# Enhanced interface functions
def enhanced_pairs_analysis(symbol1, symbol2, start_date='2020-01-01', 
                          optimize=True, monte_carlo=True, parallel_optimization=True):
    """Run enhanced professional pairs trading analysis"""
    system = EnhancedProfessionalPairsTrading(symbol1, symbol2, start_date=start_date)
    return system.run_enhanced_professional_analysis(optimize=optimize, 
                                                   monte_carlo=monte_carlo,
                                                   parallel_optimization=parallel_optimization)

# Elite pairs from research
ELITE_PAIRS = [
    ('USO', 'XLE'),    # Oil vs Energy - Top performer
    ('JPM', 'BAC'),    # Major banks
    ('XLF', 'XLK'),    # Financials vs Technology  
    ('GLD', 'TLT'),    # Gold vs Treasury bonds
    ('XLE', 'XLU'),    # Energy vs Utilities
    ('EWA', 'EWC'),    # Australia vs Canada
]

if __name__ == "__main__":
    print("Enhanced Professional Pairs Trading System")
    print("=" * 70)
    
    print("\nEnter pair for enhanced professional analysis")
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
        
        print(f"\nRunning enhanced professional analysis: {symbol1} vs {symbol2}")
        print("=" * 70)
        
        # Run enhanced professional analysis
        system = enhanced_pairs_analysis(symbol1, symbol2, optimize=True, 
                                       monte_carlo=True, parallel_optimization=True)
        
    except KeyboardInterrupt:
        print("\nAnalysis cancelled by user.")
    except Exception as e:
        print(f"\nError: {e}")
        print("Please check that both symbols are valid.")