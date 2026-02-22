import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from scipy import stats
import pandas as pd
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

class BacktestVisualizer:
    """
    Advanced backtesting system with real-time visualization.
    Tests trading strategies under various stochastic regimes.
    """
    
    def __init__(self, 
                 initial_price: float = 100,
                 mu: float = 0.1,  # drift
                 sigma: float = 0.4,  # volatility
                 dt: float = 1/252,  # daily timestep
                 n_paths: int = 20,
                 n_steps: int = 300):
        """
        Initialize the backtest visualizer.
        
        Parameters:
        -----------
        initial_price : float
            Starting price
        mu : float
            Drift parameter (annual return)
        sigma : float
            Volatility parameter (annual std dev)
        dt : float
            Time step (1/252 for daily)
        n_paths : int
            Number of simulation paths
        n_steps : int
            Number of time steps
        """
        self.S0 = initial_price
        self.mu = mu
        self.sigma = sigma
        self.dt = dt
        self.n_paths = n_paths
        self.n_steps = n_steps
        
        # Storage for results
        self.paths = None
        self.returns = None
        self.strategy_returns = None
        
    def generate_gbm_paths(self, regime: str = 'normal') -> np.ndarray:
        """
        Generate geometric Brownian motion paths with different regimes.
        
        Parameters:
        -----------
        regime : str
            'normal', 'trending', 'mean_reverting', 'high_vol', 'crash'
        """
        np.random.seed(42)
        
        # Adjust parameters based on regime
        if regime == 'trending':
            mu_adj, sigma_adj = self.mu * 1.5, self.sigma * 0.8
        elif regime == 'mean_reverting':
            mu_adj, sigma_adj = 0.0, self.sigma * 1.2
        elif regime == 'high_vol':
            mu_adj, sigma_adj = self.mu, self.sigma * 2.0
        elif regime == 'crash':
            mu_adj, sigma_adj = -self.mu * 2, self.sigma * 1.5
        else:  # normal
            mu_adj, sigma_adj = self.mu, self.sigma
        
        # Generate random walks
        dW = np.random.normal(0, np.sqrt(self.dt), 
                             (self.n_paths, self.n_steps))
        
        # Initialize paths array
        paths = np.zeros((self.n_paths, self.n_steps + 1))
        paths[:, 0] = self.S0
        
        # Generate GBM paths
        for t in range(self.n_steps):
            paths[:, t + 1] = paths[:, t] * np.exp(
                (mu_adj - 0.5 * sigma_adj**2) * self.dt + 
                sigma_adj * dW[:, t]
            )
        
        # Add mean reversion for mean-reverting regime
        if regime == 'mean_reverting':
            kappa = 0.5  # mean reversion speed
            for t in range(1, self.n_steps + 1):
                paths[:, t] += kappa * (self.S0 - paths[:, t]) * self.dt
        
        self.paths = paths
        self.returns = np.diff(np.log(paths), axis=1)
        
        return paths
    
    def apply_strategy(self, 
                       strategy_type: str = 'momentum',
                       threshold: float = 0.02) -> np.ndarray:
        """
        Apply a trading strategy and calculate returns.
        
        Parameters:
        -----------
        strategy_type : str
            'momentum', 'mean_reversion', 'breakout', 'volatility'
        threshold : float
            Strategy parameter
        """
        if self.paths is None:
            raise ValueError("Generate paths first using generate_gbm_paths()")
        
        n_paths, n_steps = self.returns.shape
        positions = np.zeros((n_paths, n_steps))
        
        for i in range(n_paths):
            for t in range(5, n_steps):  # Start after lookback period
                if strategy_type == 'momentum':
                    # Go long if recent returns positive
                    recent_return = np.mean(self.returns[i, t-5:t])
                    positions[i, t] = 1 if recent_return > threshold else -1
                    
                elif strategy_type == 'mean_reversion':
                    # Go long if price below mean
                    recent_prices = self.paths[i, t-5:t+1]
                    z_score = (self.paths[i, t] - np.mean(recent_prices)) / np.std(recent_prices)
                    positions[i, t] = -np.sign(z_score) if abs(z_score) > threshold else 0
                    
                elif strategy_type == 'breakout':
                    # Go long on upside breakout
                    recent_high = np.max(self.paths[i, t-20:t])
                    recent_low = np.min(self.paths[i, t-20:t])
                    if self.paths[i, t] > recent_high * (1 + threshold):
                        positions[i, t] = 1
                    elif self.paths[i, t] < recent_low * (1 - threshold):
                        positions[i, t] = -1
                    else:
                        positions[i, t] = 0
                        
                elif strategy_type == 'volatility':
                    # Trade based on volatility regime
                    recent_vol = np.std(self.returns[i, t-20:t]) * np.sqrt(252)
                    positions[i, t] = -1 if recent_vol > self.sigma * 1.5 else 1
        
        # Calculate strategy returns
        self.strategy_returns = positions * self.returns
        
        return self.strategy_returns
    
    def calculate_metrics(self) -> Dict[str, float]:
        """Calculate performance metrics."""
        if self.strategy_returns is None:
            raise ValueError("Apply strategy first using apply_strategy()")
        
        total_returns = np.sum(self.strategy_returns, axis=1)
        
        metrics = {
            'mean_return': np.mean(total_returns),
            'median_return': np.median(total_returns),
            'std_return': np.std(total_returns),
            'sharpe_ratio': np.mean(total_returns) / (np.std(total_returns) + 1e-6) * np.sqrt(252),
            'max_return': np.max(total_returns),
            'min_return': np.min(total_returns),
            'win_rate': np.mean(total_returns > 0),
            'skewness': stats.skew(total_returns),
            'kurtosis': stats.kurtosis(total_returns)
        }
        
        return metrics
    
    def create_animation(self, 
                        regime: str = 'normal',
                        strategy: str = 'momentum',
                        save_path: Optional[str] = None):
        """
        Create animated visualization of the backtest.
        
        Parameters:
        -----------
        regime : str
            Market regime to test
        strategy : str
            Trading strategy to apply
        save_path : str, optional
            Path to save animation (e.g., 'backtest.mp4' or 'backtest.gif')
        """
        # Generate paths and apply strategy
        self.generate_gbm_paths(regime=regime)
        self.apply_strategy(strategy_type=strategy)
        metrics = self.calculate_metrics()
        
        # Setup figure
        fig = plt.figure(figsize=(14, 8))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, :])  # Price paths
        ax2 = fig.add_subplot(gs[1, 0])   # Distribution
        ax3 = fig.add_subplot(gs[1, 1])   # Cumulative returns
        
        fig.patch.set_facecolor('#1a1a1a')
        for ax in [ax1, ax2, ax3]:
            ax.set_facecolor('#2d2d2d')
            ax.tick_params(colors='white', labelsize=8)
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.spines['right'].set_color('white')
        
        # Initialize plots
        lines = []
        for i in range(self.n_paths):
            alpha = 0.3 if i > 0 else 1.0
            width = 2 if i == 0 else 0.5
            color = 'cyan' if i % 3 == 0 else 'yellow' if i % 3 == 1 else 'magenta'
            line, = ax1.plot([], [], color=color, alpha=alpha, linewidth=width)
            lines.append(line)
        
        mean_line, = ax1.plot([], [], 'r-', linewidth=2, label='Mean', alpha=0.8)
        
        # Initialize histogram
        returns_data = []
        hist_patches = None
        
        # Initialize cumulative returns
        cum_line, = ax3.plot([], [], 'cyan', linewidth=2)
        
        # Text for metrics
        text = ax2.text(0.02, 0.98, '', transform=ax2.transAxes,
                       fontsize=9, verticalalignment='top',
                       color='white', family='monospace')
        
        def init():
            ax1.set_xlim(0, self.n_steps)
            ax1.set_ylim(self.S0 * 0.5, self.S0 * 1.5)
            ax1.set_xlabel('Time', color='white', fontsize=10)
            ax1.set_ylabel('Price', color='white', fontsize=10)
            ax1.set_title(f'Geometric Brownian Motion - {regime.upper()} Regime | μ={self.mu}, σ={self.sigma}',
                         color='white', fontsize=12, pad=10)
            ax1.grid(True, alpha=0.2, color='white')
            ax1.legend(loc='upper left', fontsize=8, framealpha=0.3)
            
            ax2.set_xlim(-0.5, 0.5)
            ax2.set_ylim(0, self.n_paths * 0.4)
            ax2.set_xlabel('Value', color='white', fontsize=10)
            ax2.set_ylabel('Frequency', color='white', fontsize=10)
            ax2.set_title(f'Distribution at t=', color='white', fontsize=10)
            ax2.grid(True, alpha=0.2, color='white')
            
            ax3.set_xlim(0, self.n_steps)
            ax3.set_ylim(-0.5, 0.5)
            ax3.set_xlabel('Time', color='white', fontsize=10)
            ax3.set_ylabel('Cumulative Return', color='white', fontsize=10)
            ax3.set_title(f'Strategy Performance: {strategy.upper()}', 
                         color='white', fontsize=10)
            ax3.grid(True, alpha=0.2, color='white')
            ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=1)
            
            return lines + [mean_line, cum_line, text]
        
        def animate(frame):
            nonlocal hist_patches
            
            # Update price paths
            for i, line in enumerate(lines):
                line.set_data(range(frame + 1), self.paths[i, :frame + 1])
            
            # Update mean line
            mean_prices = np.mean(self.paths[:, :frame + 1], axis=0)
            mean_line.set_data(range(frame + 1), mean_prices)
            
            # Update histogram
            if frame > 0:
                current_returns = self.returns[:, frame - 1]
                
                ax2.clear()
                ax2.set_facecolor('#2d2d2d')
                ax2.tick_params(colors='white', labelsize=8)
                
                n, bins, patches = ax2.hist(current_returns, bins=15, 
                                           color='cyan', alpha=0.7, 
                                           edgecolor='white', linewidth=0.5)
                
                # Add mean line
                mean_ret = np.mean(current_returns)
                ax2.axvline(x=mean_ret, color='red', linestyle='--', 
                           linewidth=2, label=f'Mean: {mean_ret:.4f}')
                
                ax2.set_xlabel('Value', color='white', fontsize=10)
                ax2.set_ylabel('Frequency', color='white', fontsize=10)
                ax2.set_title(f'Distribution at t={frame}', 
                            color='white', fontsize=10)
                ax2.grid(True, alpha=0.2, color='white')
                ax2.legend(fontsize=8, framealpha=0.3)
                
                for spine in ax2.spines.values():
                    spine.set_color('white')
            
            # Update cumulative returns
            if frame > 0:
                cum_returns = np.cumsum(np.mean(self.strategy_returns[:, :frame], axis=0))
                cum_line.set_data(range(1, frame + 1), cum_returns)
            
            # Update metrics text
            if frame == self.n_steps:
                metrics_text = (
                    f"FINAL METRICS:\n"
                    f"Mean Return: {metrics['mean_return']:.4f}\n"
                    f"Std Dev: {metrics['std_return']:.4f}\n"
                    f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}\n"
                    f"Win Rate: {metrics['win_rate']*100:.1f}%\n"
                    f"Skewness: {metrics['skewness']:.2f}\n"
                    f"Kurtosis: {metrics['kurtosis']:.2f}"
                )
                text.set_text(metrics_text)
            
            return lines + [mean_line, cum_line, text]
        
        # Create animation
        anim = animation.FuncAnimation(
            fig, animate, init_func=init,
            frames=self.n_steps + 1, interval=50,
            blit=False, repeat=True
        )
        
        # Save if path provided
        if save_path:
            if save_path.endswith('.gif'):
                anim.save(save_path, writer='pillow', fps=20, dpi=100)
                print(f"Animation saved to {save_path}")
            elif save_path.endswith('.mp4'):
                anim.save(save_path, writer='ffmpeg', fps=20, dpi=100)
                print(f"Animation saved to {save_path}")
        
        plt.tight_layout()
        return fig, anim


def main():
    """Example usage of the BacktestVisualizer."""
    
    # Test different regimes and strategies
    regimes = ['normal', 'trending', 'high_vol', 'crash']
    strategies = ['momentum', 'mean_reversion', 'breakout']
    
    # Create visualizer
    visualizer = BacktestVisualizer(
        initial_price=100,
        mu=0.1,
        sigma=0.4,
        n_paths=30,
        n_steps=300
    )
    
    print("Creating backtest animation...")
    print("Testing: NORMAL regime with MOMENTUM strategy")
    
    # Create and show animation
    fig, anim = visualizer.create_animation(
        regime='normal',
        strategy='momentum',
        save_path='/mnt/user-data/outputs/backtest_animation.gif'
    )
    
    plt.show()
    
    # Print metrics
    metrics = visualizer.calculate_metrics()
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    for key, value in metrics.items():
        print(f"{key:20s}: {value:10.4f}")
    print("="*50)


if __name__ == "__main__":
    main()
