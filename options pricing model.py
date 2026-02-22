import numpy as np
from scipy.stats import norm
import yfinance as yf

def black_scholes(S, K, T, r, sigma, option_type='call'):
    """
    Calculate Black-Scholes option price
    
    S: Current stock price
    K: Strike price
    T: Time to expiration (in years)
    r: Risk-free rate (as decimal, e.g., 0.05 for 5%)
    sigma: Volatility (as decimal, e.g., 0.25 for 25%)
    option_type: 'call' or 'put'
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:  # put
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    
    return price

def get_option_fair_value(ticker, strike, expiration_date, option_type='call', risk_free_rate=0.045):
    """
    Get fair value for any option
    
    ticker: Stock symbol (e.g., 'AAPL')
    strike: Strike price
    expiration_date: 'YYYY-MM-DD'
    option_type: 'call' or 'put'
    risk_free_rate: Current risk-free rate (default ~4.5% for 2024)
    """
    # Get current stock price
    stock = yf.Ticker(ticker)
    S = stock.history(period='1d')['Close'].iloc[-1]
    
    # Calculate time to expiration
    from datetime import datetime
    exp = datetime.strptime(expiration_date, '%Y-%m-%d')
    today = datetime.now()
    T = (exp - today).days / 365.25
    
    # Get historical volatility (30-day)
    hist = stock.history(period='1mo')
    returns = np.log(hist['Close'] / hist['Close'].shift(1))
    sigma = returns.std() * np.sqrt(252)  # Annualized volatility
    
    # Calculate fair value
    fair_value = black_scholes(S, strike, T, risk_free_rate, sigma, option_type)
    
    return {
        'fair_value': round(fair_value, 2),
        'current_price': round(S, 2),
        'implied_vol': round(sigma * 100, 2),
        'time_to_exp': round(T, 3)
    }

# Example usage:
result = get_option_fair_value('AAPL', 180, '2025-12-26', 'call')
print(f"Fair Value: ${result['fair_value']}")
print(f"Current Stock: ${result['current_price']}")
print(f"IV: {result['implied_vol']}%")