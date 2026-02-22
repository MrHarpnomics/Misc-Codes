# fixed_fred_collector.py
import pandas as pd
from fredapi import Fred
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Initialize FRED
fred = Fred(api_key='80c73e2624be00071e9059e17fddccbe')

class FREDDataUniverse:
    """Comprehensive FRED data collector with proper date handling"""
    
    def __init__(self):
        self.fred = fred
        self.data = {}
        
        # Core series we absolutely need
        self.series_map = {
            # === DEBT & FISCAL METRICS ===
            'debt_metrics': {
                'GFDEBTN': 'Total Federal Debt (Nominal)',
                'GFDEGDQ188S': 'Federal Debt to GDP Ratio',
                'FYFSGDA188S': 'Federal Surplus/Deficit to GDP',
                'A091RC1Q027SBEA': 'Federal Interest Payments (Quarterly)',
                'FYOIGDA188S': 'Interest Payments to GDP',
                'FDHBFRBN': 'Fed Holdings of Treasury Debt',
                'HBFIGDQ188S': 'Foreign Holdings % of Debt',
            },
            
            # === INTEREST RATES ===
            'rates': {
                'DFF': 'Fed Funds Rate',
                'DGS2': '2 Year Treasury',
                'DGS5': '5 Year Treasury',
                'DGS10': '10 Year Treasury',
                'DGS30': '30 Year Treasury',
                'T10Y2Y': '10Y-2Y Spread',
                'T10Y3M': '10Y-3M Spread',
            },
            
            # === INFLATION METRICS ===
            'inflation': {
                'CPIAUCSL': 'CPI All Items',
                'CPILFESL': 'Core CPI',
                'PCEPI': 'PCE Price Index',
                'PCEPILFE': 'Core PCE',
                'T10YIE': '10 Year Breakeven Inflation',
                'MICH': 'Michigan Inflation Expectations',
            },
            
            # === MONEY SUPPLY & FED ===
            'money_supply': {
                'M2SL': 'M2 Money Supply',
                'WALCL': 'Fed Balance Sheet',
                'RRPONTSYD': 'Reverse Repo',
                'M2V': 'M2 Velocity',
            },
            
            # === ECONOMIC INDICATORS ===
            'economic': {
                'GDP': 'Nominal GDP',
                'GDPC1': 'Real GDP',
                'UNRATE': 'Unemployment Rate',
                'PAYEMS': 'Nonfarm Payrolls',
                'INDPRO': 'Industrial Production',
            },
            
            # === MARKET/STRESS INDICATORS ===
            'markets': {
                'VIXCLS': 'VIX',
                'BAMLH0A0HYM2': 'High Yield Spread',
                'TEDRATE': 'TED Spread',
                'STLFSI3': 'Financial Stress Index',
                'DCOILWTICO': 'Oil Price (WTI)',
                'DX1': 'Dollar Index',
            },
        }
    
    def collect_all_data(self, start_date='2000-01-01', end_date=None):
        """Collect all series from FRED with proper date handling"""
        
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        all_data = {}
        collected_count = 0
        failed = []
        
        print("="*60)
        print("COLLECTING FRED DATA UNIVERSE")
        print(f"Date Range: {start_date} to {end_date}")
        print("="*60)
        
        for category, series_dict in self.series_map.items():
            print(f"\n📊 {category.upper().replace('_', ' ')}")
            print("-"*40)
            
            for fred_code, description in series_dict.items():
                try:
                    # Get series with explicit end date
                    data = self.fred.get_series(
                        fred_code, 
                        observation_start=start_date,
                        observation_end=end_date
                    )
                    
                    # Remove any future dates
                    data = data[data.index <= pd.Timestamp.now()]
                    
                    # Only include if we have data
                    if len(data) > 0:
                        all_data[description] = data
                        collected_count += 1
                        last_value = data.iloc[-1]
                        last_date = data.index[-1].strftime('%Y-%m-%d')
                        
                        # Show last value for key metrics
                        if not pd.isna(last_value):
                            print(f"  ✓ {description:<40} [{last_date}]: {last_value:.2f}")
                        else:
                            print(f"  ✓ {description:<40} [{last_date}]")
                    else:
                        print(f"  ⚠️ {description} - No data in range")
                        
                except Exception as e:
                    failed.append((description, fred_code))
                    print(f"  ✗ {description}")
        
        # Convert to DataFrame
        self.df = pd.DataFrame(all_data)
        
        # Remove any rows that are all NaN
        self.df = self.df.dropna(how='all')
        
        # Remove future dates if any slipped through
        self.df = self.df[self.df.index <= pd.Timestamp.now()]
        
        # Print summary
        print("\n" + "="*60)
        print("COLLECTION SUMMARY")
        print("="*60)
        print(f"✅ Successfully collected: {collected_count}/{len([i for cat in self.series_map.values() for i in cat])} series")
        print(f"📈 Date range: {self.df.index[0].date()} to {self.df.index[-1].date()}")
        print(f"📊 Total data points: {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")
        
        if failed:
            print(f"\n⚠️ Failed series: {', '.join([f[0] for f in failed[:3]])}")
        
        return self.df
    
    def calculate_key_metrics(self):
        """Calculate the most important derived metrics"""
        
        print("\n" + "="*60)
        print("CALCULATING KEY METRICS")
        print("="*60)
        
        df = self.df.copy()
        
        # Calculate year-over-year changes for monthly series
        for col in df.columns:
            if 'CPI' in col or 'PCE' in col:
                # Inflation metrics - calculate YoY
                yoy_col = col + ' YoY'
                df[yoy_col] = df[col].pct_change(periods=12) * 100
                if df[yoy_col].iloc[-1] > 0:
                    print(f"✓ {yoy_col}: {df[yoy_col].iloc[-1]:.2f}%")
        
        # Real rates
        if '10 Year Treasury' in df.columns and '10 Year Breakeven Inflation' in df.columns:
            df['Real 10Y Rate'] = df['10 Year Treasury'] - df['10 Year Breakeven Inflation']
            latest_real = df['Real 10Y Rate'].dropna().iloc[-1] if len(df['Real 10Y Rate'].dropna()) > 0 else 0
            print(f"✓ Real 10Y Rate: {latest_real:.2f}%")
        
        # M2 Growth
        if 'M2 Money Supply' in df.columns:
            df['M2 YoY Growth'] = df['M2 Money Supply'].pct_change(periods=12) * 100
            latest_m2 = df['M2 YoY Growth'].dropna().iloc[-1] if len(df['M2 YoY Growth'].dropna()) > 0 else 0
            print(f"✓ M2 Growth YoY: {latest_m2:.2f}%")
        
        # Fed Balance Sheet as % of GDP
        if 'Fed Balance Sheet' in df.columns and 'Nominal GDP' in df.columns:
            # Fed balance sheet is in millions, GDP is in billions
            df['Fed BS % of GDP'] = (df['Fed Balance Sheet'] / 1000) / df['Nominal GDP'] * 100
            latest_bs = df['Fed BS % of GDP'].dropna().iloc[-1] if len(df['Fed BS % of GDP'].dropna()) > 0 else 0
            print(f"✓ Fed Balance Sheet % of GDP: {latest_bs:.2f}%")
        
        self.df = df
        return df
    
    def get_current_state(self):
        """Get the current state of key variables"""
        
        print("\n" + "="*60)
        print("🎯 CURRENT STATE - KEY METRICS FOR DEBT ANALYSIS")
        print("="*60)
        
        # Get the most recent valid data for each metric
        current = {}
        
        key_metrics = [
            ('Federal Debt to GDP Ratio', 'DEBT', '%'),
            ('Fed Funds Rate', 'RATES', '%'),
            ('2 Year Treasury', 'RATES', '%'),
            ('10 Year Treasury', 'RATES', '%'),
            ('10Y-2Y Spread', 'CURVE', 'bps'),
            ('Core PCE YoY', 'INFLATION', '%'),
            ('CPI All Items YoY', 'INFLATION', '%'),
            ('Real 10Y Rate', 'REAL', '%'),
            ('Unemployment Rate', 'ECONOMY', '%'),
            ('VIX', 'RISK', 'pts'),
            ('High Yield Spread', 'CREDIT', 'bps'),
            ('M2 YoY Growth', 'MONEY', '%'),
            ('Fed BS % of GDP', 'FED', '%'),
        ]
        
        for metric, category, unit in key_metrics:
            if metric in self.df.columns:
                # Get last valid value
                series = self.df[metric].dropna()
                if len(series) > 0:
                    value = series.iloc[-1]
                    date = series.index[-1]
                    
                    # Format based on unit
                    if unit == 'bps':
                        value = value * 100
                    
                    # Calculate changes
                    month_ago_idx = -22 if len(series) > 22 else 0
                    year_ago_idx = -252 if len(series) > 252 else 0
                    
                    month_change = value - series.iloc[month_ago_idx] if len(series) > 1 else 0
                    year_change = value - series.iloc[year_ago_idx] if len(series) > 1 else 0
                    
                    current[metric] = {
                        'value': value,
                        'date': date,
                        '1m_change': month_change,
                        '1y_change': year_change
                    }
                    
                    # Print formatted
                    print(f"[{category:8}] {metric:.<35} {value:>7.2f}{unit:<4} (1M:{month_change:+6.2f} 1Y:{year_change:+6.2f}) [{date.strftime('%Y-%m-%d')}]")
        
        return current
    
    def save_clean_data(self, filename='fed_data_clean.xlsx'):
        """Save clean, analysis-ready data"""
        
        # Resample to different frequencies
        daily = self.df.resample('D').last()
        weekly = self.df.resample('W').last()
        monthly = self.df.resample('M').last()
        quarterly = self.df.resample('Q').last()
        
        with pd.ExcelWriter(filename) as writer:
            # Most recent 5 years daily
            daily_recent = daily[daily.index >= pd.Timestamp.now() - pd.Timedelta(days=365*5)]
            daily_recent.to_excel(writer, sheet_name='Daily_5Y')
            
            # Full monthly
            monthly.to_excel(writer, sheet_name='Monthly_Full')
            
            # Quarterly for long-term analysis
            quarterly.to_excel(writer, sheet_name='Quarterly')
            
            # Current snapshot
            snapshot = pd.DataFrame([{
                'Metric': k, 
                'Value': v['value'],
                'Date': v['date'],
                '1M Change': v['1m_change'],
                '1Y Change': v['1y_change']
            } for k, v in self.current_state.items()])
            snapshot.to_excel(writer, sheet_name='Current_Snapshot', index=False)
        
        print(f"\n💾 Clean data saved to {filename}")
        return filename

# === RUN THE COLLECTOR ===
if __name__ == "__main__":
    # Initialize collector
    collector = FREDDataUniverse()
    
    # Collect all data (with proper date range)
    df = collector.collect_all_data(start_date='2010-01-01')
    
    # Calculate key metrics
    df = collector.calculate_key_metrics()
    
    # Get current state
    collector.current_state = collector.get_current_state()
    
    # Save clean data
    collector.save_clean_data()
    
    print("\n" + "="*60)
    print("✅ DATA COLLECTION COMPLETE - READY FOR MODELING")
    print("="*60)
    print("\nNext steps:")
    print("1. Build correlation matrix to find relationships")
    print("2. Create debt dynamics model")
    print("3. Run Monte Carlo simulations")