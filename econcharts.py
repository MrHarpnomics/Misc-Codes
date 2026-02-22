# economic_charts.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class EconomicChartGenerator:
    """
    Simple chart generator for bulletproof economic data
    Creates clear, informative visualizations
    """
    
    def __init__(self, data_file='bulletproof_economic_data.xlsx'):
        self.data_file = data_file
        self.daily_data = None
        self.monthly_data = None
        self.quarterly_data = None
        
        # Set up clean chart style
        plt.style.use('default')
        sns.set_palette("husl")
        
    def load_data(self):
        """Load data from bulletproof Excel file"""
        
        print("="*60)
        print("LOADING ECONOMIC DATA FOR VISUALIZATION")
        print("="*60)
        
        try:
            # Load all sheets
            sheets = pd.read_excel(self.data_file, sheet_name=None, index_col=0)
            
            # Get each frequency
            if 'Daily_Data' in sheets:
                self.daily_data = sheets['Daily_Data']
                self.daily_data.index = pd.to_datetime(self.daily_data.index)
                print(f"✓ Daily data: {self.daily_data.shape[0]} days × {self.daily_data.shape[1]} series")
            
            if 'Monthly_Data' in sheets:
                self.monthly_data = sheets['Monthly_Data']
                self.monthly_data.index = pd.to_datetime(self.monthly_data.index)
                print(f"✓ Monthly data: {self.monthly_data.shape[0]} months × {self.monthly_data.shape[1]} series")
            
            if 'Quarterly_Data' in sheets:
                self.quarterly_data = sheets['Quarterly_Data']
                self.quarterly_data.index = pd.to_datetime(self.quarterly_data.index)
                print(f"✓ Quarterly data: {self.quarterly_data.shape[0]} quarters × {self.quarterly_data.shape[1]} series")
            
            return True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def create_interest_rates_chart(self):
        """Chart showing the yield curve and Fed policy"""
        
        if self.daily_data is None:
            return
        
        print("\nCreating Interest Rates Chart...")
        
        # Get interest rate columns
        rate_cols = [col for col in self.daily_data.columns if 
                    any(term in col for term in ['Treasury', 'Federal Funds', 'Mortgage'])]
        
        if not rate_cols:
            print("No interest rate data found")
            return
        
        # Create chart
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Top panel: Treasury yield curve over time
        treasury_cols = [col for col in rate_cols if 'Treasury' in col and 'Real' not in col]
        recent_data = self.daily_data[treasury_cols].last('3Y')  # Last 3 years
        
        for col in treasury_cols[:5]:  # Limit to 5 series for clarity
            if col in recent_data.columns:
                clean_series = recent_data[col].dropna()
                if len(clean_series) > 10:
                    ax1.plot(clean_series.index, clean_series.values, 
                            label=col.replace(' Treasury', ''), linewidth=2)
        
        ax1.set_title('Treasury Yield Curve - Last 3 Years', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Yield (%)')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Bottom panel: Yield spreads
        spread_cols = [col for col in self.daily_data.columns if 'Spread' in col]
        recent_spreads = self.daily_data[spread_cols].last('3Y')
        
        for col in spread_cols:
            if col in recent_spreads.columns:
                clean_series = recent_spreads[col].dropna()
                if len(clean_series) > 10:
                    ax2.plot(clean_series.index, clean_series.values, 
                            label=col, linewidth=2)
        
        ax2.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Inversion Line')
        ax2.set_title('Yield Spreads - Recession Indicators', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Spread (bps)')
        ax2.set_xlabel('Date')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('interest_rates_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: interest_rates_analysis.png")
    
    def create_inflation_trends_chart(self):
        """Chart showing inflation metrics and trends"""
        
        if self.monthly_data is None:
            return
        
        print("\nCreating Inflation Trends Chart...")
        
        # Get inflation columns
        inflation_cols = [col for col in self.monthly_data.columns if 
                         any(term in col.lower() for term in ['cpi', 'pce', 'inflation', 'yoy'])]
        
        if not inflation_cols:
            print("No inflation data found")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Top panel: Inflation levels
        level_cols = [col for col in inflation_cols if 'YoY %' in col]
        recent_data = self.monthly_data[level_cols].last('5Y')  # Last 5 years
        
        for col in level_cols:
            if col in recent_data.columns:
                clean_series = recent_data[col].dropna()
                if len(clean_series) > 5:
                    ax1.plot(clean_series.index, clean_series.values, 
                            label=col.replace(' YoY %', ''), linewidth=2, marker='o', markersize=3)
        
        # Add Fed target line
        ax1.axhline(y=2.0, color='red', linestyle='--', alpha=0.7, label='Fed Target (2%)')
        
        ax1.set_title('Inflation Rates - Year-over-Year Change', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Inflation Rate (%)')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Bottom panel: Price indices (levels)
        level_series = [col for col in inflation_cols if 'YoY %' not in col]
        
        for col in level_series[:3]:  # Limit to 3 for clarity
            if col in self.monthly_data.columns:
                clean_series = self.monthly_data[col].dropna().last('10Y')
                if len(clean_series) > 10:
                    # Normalize to 100 at start for comparison
                    normalized = (clean_series / clean_series.iloc[0]) * 100
                    ax2.plot(normalized.index, normalized.values, 
                            label=col, linewidth=2)
        
        ax2.set_title('Price Indices - Normalized to 100 (10 Years)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Index (Base = 100)')
        ax2.set_xlabel('Date')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('inflation_trends.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: inflation_trends.png")
    
    def create_labor_market_chart(self):
        """Chart showing employment and labor market conditions"""
        
        if self.monthly_data is None:
            return
        
        print("\nCreating Labor Market Chart...")
        
        # Get labor market columns
        labor_cols = [col for col in self.monthly_data.columns if 
                     any(term in col.lower() for term in ['unemployment', 'payroll', 'labor', 'employment'])]
        
        if not labor_cols:
            print("No labor market data found")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Top panel: Unemployment rate
        if 'Unemployment Rate' in self.monthly_data.columns:
            unemployment = self.monthly_data['Unemployment Rate'].dropna().last('10Y')
            ax1.plot(unemployment.index, unemployment.values, 
                    color='red', linewidth=3, label='Unemployment Rate')
            ax1.fill_between(unemployment.index, unemployment.values, alpha=0.3, color='red')
            
            # Add recession shading (simple approximation)
            high_unemployment = unemployment > unemployment.quantile(0.75)
            for i, is_high in enumerate(high_unemployment):
                if is_high:
                    ax1.axvspan(unemployment.index[i], unemployment.index[min(i+1, len(unemployment)-1)], 
                               alpha=0.2, color='gray')
        
        ax1.set_title('Unemployment Rate - 10 Years', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Unemployment Rate (%)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bottom panel: Employment growth
        if 'Nonfarm Payrolls' in self.monthly_data.columns:
            payrolls = self.monthly_data['Nonfarm Payrolls'].dropna()
            # Calculate monthly change (thousands)
            payroll_change = payrolls.diff().last('3Y')
            
            # Color bars based on positive/negative
            colors = ['green' if x > 0 else 'red' for x in payroll_change.values]
            ax2.bar(payroll_change.index, payroll_change.values, color=colors, alpha=0.7)
            ax2.axhline(y=0, color='black', linewidth=1)
            
            ax2.set_title('Monthly Job Growth - Last 3 Years', fontsize=14, fontweight='bold')
            ax2.set_ylabel('Jobs Added (Thousands)')
            ax2.set_xlabel('Date')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('labor_market_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: labor_market_analysis.png")
    
    def create_economic_growth_chart(self):
        """Chart showing GDP and economic growth"""
        
        if self.quarterly_data is None:
            return
        
        print("\nCreating Economic Growth Chart...")
        
        # Get GDP columns
        gdp_cols = [col for col in self.quarterly_data.columns if 'GDP' in col]
        
        if not gdp_cols:
            print("No GDP data found")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Top panel: GDP levels
        if 'Real GDP' in self.quarterly_data.columns:
            real_gdp = self.quarterly_data['Real GDP'].dropna().last('15Y')
            ax1.plot(real_gdp.index, real_gdp.values, 
                    color='blue', linewidth=3, label='Real GDP')
            ax1.fill_between(real_gdp.index, real_gdp.values, alpha=0.3, color='blue')
        
        if 'Nominal GDP' in self.quarterly_data.columns:
            nominal_gdp = self.quarterly_data['Nominal GDP'].dropna().last('15Y')
            ax1.plot(nominal_gdp.index, nominal_gdp.values, 
                    color='orange', linewidth=2, linestyle='--', label='Nominal GDP')
        
        ax1.set_title('GDP Levels - 15 Years', fontsize=14, fontweight='bold')
        ax1.set_ylabel('GDP (Billions $)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bottom panel: GDP growth rate
        if 'Real GDP Growth Rate' in self.quarterly_data.columns:
            growth_rate = self.quarterly_data['Real GDP Growth Rate'].dropna().last('15Y')
            
            # Color bars based on positive/negative growth
            colors = ['green' if x > 0 else 'red' for x in growth_rate.values]
            ax2.bar(growth_rate.index, growth_rate.values, color=colors, alpha=0.7)
            ax2.axhline(y=0, color='black', linewidth=1)
            ax2.axhline(y=2.0, color='blue', linestyle='--', alpha=0.7, label='Trend Growth (~2%)')
            
            ax2.set_title('Real GDP Growth Rate - Quarterly', fontsize=14, fontweight='bold')
            ax2.set_ylabel('Growth Rate (%)')
            ax2.set_xlabel('Date')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('economic_growth_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: economic_growth_analysis.png")
    
    def create_financial_stress_chart(self):
        """Chart showing market stress and financial conditions"""
        
        if self.daily_data is None:
            return
        
        print("\nCreating Financial Stress Chart...")
        
        # Get stress indicators
        stress_cols = [col for col in self.daily_data.columns if 
                      any(term in col for term in ['VIX', 'Spread', 'Credit'])]
        
        if not stress_cols:
            print("No financial stress data found")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Top panel: VIX (Fear Index)
        if 'VIX' in self.daily_data.columns:
            vix = self.daily_data['VIX'].dropna().last('5Y')
            ax1.plot(vix.index, vix.values, color='purple', linewidth=2, label='VIX')
            
            # Add stress level shading
            ax1.fill_between(vix.index, vix.values, 30, where=(vix.values > 30), 
                           alpha=0.3, color='red', label='High Stress (>30)')
            ax1.fill_between(vix.index, vix.values, 20, where=(vix.values < 20), 
                           alpha=0.3, color='green', label='Low Stress (<20)')
            
            ax1.axhline(y=20, color='green', linestyle='--', alpha=0.7)
            ax1.axhline(y=30, color='red', linestyle='--', alpha=0.7)
        
        ax1.set_title('Market Fear Index (VIX) - 5 Years', fontsize=14, fontweight='bold')
        ax1.set_ylabel('VIX Level')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bottom panel: Credit spreads
        spread_cols = [col for col in stress_cols if 'Spread' in col and 'Yield' not in col]
        recent_spreads = self.daily_data[spread_cols].last('3Y')
        
        for col in spread_cols:
            if col in recent_spreads.columns:
                clean_series = recent_spreads[col].dropna()
                if len(clean_series) > 10:
                    ax2.plot(clean_series.index, clean_series.values, 
                            label=col, linewidth=2)
        
        ax2.set_title('Credit Spreads - Risk Indicators', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Spread (bps)')
        ax2.set_xlabel('Date')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('financial_stress_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: financial_stress_analysis.png")
    
    def create_correlation_matrix(self):
        """Create correlation matrix for key economic variables"""
        
        print("\nCreating Correlation Matrix...")
        
        # Combine key variables from all frequencies
        key_variables = {}
        
        # From monthly data
        if self.monthly_data is not None:
            monthly_key = ['Unemployment Rate', 'CPI All Items YoY %', 'Core CPI YoY %']
            for var in monthly_key:
                if var in self.monthly_data.columns:
                    key_variables[var] = self.monthly_data[var].resample('M').last()
        
        # From daily data (resample to monthly)
        if self.daily_data is not None:
            daily_key = ['Federal Funds Rate', '10 Year Treasury', '2 Year Treasury', 'VIX']
            for var in daily_key:
                if var in self.daily_data.columns:
                    key_variables[var] = self.daily_data[var].resample('M').last()
        
        # From quarterly data (resample to monthly)
        if self.quarterly_data is not None:
            quarterly_key = ['Real GDP Growth Rate', 'Federal Debt to GDP']
            for var in quarterly_key:
                if var in self.quarterly_data.columns:
                    key_variables[var] = self.quarterly_data[var].resample('M').ffill()
        
        if len(key_variables) < 3:
            print("Insufficient variables for correlation matrix")
            return
        
        # Create combined dataframe
        combined_df = pd.DataFrame(key_variables)
        combined_df = combined_df.dropna()
        
        # Calculate correlation
        correlation_matrix = combined_df.corr()
        
        # Create heatmap
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(correlation_matrix))  # Mask upper triangle
        
        sns.heatmap(correlation_matrix, 
                   annot=True, 
                   cmap='RdBu_r', 
                   center=0,
                   square=True,
                   fmt='.3f',
                   cbar_kws={'shrink': 0.8},
                   mask=mask)
        
        plt.title('Economic Variables Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: correlation_matrix.png")
    
    def create_all_charts(self):
        """Generate all economic charts"""
        
        print("="*60)
        print("GENERATING COMPREHENSIVE ECONOMIC CHARTS")
        print("="*60)
        
        if not self.load_data():
            print("Failed to load data. Exiting.")
            return
        
        # Generate all chart types
        self.create_interest_rates_chart()
        self.create_inflation_trends_chart()
        self.create_labor_market_chart()
        self.create_economic_growth_chart()
        self.create_financial_stress_chart()
        self.create_correlation_matrix()
        
        print("\n" + "="*60)
        print("CHART GENERATION COMPLETE")
        print("="*60)
        print("Generated files:")
        print("✓ interest_rates_analysis.png")
        print("✓ inflation_trends.png") 
        print("✓ labor_market_analysis.png")
        print("✓ economic_growth_analysis.png")
        print("✓ financial_stress_analysis.png")
        print("✓ correlation_matrix.png")
        print("\nAll charts saved in current directory.")
        print("Review these visualizations before proceeding with modeling.")

# Main execution
if __name__ == "__main__":
    
    # Create chart generator
    chart_generator = EconomicChartGenerator()
    
    # Generate all charts
    chart_generator.create_all_charts()