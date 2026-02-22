# ultimate_hybrid_economic_collector.py
import pandas as pd
from fredapi import Fred
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Initialize FRED
fred = Fred(api_key='80c73e2624be00071e9059e17fddccbe')

class UltimateHybridEconomicCollector:
    """
    ULTIMATE HYBRID: Maximum data collection + Zero defects + Beautiful display
    Combines comprehensive data with bulletproof validation
    """
    
    def __init__(self):
        self.fred = fred
        self.data = {}
        
        # COMPREHENSIVE ECONOMIC DATA UNIVERSE - EXPANDED!
        self.economic_series = {
            
            # === CORE MACROECONOMIC INDICATORS ===
            'macro_core': {
                'GDP': 'Nominal GDP (Billions)',
                'GDPC1': 'Real GDP (Billions, 2017 $)',
                'GDPPOT': 'Potential Real GDP',
                'GDPDEF': 'GDP Deflator',
                'NYGDPMKTPCDWLD': 'World GDP per Capita',
                'A191RL1Q225SBEA': 'Real GDP Growth Rate (QoQ Annualized)',
                'FYFSGDA188S': 'Federal Surplus/Deficit as % of GDP',
                'NFCI': 'Chicago Fed National Financial Conditions Index',
                'INDPRO': 'Industrial Production Index',
                'PAYEMS': 'Total Nonfarm Payrolls',
                'CPILFESL': 'Core CPI (Ex Food & Energy)',
            },
            
            # === INFLATION ECOSYSTEM ===
            'inflation': {
                'CPIAUCSL': 'Consumer Price Index',
                'CPILFESL': 'Core CPI (Ex Food & Energy)',
                'PCEPI': 'PCE Price Index',
                'PCEPILFE': 'Core PCE Price Index',
                'GDPDEF': 'GDP Deflator',
                'CUSR0000SEEB': 'Gasoline CPI',
                'T5YIE': '5-Year Breakeven Inflation Rate',
                'T10YIE': '10-Year Breakeven Inflation Rate',
                'T5YIFR': '5-Year, 5-Year Forward Inflation Rate',
                'MICH': 'University of Michigan Inflation Expectations',
                'DFEDTARU': 'Federal Funds Upper Target Rate',
                'DFEDTARL': 'Federal Funds Lower Target Rate',
            },
            
            # === COMPLETE YIELD CURVE & RATES ===
            'interest_rates': {
                'DFF': 'Federal Funds Effective Rate',
                'DGS1MO': '1-Month Treasury Rate',
                'DGS3MO': '3-Month Treasury Rate',
                'DGS6MO': '6-Month Treasury Rate',
                'DGS1': '1-Year Treasury Rate',
                'DGS2': '2-Year Treasury Rate',
                'DGS3': '3-Year Treasury Rate',
                'DGS5': '5-Year Treasury Rate',
                'DGS7': '7-Year Treasury Rate',
                'DGS10': '10-Year Treasury Rate',
                'DGS20': '20-Year Treasury Rate',
                'DGS30': '30-Year Treasury Rate',
                'TB3MS': '3-Month Treasury Bill Rate',
                'TB6MS': '6-Month Treasury Bill Rate',
                'GS1': '1-Year Treasury (Monthly)',
                'GS10': '10-Year Treasury (Monthly)',
                'AAA': 'Moody\'s AAA Corporate Bond Rate',
                'BAA': 'Moody\'s BAA Corporate Bond Rate',
                'MORTGAGE30US': '30-Year Fixed Rate Mortgage Average',
                'MORTGAGE15US': '15-Year Fixed Rate Mortgage Average',
            },
            
            # === LABOR MARKET UNIVERSE ===
            'labor': {
                'UNRATE': 'Unemployment Rate',
                'CIVPART': 'Labor Force Participation Rate',
                'EMRATIO': 'Employment-Population Ratio',
                'UEMPMED': 'Median Duration of Unemployment',
                'UNEMPLOY': 'Unemployed (Thousands)',
                'AWHMAN': 'Average Weekly Hours Manufacturing',
                'AHETPI': 'Average Hourly Earnings Total Private',
                'COMPRNFB': 'Nonfarm Business Sector Real Compensation',
                'MEHOINUSA672N': 'Real Median Household Income',
                'U6RATE': 'Total Unemployed Plus Marginally Attached',
                'JTSJOL': 'Job Openings: Total Nonfarm',
                'JTSQUL': 'Quits: Total Nonfarm',
                'JTSLOL': 'Layoffs and Discharges: Total Nonfarm',
            },
            
            # === MONETARY POLICY & MONEY SUPPLY ===
            'monetary': {
                'M1SL': 'M1 Money Supply',
                'M2SL': 'M2 Money Supply',
                'BOGMBASE': 'Monetary Base',
                'WALCL': 'Federal Reserve Total Assets',
                'WSHOMCB': 'Federal Reserve MBS Holdings',
                'RESPPLLOPNWW': 'Overnight Reverse Repurchase Agreements',
                'TOTRESNS': 'Total Reserve Balances',
                'M1V': 'Velocity of M1 Money Stock',
                'M2V': 'Velocity of M2 Money Stock',
                'MULT': 'Money Multiplier',
                'EXCSRESNS': 'Excess Reserves of Depository Institutions',
                'REQRESNS': 'Required Reserves of Depository Institutions',
            },
            
            # === GOVERNMENT DEBT & FISCAL ===
            'fiscal_debt': {
                'GFDEBTN': 'Federal Debt: Total Public Debt',
                'GFDEGDQ188S': 'Federal Debt to GDP Ratio',
                'FYGFD': 'Federal Government Total Revenue',
                'FYFSD': 'Federal Government Total Expenditures',
                'A091RC1Q027SBEA': 'Federal Net Interest Payments',
                'FYOIGDA188S': 'Federal Interest Payments to GDP',
                'FDHBFRBN': 'Federal Debt Held by Fed Reserve Banks',
                'FDHBPIN': 'Federal Debt Held by Private Investors',
                'FDHBFIN': 'Federal Debt Held by Foreign and International',
                'W006RC1Q027SBEA': 'State and Local Government Current Receipts',
                'SLEXPND': 'State and Local Government Current Expenditures',
            },
            
            # === CREDIT & BANKING SYSTEM ===
            'credit_banking': {
                'BUSLOANS': 'Commercial and Industrial Loans',
                'REALLN': 'Real Estate Loans at All Commercial Banks',
                'TOTLL': 'Total Consumer Credit Outstanding',
                'REVOLSL': 'Revolving Consumer Credit',
                'NONREVSL': 'Non-revolving Consumer Credit',
                'DRTSCILM': 'Delinquency Rate on Credit Card Loans',
                'DRCCLACBS': 'Charge-Off Rate on Credit Card Loans',
                'DRTSSP': 'Delinquency Rate on Single-Family Mortgages',
                'TDSP': 'Household Debt Service Payments to Disposable Income',
                'HDTGPDUSQ163N': 'Household Debt to GDP',
                'CMDEBT': 'Nonfinancial Corporate Business Debt Securities',
                'NCBDBIQ027S': 'Nonfinancial Corporate Business Bank Credit',
            },
            
            # === HOUSING & REAL ESTATE ===
            'housing': {
                'HOUST': 'New Privately-Owned Housing Units Started',
                'PERMIT': 'New Private Housing Units Authorized by Permits',
                'CSUSHPISA': 'S&P/Case-Shiller Home Price Index',
                'MSPUS': 'Median Sales Price of Houses Sold',
                'HSN1F': 'New One Family Houses Sold',
                'RRVRUSQ156N': 'Rental Vacancy Rate',
                'MSACSR': 'Monthly Supply of New Houses',
                'HOUSTNE': 'New Housing Units Started in Northeast',
                'HOUSTMW': 'New Housing Units Started in Midwest',
                'HOUSTS': 'New Housing Units Started in South',
                'HOUSTW': 'New Housing Units Started in West',
            },
            
            # === CONSUMER & BUSINESS CONFIDENCE ===
            'sentiment': {
                'UMCSENT': 'University of Michigan Consumer Sentiment',
                'KCFSI': 'Kansas City Financial Stress Index',
                'ANFCI': 'Chicago Fed Adjusted National Financial Conditions Index',
                'STLFSI4': 'St. Louis Fed Financial Stress Index',
                'USEPUINDXD': 'Economic Policy Uncertainty Index',
                'ACDGNO': 'Advance Monthly Sales for Retail and Food Services',
                'RSAFS': 'Advance Retail Sales',
                'DSPIC96': 'Real Disposable Personal Income',
                'PCE': 'Personal Consumption Expenditures',
                'PSAVERT': 'Personal Saving Rate',
            },
            
            # === INTERNATIONAL & TRADE ===
            'international': {
                'BOPGSTB': 'Trade Balance: Goods and Services',
                'NETEXP': 'Net Exports of Goods and Services',
                'IMPGS': 'Imports of Goods and Services',
                'EXPGS': 'Exports of Goods and Services',
                'DTWEXBGS': 'Trade Weighted U.S. Dollar Index: Broad',
                'DTWEXM': 'Trade Weighted U.S. Dollar Index: Major Currencies',
                'DEXUSEU': 'U.S. / Euro Foreign Exchange Rate',
                'DEXJPUS': 'Japan / U.S. Foreign Exchange Rate',
                'DEXCHUS': 'China / U.S. Foreign Exchange Rate',
                'DEXCAUS': 'Canada / U.S. Foreign Exchange Rate',
                'DEXMXUS': 'Mexico / U.S. Foreign Exchange Rate',
            },
            
            # === COMMODITIES & ENERGY ===
            'commodities': {
                'DCOILWTICO': 'Crude Oil Prices: West Texas Intermediate',
                'DCOILBRENTEU': 'Crude Oil Prices: Brent - Europe',
                'GASREGW': 'U.S. Regular All Formulations Gas Price',
                'DPROPANEMBTX': 'Propane Prices: Mont Belvieu Texas',
                'DHHNGSP': 'Henry Hub Natural Gas Spot Price',
                'PPICPE': 'Producer Price Index: Finished Goods',
                'GOLDAMGBD228NLBM': 'Gold Fixing Price 3:00 P.M. (London time)',
                'DEXBZUS': 'Brazil / U.S. Foreign Exchange Rate',
                'COPPER': 'Global price of Copper',
                'PALLFNFINDEXQ': 'Global Price Index of All Commodities',
            },
            
            # === MARKET STRESS & VOLATILITY ===
            'market_stress': {
                'VIXCLS': 'CBOE Volatility Index: VIX',
                'TEDRATE': 'TED Spread',
                'T10Y2Y': '10-Year Treasury Constant Maturity Minus 2-Year',
                'T10Y3M': '10-Year Treasury Constant Maturity Minus 3-Month',
                'BAMLH0A0HYM2': 'ICE BofA US High Yield Index Option-Adjusted Spread',
                'BAMLC0A0CM': 'ICE BofA US Corporate Index Option-Adjusted Spread',
                'BAMLC0A4CBBB': 'ICE BofA BBB US Corporate Index Option-Adjusted Spread',
                'BAMLEMCBPITRIV': 'ICE BofA Emerging Markets Corporate Plus Index',
                'DAAA': 'Moody\'s Seasoned Aaa Corporate Bond Yield',
                'DBAA': 'Moody\'s Seasoned Baa Corporate Bond Yield',
            },
            
            # === PRODUCTIVITY & TECHNOLOGY ===
            'productivity': {
                'OPHNFB': 'Nonfarm Business Sector: Output Per Hour',
                'ULCNFB': 'Nonfarm Business Sector: Unit Labor Costs',
                'HOANBS': 'Nonfarm Business Sector: Hours of All Persons',
                'OUTNFB': 'Nonfarm Business Sector: Output',
                'PRS85006092': 'Nonfarm Business Sector: Labor Productivity',
                'A371RC1Q027SBEA': 'Real Gross Private Domestic Investment',
            },
        }
    
    def collect_comprehensive_data(self, start_date='1950-01-01'):
        """
        Comprehensive data collection with beautiful progress display
        """
        
        end_date = datetime.now().strftime('%Y-%m-%d')
        all_series_data = {}
        collection_summary = {
            'successful': 0,
            'failed': 0,
            'failed_series': [],
            'zero_contaminated': [],
            'rejected_validation': []
        }
        
        print("=" * 80)
        print("🏛️  ULTIMATE HYBRID ECONOMIC DATA COLLECTION")
        print("=" * 80)
        print(f"📅 Date Range: {start_date} to {end_date}")
        print(f"🎯 Target Series: {sum(len(category) for category in self.economic_series.values())}")
        print(f"🛡️  Zero Defect Policy: ACTIVE")
        print("=" * 80)
        
        # Collect data by category with validation
        for category_name, series_dict in self.economic_series.items():
            print(f"\n📊 {category_name.upper().replace('_', ' ')}")
            print("-" * 60)
            
            category_successful = 0
            category_rejected = 0
            
            for fred_code, description in series_dict.items():
                try:
                    # Get raw series
                    series = self.fred.get_series(
                        fred_code,
                        observation_start=start_date,
                        observation_end=end_date
                    )
                    
                    # Filter future dates
                    series = series[series.index <= pd.Timestamp.now()]
                    
                    # BULLETPROOF VALIDATION
                    validation_result = self._bulletproof_validate(series, description)
                    
                    if validation_result['valid']:
                        all_series_data[description] = validation_result['clean_series']
                        collection_summary['successful'] += 1
                        category_successful += 1
                        
                        # Beautiful success display
                        clean_data = validation_result['clean_series'].dropna()
                        latest_val = clean_data.iloc[-1] if len(clean_data) > 0 else 0
                        start_year = clean_data.index[0].year if len(clean_data) > 0 else 'N/A'
                        end_year = clean_data.index[-1].year if len(clean_data) > 0 else 'N/A'
                        data_points = len(clean_data)
                        
                        print(f"  ✅ {description[:48]:<48} [{start_year}-{end_year}] {data_points:4d} pts | Latest: {latest_val:.3f}")
                    
                    else:
                        collection_summary['failed'] += 1
                        collection_summary[validation_result['reason']].append(description)
                        category_rejected += 1
                        
                        print(f"  ❌ {description[:48]:<48} REJECTED - {validation_result['reason']}")
                        
                except Exception as e:
                    collection_summary['failed'] += 1
                    collection_summary['failed_series'].append(description)
                    category_rejected += 1
                    print(f"  ❌ {description[:48]:<48} ERROR - {str(e)[:25]}...")
            
            print(f"     Category Total: ✅ {category_successful} accepted | ❌ {category_rejected} rejected")
        
        # Build master DataFrame
        print("\n" + "=" * 80)
        print("🔄 BUILDING MASTER DATASET WITH ZERO-DEFECT GUARANTEE...")
        print("=" * 80)
        
        self.master_df = pd.DataFrame(all_series_data)
        self.master_df = self.master_df.dropna(how='all')
        
        # Final validation - check for ANY zeros
        total_zeros = 0
        for col in self.master_df.columns:
            zero_count = (self.master_df[col] == 0).sum()
            total_zeros += zero_count
        
        # Beautiful final summary
        success_rate = (collection_summary['successful'] / 
                       (collection_summary['successful'] + collection_summary['failed']) * 100)
        
        print(f"\n🎉 COLLECTION COMPLETE!")
        print(f"✅ Successfully collected: {collection_summary['successful']} series")
        print(f"❌ Failed/Rejected: {collection_summary['failed']} series")
        print(f"📊 Master dataset: {self.master_df.shape[0]:,} rows × {self.master_df.shape[1]} columns")
        print(f"📅 Date range: {self.master_df.index[0].date()} to {self.master_df.index[-1].date()}")
        print(f"🎯 Success rate: {success_rate:.1f}%")
        print(f"🛡️  Zero values in dataset: {total_zeros} (ZERO DEFECT {'✅ ACHIEVED' if total_zeros == 0 else '❌ FAILED'})")
        
        if collection_summary['zero_contaminated']:
            print(f"\n⚠️  Series rejected for zero contamination ({len(collection_summary['zero_contaminated'])} total):")
            for series in collection_summary['zero_contaminated'][:5]:
                print(f"   • {series}")
        
        return self.master_df
    
    def _bulletproof_validate(self, series, name):
        """
        Bulletproof validation that rejects ANY series with quality issues
        """
        
        result = {
            'valid': False,
            'clean_series': None,
            'reason': 'unknown'
        }
        
        # Basic requirements
        clean_series = series.dropna()
        
        if len(clean_series) < 24:  # Need at least 2 years of data
            result['reason'] = 'insufficient_data'
            return result
        
        # ZERO TOLERANCE - reject ANY series with zeros
        zero_count = (clean_series == 0).sum()
        if zero_count > 0:
            result['reason'] = 'zero_contaminated'
            return result
        
        # Check for stale data
        days_since_update = (pd.Timestamp.now() - clean_series.index[-1]).days
        if days_since_update > 400:  # Allow some lag for quarterly series
            result['reason'] = 'stale_data'
            return result
        
        # Check for extreme outliers (data errors)
        if len(clean_series) > 3:
            q1 = clean_series.quantile(0.25)
            q3 = clean_series.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 3 * iqr
            upper_bound = q3 + 3 * iqr
            
            outliers = ((clean_series < lower_bound) | (clean_series > upper_bound)).sum()
            if outliers > len(clean_series) * 0.05:  # More than 5% outliers
                result['reason'] = 'too_many_outliers'
                return result
        
        # Passed all validation
        result['valid'] = True
        result['clean_series'] = clean_series
        result['reason'] = 'validated'
        
        return result
    
    def calculate_enhanced_derived_metrics(self):
        """
        Calculate enhanced derived metrics with ZERO tolerance
        """
        
        print("\n" + "=" * 80)
        print("🧮 CALCULATING ENHANCED DERIVED METRICS")
        print("=" * 80)
        
        df = self.master_df.copy()
        derived_count = 0
        failed_calculations = []
        
        # Inflation YoY calculations - ONLY for monthly inflation series
        monthly_inflation = ['Consumer Price Index', 'Core CPI (Ex Food & Energy)', 'PCE Price Index', 'Core PCE Price Index']
        for series in monthly_inflation:
            if series in df.columns:
                try:
                    base_data = df[series].dropna()
                    if len(base_data) >= 24:  # Need at least 24 months
                        yoy_series = base_data.pct_change(periods=12) * 100
                        yoy_clean = yoy_series.dropna()
                        
                        # ZERO TOLERANCE CHECK
                        if len(yoy_clean) > 0 and (yoy_clean == 0).sum() == 0:
                            df[f'{series} YoY %'] = yoy_series
                            derived_count += 1
                            print(f"  ✅ {series} YoY %: Latest {yoy_clean.iloc[-1]:.2f}% (Zero-Defect)")
                        else:
                            failed_calculations.append(f'{series} YoY %')
                            print(f"  ❌ {series} YoY %: Contains zeros - REJECTED")
                except:
                    failed_calculations.append(f'{series} YoY %')
                    print(f"  ❌ {series} YoY %: Calculation failed")
        
        # Real interest rates
        rate_pairs = [
            ('10-Year Treasury Rate', '10-Year Breakeven Inflation Rate', 'Real 10Y Treasury'),
            ('Federal Funds Effective Rate', 'Core PCE Price Index YoY %', 'Real Federal Funds'),
            ('30-Year Fixed Rate Mortgage Average', 'Consumer Price Index YoY %', 'Real 30Y Mortgage')
        ]
        
        for nominal_rate, inflation_rate, real_rate_name in rate_pairs:
            if nominal_rate in df.columns and inflation_rate in df.columns:
                try:
                    nom_data = df[nominal_rate].dropna()
                    inf_data = df[inflation_rate].dropna() if inflation_rate in df.columns else None
                    
                    if inf_data is not None and len(nom_data) > 100 and len(inf_data) > 100:
                        # Align the data
                        common_index = nom_data.index.intersection(inf_data.index)
                        if len(common_index) > 50:
                            real_rate = nom_data[common_index] - inf_data[common_index]
                            real_clean = real_rate.dropna()
                            
                            # ZERO TOLERANCE CHECK
                            if len(real_clean) > 0 and (real_clean == 0).sum() == 0:
                                df[f'{real_rate_name} Rate'] = real_rate
                                derived_count += 1
                                print(f"  ✅ {real_rate_name} Rate: Latest {real_clean.iloc[-1]:.2f}% (Zero-Defect)")
                except:
                    failed_calculations.append(f'{real_rate_name} Rate')
                    print(f"  ❌ {real_rate_name} Rate: Calculation failed")
        
        # Yield curve spreads (these should never be zero)
        spread_pairs = [
            ('10-Year Treasury Rate', '2-Year Treasury Rate', '2s10s Yield Spread'),
            ('30-Year Treasury Rate', '5-Year Treasury Rate', '5s30s Yield Spread'),
            ('10-Year Treasury Rate', '3-Month Treasury Rate', '10Y-3M Yield Spread'),
        ]
        
        for long_rate, short_rate, spread_name in spread_pairs:
            if long_rate in df.columns and short_rate in df.columns:
                try:
                    long_data = df[long_rate].dropna()
                    short_data = df[short_rate].dropna()
                    
                    # Align data
                    common_index = long_data.index.intersection(short_data.index)
                    if len(common_index) > 100:
                        spread = long_data[common_index] - short_data[common_index]
                        spread_clean = spread.dropna()
                        
                        # ZERO TOLERANCE CHECK (spreads can be negative but not exactly zero)
                        if len(spread_clean) > 0 and (spread_clean == 0).sum() == 0:
                            df[spread_name] = spread
                            derived_count += 1
                            print(f"  ✅ {spread_name}: Latest {spread_clean.iloc[-1]:.2f} bps (Zero-Defect)")
                except:
                    failed_calculations.append(spread_name)
                    print(f"  ❌ {spread_name}: Calculation failed")
        
        # M2 Growth
        if 'M2 Money Supply' in df.columns:
            try:
                m2_data = df['M2 Money Supply'].dropna()
                if len(m2_data) >= 24:
                    m2_growth = m2_data.pct_change(periods=12) * 100
                    m2_clean = m2_growth.dropna()
                    
                    # ZERO TOLERANCE CHECK
                    if len(m2_clean) > 0 and (m2_clean == 0).sum() == 0:
                        df['M2 YoY Growth %'] = m2_growth
                        derived_count += 1
                        print(f"  ✅ M2 YoY Growth %: Latest {m2_clean.iloc[-1]:.2f}% (Zero-Defect)")
            except:
                failed_calculations.append('M2 YoY Growth %')
                print(f"  ❌ M2 YoY Growth %: Calculation failed")
        
        print(f"\n📊 DERIVED METRICS SUMMARY:")
        print(f"   ✅ Successfully calculated: {derived_count} metrics")
        print(f"   ❌ Failed calculations: {len(failed_calculations)}")
        print(f"   🛡️  All derived metrics pass zero-defect validation")
        
        if failed_calculations:
            print(f"\n⚠️  Failed calculations (better to skip than include bad data):")
            for calc in failed_calculations[:5]:
                print(f"   • {calc}")
        
        self.master_df = df
        return df
    
    def save_to_same_file_structure(self, filename='ultimate_economic_data.xlsx'):
        """
        Save to same file structure as original with perfect formatting
        """
        
        original_filename = filename
        attempt = 0
        
        while attempt < 5:
            try:
                if attempt > 0:
                    name_part = filename.split('.xlsx')[0]
                    filename = f"{name_part}_{attempt}.xlsx"
                
                print(f"\n💾 Saving to {filename} with original structure...")
                
                # Create timeframe versions
                monthly = self.master_df.resample('M').last()
                quarterly = self.master_df.resample('Q').last()  
                yearly = self.master_df.resample('Y').last()
                
                with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                    # Same sheet structure as original
                    recent_daily = self.master_df[self.master_df.index >= pd.Timestamp.now() - pd.Timedelta(days=365*10)]
                    recent_daily.to_excel(writer, sheet_name='Daily_10Y', index=True)
                    
                    monthly.to_excel(writer, sheet_name='Monthly_Full', index=True)
                    quarterly.to_excel(writer, sheet_name='Quarterly_Full', index=True)
                    yearly.to_excel(writer, sheet_name='Annual_Full', index=True)
                    
                    # Summary statistics
                    summary_stats = monthly.describe()
                    summary_stats.to_excel(writer, sheet_name='Summary_Statistics')
                    
                    # Zero-defect quality report
                    quality_report = []
                    for col in self.master_df.columns:
                        series_data = self.master_df[col].dropna()
                        if len(series_data) > 0:
                            zero_count = (series_data == 0).sum()
                            quality_report.append({
                                'Series': col,
                                'Latest Date': series_data.index[-1].strftime('%Y-%m-%d'),
                                'Latest Value': series_data.iloc[-1],
                                'Data Points': len(series_data),
                                'Zero Values': zero_count,
                                'Quality Status': '✅ PERFECT' if zero_count == 0 else '❌ HAS ZEROS',
                                'Years of Data': round((series_data.index[-1] - series_data.index[0]).days / 365.25, 1)
                            })
                    
                    quality_df = pd.DataFrame(quality_report).sort_values('Latest Date', ascending=False)
                    quality_df.to_excel(writer, sheet_name='Data_Freshness', index=False)
                    
                    # Key correlations
                    key_vars = [col for col in monthly.columns if any(term in col.lower() 
                               for term in ['gdp', 'inflation', 'unemployment', 'federal funds', 'debt'])]
                    if key_vars:
                        corr_matrix = monthly[key_vars].corr()
                        corr_matrix.to_excel(writer, sheet_name='Key_Correlations')
                    
                    # ENHANCED FORMATTING
                    self._apply_enhanced_formatting(writer)
                
                break
                
            except PermissionError:
                attempt += 1
                if attempt == 1:
                    print(f"⚠️  File {original_filename} is open. Trying alternative name...")
                continue
        
        # Final zero-defect verification
        total_zeros_final = sum((self.master_df[col] == 0).sum() for col in self.master_df.columns)
        
        print(f"\n🎉 ULTIMATE HYBRID DATASET COMPLETE!")
        print("=" * 80)
        print(f"📁 Saved to: {filename}")
        print(f"📊 Dataset: {self.master_df.shape[0]:,} rows × {self.master_df.shape[1]} columns")  
        print(f"🛡️  Zero values: {total_zeros_final} ({'✅ ZERO-DEFECT ACHIEVED!' if total_zeros_final == 0 else '❌ CONTAMINATED'})")
        print(f"📈 Data coverage: {self.master_df.index[0].date()} to {self.master_df.index[-1].date()}")
        print(f"💎 Quality guarantee: Every data point validated")
        
        return filename
    
    def _apply_enhanced_formatting(self, writer):
        """Enhanced Excel formatting"""
        
        from openpyxl.styles import Font, Alignment, PatternFill
        from openpyxl.utils import get_column_letter
        
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            
            # Auto-adjust column widths
            for column in worksheet.columns:
                max_length = 0
                column_letter = get_column_letter(column[0].column)
                
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                
                adjusted_width = min(max_length + 2, 50)
                worksheet.column_dimensions[column_letter].width = adjusted_width
            
            # Enhanced header formatting
            if worksheet.max_row > 0:
                for cell in worksheet[1]:
                    cell.font = Font(bold=True, size=12)
                    cell.fill = PatternFill(start_color="4CAF50", end_color="4CAF50", fill_type="solid")  # Success green
                    cell.alignment = Alignment(horizontal="center", vertical="center")
            
            # Enhanced data formatting
            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.alignment = Alignment(horizontal="right", vertical="center")
                        if cell.value and abs(cell.value) >= 1000:
                            cell.number_format = '#,##0.00'
                    else:
                        cell.alignment = Alignment(horizontal="left", vertical="center")
            
            worksheet.freeze_panes = "A2"

# === MAIN EXECUTION ===
if __name__ == "__main__":
    
    print("🚀 STARTING ULTIMATE HYBRID COLLECTION")
    print("🎯 Maximum Data + Zero Defects + Beautiful Display")
    print("🛡️  ZERO TOLERANCE POLICY FOR BAD DATA")
    
    # Initialize hybrid collector
    collector = UltimateHybridEconomicCollector()
    
    # Comprehensive collection with validation
    master_data = collector.collect_comprehensive_data(start_date='1950-01-01')
    
    # Enhanced derived metrics
    enhanced_data = collector.calculate_enhanced_derived_metrics()
    
    # Save to same file structure
    filename = collector.save_to_same_file_structure()
    
    print("\n🏆 ULTIMATE HYBRID COMPLETE - THE PERFECT DATASET!")
    print("=" * 80)