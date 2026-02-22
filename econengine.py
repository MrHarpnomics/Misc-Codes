# economic_dashboard.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta

# Configure page
st.set_page_config(
    page_title="Economic Data Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    """Load data from Excel file with caching"""
    try:
        # Load all sheets
        monthly_data = pd.read_excel('bulletproof_economic_data.xlsx', sheet_name='Monthly_Data', index_col=0)
        quarterly_data = pd.read_excel('bulletproof_economic_data.xlsx', sheet_name='Quarterly_Data', index_col=0)
        daily_data = pd.read_excel('bulletproof_economic_data.xlsx', sheet_name='Daily_Data', index_col=0)
        
        # Convert index to datetime
        monthly_data.index = pd.to_datetime(monthly_data.index)
        quarterly_data.index = pd.to_datetime(quarterly_data.index)
        daily_data.index = pd.to_datetime(daily_data.index)
        
        return monthly_data, quarterly_data, daily_data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None

def create_time_series_chart(data, columns, title):
    """Create interactive time series chart"""
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set3
    
    for i, col in enumerate(columns):
        if col in data.columns:
            # Remove NaN values for cleaner charts
            clean_data = data[col].dropna()
            
            fig.add_trace(go.Scatter(
                x=clean_data.index,
                y=clean_data.values,
                mode='lines',
                name=col,
                line=dict(color=colors[i % len(colors)], width=2),
                hovertemplate=f'<b>{col}</b><br>' +
                             'Date: %{x}<br>' +
                             'Value: %{y:.2f}<br>' +
                             '<extra></extra>'
            ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode='x unified',
        template='plotly_white',
        height=500,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Add range selector
    fig.update_layout(
        xaxis=dict(
            rangeselector=dict(
                buttons=list([
                    dict(count=1, label="1Y", step="year", stepmode="backward"),
                    dict(count=5, label="5Y", step="year", stepmode="backward"),
                    dict(count=10, label="10Y", step="year", stepmode="backward"),
                    dict(step="all", label="All")
                ])
            ),
            rangeslider=dict(visible=True),
            type="date"
        )
    )
    
    return fig

def create_correlation_heatmap(data, selected_vars):
    """Create correlation heatmap"""
    if len(selected_vars) < 2:
        return None
    
    corr_data = data[selected_vars].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_data.values,
        x=corr_data.columns,
        y=corr_data.columns,
        colorscale='RdBu',
        zmid=0,
        text=np.around(corr_data.values, decimals=3),
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Correlation Matrix",
        template='plotly_white',
        height=400
    )
    
    return fig

def create_distribution_chart(data, column):
    """Create distribution chart for selected variable"""
    if column not in data.columns:
        return None
    
    clean_data = data[column].dropna()
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Distribution', 'Time Series'),
        row_heights=[0.4, 0.6]
    )
    
    # Histogram
    fig.add_trace(
        go.Histogram(x=clean_data.values, nbinsx=30, name='Distribution'),
        row=1, col=1
    )
    
    # Time series
    fig.add_trace(
        go.Scatter(x=clean_data.index, y=clean_data.values, 
                  mode='lines', name='Time Series'),
        row=2, col=1
    )
    
    fig.update_layout(
        title=f"{column} - Distribution & Time Series",
        template='plotly_white',
        height=600,
        showlegend=False
    )
    
    return fig

def main():
    # Title and header
    st.title("📊 Economic Data Dashboard")
    st.markdown("Interactive visualization of economic indicators")
    
    # Load data
    monthly_data, quarterly_data, daily_data = load_data()
    
    if monthly_data is None:
        st.error("Could not load data. Make sure 'bulletproof_economic_data.xlsx' exists in the current directory.")
        return
    
    # Sidebar for controls
    st.sidebar.header("📈 Dashboard Controls")
    
    # Data frequency selection
    frequency = st.sidebar.selectbox(
        "Select Data Frequency:",
        ["Monthly", "Quarterly", "Daily"]
    )
    
    # Select appropriate dataset
    if frequency == "Monthly":
        current_data = monthly_data
    elif frequency == "Quarterly":
        current_data = quarterly_data
    else:
        current_data = daily_data
    
    # Remove columns with all NaN
    current_data = current_data.dropna(axis=1, how='all')
    
    st.sidebar.write(f"**Data Shape:** {current_data.shape[0]} rows × {current_data.shape[1]} columns")
    st.sidebar.write(f"**Date Range:** {current_data.index.min().strftime('%Y-%m-%d')} to {current_data.index.max().strftime('%Y-%m-%d')}")
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Time Series", "🔗 Correlations", "📊 Distributions", "📋 Data Table"])
    
    with tab1:
        st.header("Time Series Analysis")
        
        # Variable selection for time series
        all_vars = list(current_data.columns)
        
        # Preset variable groups
        preset_groups = {
            "Interest Rates": [col for col in all_vars if any(term in col.lower() for term in ['rate', 'yield', 'treasury', 'fed funds'])],
            "Inflation Metrics": [col for col in all_vars if any(term in col.lower() for term in ['cpi', 'pce', 'inflation'])],
            "Labor Market": [col for col in all_vars if any(term in col.lower() for term in ['unemployment', 'employment', 'payroll', 'labor'])],
            "Growth Indicators": [col for col in all_vars if any(term in col.lower() for term in ['gdp', 'growth', 'industrial'])],
            "Financial Markets": [col for col in all_vars if any(term in col.lower() for term in ['vix', 'spread', 'credit', 'stock'])]
        }
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            # Preset group selector
            selected_group = st.selectbox("Quick Select:", ["Custom"] + list(preset_groups.keys()))
            
            if selected_group != "Custom":
                default_vars = preset_groups[selected_group][:5]  # Limit to 5 variables
            else:
                default_vars = all_vars[:3]
            
            # Individual variable selector
            selected_vars = st.multiselect(
                "Select Variables to Plot:",
                all_vars,
                default=default_vars
            )
            
            # Date range selector
            min_date = current_data.index.min()
            max_date = current_data.index.max()
            
            date_range = st.date_input(
                "Select Date Range:",
                value=[max(min_date, max_date - timedelta(days=365*5)), max_date],
                min_value=min_date,
                max_value=max_date
            )
        
        with col2:
            if selected_vars:
                # Filter data by date range
                if len(date_range) == 2:
                    mask = (current_data.index >= pd.Timestamp(date_range[0])) & (current_data.index <= pd.Timestamp(date_range[1]))
                    filtered_data = current_data[mask]
                else:
                    filtered_data = current_data
                
                # Create chart
                fig = create_time_series_chart(filtered_data, selected_vars, f"{frequency} Economic Data")
                st.plotly_chart(fig, use_container_width=True)
                
                # Summary statistics
                st.subheader("Summary Statistics")
                summary_stats = filtered_data[selected_vars].describe()
                st.dataframe(summary_stats)
            else:
                st.info("Please select at least one variable to display.")
    
    with tab2:
        st.header("Correlation Analysis")
        
        # Variable selection for correlation
        corr_vars = st.multiselect(
            "Select Variables for Correlation Analysis:",
            all_vars,
            default=all_vars[:8]  # Default to first 8 variables
        )
        
        if len(corr_vars) >= 2:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Correlation heatmap
                fig = create_correlation_heatmap(current_data, corr_vars)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Show correlation table
                st.subheader("Correlation Values")
                corr_matrix = current_data[corr_vars].corr()
                st.dataframe(corr_matrix.style.background_gradient(cmap='RdBu', axis=None))
        else:
            st.info("Please select at least 2 variables for correlation analysis.")
    
    with tab3:
        st.header("Variable Distributions")
        
        # Single variable analysis
        selected_var = st.selectbox("Select Variable to Analyze:", all_vars)
        
        if selected_var:
            fig = create_distribution_chart(current_data, selected_var)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
                
                # Basic statistics
                col1, col2, col3, col4 = st.columns(4)
                clean_data = current_data[selected_var].dropna()
                
                with col1:
                    st.metric("Mean", f"{clean_data.mean():.3f}")
                with col2:
                    st.metric("Std Dev", f"{clean_data.std():.3f}")
                with col3:
                    st.metric("Min", f"{clean_data.min():.3f}")
                with col4:
                    st.metric("Max", f"{clean_data.max():.3f}")
    
    with tab4:
        st.header("Raw Data Table")
        
        # Data filtering options
        col1, col2 = st.columns(2)
        
        with col1:
            show_vars = st.multiselect(
                "Select Columns to Display:",
                all_vars,
                default=all_vars[:10]
            )
        
        with col2:
            # Date filter
            if len(current_data) > 100:
                show_recent = st.checkbox("Show Only Recent Data (Last 2 Years)", value=True)
            else:
                show_recent = False
        
        # Filter and display data
        display_data = current_data.copy()
        
        if show_recent:
            cutoff_date = display_data.index.max() - pd.Timedelta(days=365*2)
            display_data = display_data[display_data.index >= cutoff_date]
        
        if show_vars:
            display_data = display_data[show_vars]
        
        # Show data table
        st.dataframe(display_data, use_container_width=True, height=500)
        
        # Download button
        csv = display_data.to_csv()
        st.download_button(
            label="Download Data as CSV",
            data=csv,
            file_name=f"economic_data_{frequency.lower()}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()