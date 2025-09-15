"""
Streamlit Dashboard for Marketing Performance Analysis

This dashboard loads and processes CSV data on-the-fly to provide
insights into marketing performance across channels.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')

# Import our data cleaning functions
from data_cleaning import load_and_prepare_data, get_channel_summary


def load_data_directly():
    """
    Load and process data directly from CSV files.
    
    Returns:
        Dictionary containing processed DataFrames
    """
    try:
        # Define input files
        marketing_files = {
            "Facebook": "Facebook.csv",
            "Google": "Google.csv", 
            "TikTok": "TikTok.csv"
        }
        business_file = "business.csv"
        
        # Check if files exist
        missing_files = []
        for channel, file_path in marketing_files.items():
            if not os.path.exists(file_path):
                missing_files.append(file_path)
        if not os.path.exists(business_file):
            missing_files.append(business_file)
            
        if missing_files:
            st.error(f"Missing CSV files: {', '.join(missing_files)}")
            st.error("Please ensure all CSV files are in the same directory as the app.")
            st.stop()
        
        # Load and process data using the data_cleaning functions
        with st.spinner("Processing data..."):
            df = load_and_prepare_data(marketing_files, business_file)
        
        if df.empty:
            st.error("No data could be processed. Please check your CSV files.")
            st.stop()
        
        # Prepare data dictionary similar to the old processed data structure
        data = {
            'main': df,
            'channel': getattr(df, 'channel_data', pd.DataFrame()),
            'summary': get_channel_summary(df),
            'raw_marketing': getattr(df, 'raw_marketing_data', pd.DataFrame())
        }
        
        return data
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()


def get_channel_summary_from_data(data):
    """
    Get channel summary from loaded data.
    
    Args:
        data: Dictionary containing loaded DataFrames
        
    Returns:
        Channel summary DataFrame
    """
    if 'summary' in data and not data['summary'].empty:
        return data['summary']
    elif 'channel' in data and not data['channel'].empty:
        # Calculate summary from channel data
        channel_df = data['channel']
        summary = channel_df.groupby('channel').agg({
            'spend': 'sum',
            'attributed_revenue': 'sum',
            'impression': 'sum', 
            'clicks': 'sum'
        }).reset_index()
        
        # Recalculate metrics
        summary['ROAS'] = np.where(summary['spend'] > 0,
                                  summary['attributed_revenue'] / summary['spend'],
                                  np.nan)
        summary['CTR'] = np.where(summary['impression'] > 0,
                                 summary['clicks'] / summary['impression'],
                                 np.nan)
        summary['CPC'] = np.where(summary['clicks'] > 0,
                                 summary['spend'] / summary['clicks'],
                                 np.nan)
        summary['CPM'] = np.where(summary['impression'] > 0,
                                 (summary['spend'] / summary['impression']) * 1000,
                                 np.nan)
        
        return summary
    else:
        return pd.DataFrame()


def configure_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Marketing Performance Dashboard",
        layout="wide",
        initial_sidebar_state="expanded"
    )


def create_sidebar(data):
    """Create sidebar with filters."""
    st.sidebar.header("Dashboard Controls")
    
    # Data status
    st.sidebar.subheader("Data Status")
    if 'main' in data and not data['main'].empty:
        st.sidebar.success("Data loaded successfully")
        st.sidebar.info(f"{data['main'].shape[0]} days of data")
    else:
        st.sidebar.error("No data available")
        return data, None, []
    
    # Filters section
    st.sidebar.subheader("Filters")
    
    df = data['main']
    
    # Date range filter
    if 'date' in df.columns and not df['date'].isna().all():
        min_date = df['date'].min().date()
        max_date = df['date'].max().date()
        
        date_range = st.sidebar.date_input(
            "Select Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key='date_range'
        )
        
        # Channel filter
        available_channels = []
        if 'channel' in data and not data['channel'].empty:
            available_channels = data['channel']['channel'].unique().tolist()
            
        if available_channels:
            selected_channels = st.sidebar.multiselect(
                "Select Channels",
                options=available_channels,
                default=available_channels,
                key='channels'
            )
        else:
            selected_channels = []
            st.sidebar.info("No channel data available")
        
        return data, date_range, selected_channels
    else:
        st.sidebar.warning("No date data available for filtering")
        return data, None, []


def filter_data(data, date_range, selected_channels):
    """Apply filters to the data."""
    if 'main' not in data or data['main'].empty:
        return data
        
    filtered_data = data.copy()
    
    # Apply date filter to main data
    df = data['main']
    if date_range and len(date_range) == 2 and 'date' in df.columns:
        start_date, end_date = date_range
        filtered_df = df[
            (df['date'].dt.date >= start_date) & 
            (df['date'].dt.date <= end_date)
        ]
        filtered_data['main'] = filtered_df
    
    # Apply filters to channel data if available
    if 'channel' in data and not data['channel'].empty and selected_channels:
        channel_df = data['channel']
        channel_filtered = channel_df[channel_df['channel'].isin(selected_channels)]
        
        if date_range and len(date_range) == 2:
            start_date, end_date = date_range  
            channel_filtered = channel_filtered[
                (channel_filtered['date'].dt.date >= start_date) & 
                (channel_filtered['date'].dt.date <= end_date)
            ]
        filtered_data['channel'] = channel_filtered
        
        # Update summary for filtered channels
        if not channel_filtered.empty:
            summary = channel_filtered.groupby('channel').agg({
                'spend': 'sum',
                'attributed_revenue': 'sum',
                'impression': 'sum',
                'clicks': 'sum'
            }).reset_index()
            
            # Recalculate metrics
            summary['ROAS'] = np.where(summary['spend'] > 0,
                                      summary['attributed_revenue'] / summary['spend'],
                                      np.nan)
            summary['CTR'] = np.where(summary['impression'] > 0,
                                     summary['clicks'] / summary['impression'],
                                     np.nan)
            summary['CPC'] = np.where(summary['clicks'] > 0,
                                     summary['spend'] / summary['clicks'],
                                     np.nan)
            summary['CPM'] = np.where(summary['impression'] > 0,
                                     (summary['spend'] / summary['impression']) * 1000,
                                     np.nan)
            
            filtered_data['summary'] = summary
    
    return filtered_data


def display_kpi_cards(data):
    """Display KPI summary cards."""
    st.subheader("Key Performance Indicators")
    
    if 'main' not in data or data['main'].empty:
        st.warning("No data available for KPI calculations")
        return
    
    df = data['main']
    
    # Calculate KPIs
    total_spend = df['spend'].sum() if 'spend' in df.columns and not df['spend'].isna().all() else 0
    total_revenue = df['total_revenue'].sum() if 'total_revenue' in df.columns and not df['total_revenue'].isna().all() else 0
    total_gross_profit = df['gross_profit'].sum() if 'gross_profit' in df.columns and not df['gross_profit'].isna().all() else 0
    total_attributed_revenue = df['attributed_revenue'].sum() if 'attributed_revenue' in df.columns and not df['attributed_revenue'].isna().all() else 0
    
    # Calculate overall ROAS
    overall_roas = total_attributed_revenue / total_spend if total_spend > 0 else 0
    
    # Calculate overall CAC
    total_new_customers = df['new_customers'].sum() if 'new_customers' in df.columns and not df['new_customers'].isna().all() else 0
    overall_cac = total_spend / total_new_customers if total_new_customers > 0 else 0
    
    # Display KPI cards
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="Total Spend",
            value=f"${total_spend:,.2f}",
            delta=None
        )
    
    with col2:
        st.metric(
            label="Total Revenue", 
            value=f"${total_revenue:,.2f}",
            delta=None
        )
    
    with col3:
        st.metric(
            label="Gross Profit",
            value=f"${total_gross_profit:,.2f}",
            delta=None
        )
    
    with col4:
        st.metric(
            label="ROAS",
            value=f"{overall_roas:.2f}x" if overall_roas > 0 else "—",
            delta=None
        )
    
    with col5:
        st.metric(
            label="CAC",
            value=f"${overall_cac:.2f}" if overall_cac > 0 else "—",
            delta=None
        )


def create_time_series_charts(data):
    """Create time series charts for spend, revenue, and performance metrics."""
    st.subheader("Performance Over Time")
    
    if 'main' not in data or data['main'].empty or 'date' not in data['main'].columns:
        st.warning("No time series data available")
        return
    
    df = data['main']
    
    # Prepare data for time series
    ts_data = df[['date', 'spend', 'attributed_revenue', 'gross_profit', 'new_customers', 'orders']].dropna(subset=['date'])
    
    if ts_data.empty:
        st.warning("No data available for time series charts")
        return
    
    # Chart 1: Spend vs Revenue vs Gross Profit
    col1, col2 = st.columns(2)
    
    with col1:
        fig1 = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Add spend and attributed revenue
        if 'spend' in ts_data.columns:
            fig1.add_trace(
                go.Scatter(x=ts_data['date'], y=ts_data['spend'], 
                          name="Marketing Spend", line=dict(color='red')),
                secondary_y=False,
            )
        
        if 'attributed_revenue' in ts_data.columns:
            fig1.add_trace(
                go.Scatter(x=ts_data['date'], y=ts_data['attributed_revenue'], 
                          name="Attributed Revenue", line=dict(color='green')),
                secondary_y=False,
            )
        
        if 'gross_profit' in ts_data.columns:
            fig1.add_trace(
                go.Scatter(x=ts_data['date'], y=ts_data['gross_profit'], 
                          name="Gross Profit", line=dict(color='blue')),
                secondary_y=False,
            )
        
        fig1.update_xaxes(title_text="Date")
        fig1.update_yaxes(title_text="Amount ($)", secondary_y=False)
        fig1.update_layout(title_text="Financial Performance Over Time", height=400)
        
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # Chart 2: New Customers vs Orders
        fig2 = go.Figure()
        
        if 'new_customers' in ts_data.columns:
            fig2.add_trace(go.Scatter(
                x=ts_data['date'], y=ts_data['new_customers'],
                name="New Customers", line=dict(color='purple')
            ))
        
        if 'orders' in ts_data.columns:
            fig2.add_trace(go.Scatter(
                x=ts_data['date'], y=ts_data['orders'], 
                name="Total Orders", line=dict(color='orange')
            ))
        
        fig2.update_layout(
            title="Customer Acquisition & Orders",
            xaxis_title="Date",
            yaxis_title="Count",
            height=400
        )
        
        st.plotly_chart(fig2, use_container_width=True)


def create_channel_comparison_charts(data):
    """Create channel comparison charts."""
    st.subheader("Channel Performance Comparison")
    
    channel_summary = get_channel_summary_from_data(data)
    
    if channel_summary.empty:
        st.warning("No channel data available for comparison")
        return
    
    # Chart 1: Spend, Revenue, ROAS by Channel
    col1, col2 = st.columns(2)
    
    with col1:
        fig1 = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Add spend bars
        fig1.add_trace(
            go.Bar(x=channel_summary['channel'], y=channel_summary['spend'], 
                   name="Spend", marker_color='red', opacity=0.7),
            secondary_y=False,
        )
        
        # Add revenue bars  
        fig1.add_trace(
            go.Bar(x=channel_summary['channel'], y=channel_summary['attributed_revenue'],
                   name="Revenue", marker_color='green', opacity=0.7), 
            secondary_y=False,
        )
        
        # Add ROAS line
        fig1.add_trace(
            go.Scatter(x=channel_summary['channel'], y=channel_summary['ROAS'],
                      mode='lines+markers', name="ROAS", line=dict(color='blue', width=3)),
            secondary_y=True,
        )
        
        fig1.update_xaxes(title_text="Channel")
        fig1.update_yaxes(title_text="Amount ($)", secondary_y=False)
        fig1.update_yaxes(title_text="ROAS", secondary_y=True)
        fig1.update_layout(title_text="Spend vs Revenue vs ROAS by Channel", height=400)
        
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # Chart 2: CPC, CPM, CTR by Channel
        fig2 = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Add CPC bars
        fig2.add_trace(
            go.Bar(x=channel_summary['channel'], y=channel_summary['CPC'],
                   name="CPC ($)", marker_color='purple', opacity=0.7),
            secondary_y=False,
        )
        
        # Add CPM bars
        fig2.add_trace(
            go.Bar(x=channel_summary['channel'], y=channel_summary['CPM'],
                   name="CPM ($)", marker_color='orange', opacity=0.7),
            secondary_y=False,
        )
        
        # Add CTR line (as percentage)
        ctr_pct = channel_summary['CTR'] * 100
        fig2.add_trace(
            go.Scatter(x=channel_summary['channel'], y=ctr_pct,
                      mode='lines+markers', name="CTR (%)", 
                      line=dict(color='red', width=3)),
            secondary_y=True,
        )
        
        fig2.update_xaxes(title_text="Channel")
        fig2.update_yaxes(title_text="Cost ($)", secondary_y=False)
        fig2.update_yaxes(title_text="CTR (%)", secondary_y=True)
        fig2.update_layout(title_text="CPC vs CPM vs CTR by Channel", height=400)
        
        st.plotly_chart(fig2, use_container_width=True)


def display_data_insights(data):
    """Display key insights and data summary."""
    st.subheader("Key Insights")
    
    if 'main' not in data or data['main'].empty:
        st.warning("No data available for insights")
        return
    
    df = data['main']
    insights = []
    
    # Date range insight
    if 'date' in df.columns and not df['date'].isna().all():
        date_range = f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}"
        insights.append(f"**Data Period:** {date_range}")
        
    # Best performing channel
    channel_summary = get_channel_summary_from_data(data)
    if not channel_summary.empty:
        best_roas_channel = channel_summary.loc[channel_summary['ROAS'].idxmax(), 'channel']
        best_roas_value = channel_summary['ROAS'].max()
        insights.append(f"**Best ROAS Channel:** {best_roas_channel} ({best_roas_value:.2f}x)")
        
        highest_spend_channel = channel_summary.loc[channel_summary['spend'].idxmax(), 'channel']
        highest_spend_value = channel_summary['spend'].max()
        insights.append(f"**Highest Spend Channel:** {highest_spend_channel} (${highest_spend_value:,.2f})")
    
    # Overall performance metrics
    if 'spend' in df.columns and 'attributed_revenue' in df.columns:
        total_spend = df['spend'].sum()
        total_attributed_revenue = df['attributed_revenue'].sum()
        if total_spend > 0:
            overall_roas = total_attributed_revenue / total_spend
            insights.append(f"**Overall Marketing ROAS:** {overall_roas:.2f}x")
    
    # Display insights
    for insight in insights:
        st.markdown(insight)
    
    # Show data summary
    with st.expander("Data Summary"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Main Dataset:**")
            st.write(f"- Rows: {len(df)}")
            st.write(f"- Columns: {len(df.columns)}")
            
            if 'date' in df.columns:
                st.write(f"- Date Range: {df['date'].nunique()} days")
        
        with col2:
            if 'channel' in data and not data['channel'].empty:
                st.write("**Channel Data:**")
                st.write(f"- Channels: {data['channel']['channel'].nunique()}")
                st.write(f"- Channel Records: {len(data['channel'])}")


def main():
    """Main application function."""
    configure_page()
    
    # Header
    st.title("Marketing Performance Dashboard")
    st.markdown("---")
    
    # Load and process data directly from CSV files
    try:
        data = load_data_directly()
        
        if 'main' not in data or data['main'].empty:
            st.error("No data could be processed from CSV files.")
            st.stop()
            
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()
    
    # Create sidebar and get filters
    data, date_range, selected_channels = create_sidebar(data)
    
    # Apply filters
    filtered_data = filter_data(data, date_range, selected_channels)
    
    # Display dashboard sections
    display_kpi_cards(filtered_data)
    st.markdown("---")
    
    create_time_series_charts(filtered_data)
    st.markdown("---")
    
    create_channel_comparison_charts(filtered_data)
    st.markdown("---")
    
    display_data_insights(filtered_data)
    
    # Footer
    st.markdown("---")
    st.markdown("*Dashboard built with Streamlit • Data updated by running data_cleaning.py*")


if __name__ == "__main__":
    main()
