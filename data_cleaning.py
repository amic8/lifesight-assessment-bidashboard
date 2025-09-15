"""
Data cleaning and preparation module for marketing dashboard.

This module handles loading, cleaning, and processing of marketing data
from Facebook, Google, TikTok CSVs and business performance data.
"""

import pandas as pd
import numpy as np
from typing import Dict


def load_csv_with_error_handling(file_path: str, channel: str = None) -> pd.DataFrame:
    """
    Load CSV file with error handling and basic validation.
    
    Args:
        file_path: Path to the CSV file
        channel: Channel name to add as a column (for marketing data)
        
    Returns:
        DataFrame with loaded and basic processed data
    """
    try:
        df = pd.read_csv(file_path)
        
        # Standardize column names - handle spaces and special characters
        column_mapping = {
            '# of orders': 'orders',
            '# of new orders': 'new_orders', 
            'attributed revenue': 'attributed_revenue',
            'total revenue': 'total_revenue',
            'gross profit': 'gross_profit',
            'new customers': 'new_customers'
        }
        
        df.columns = df.columns.str.strip()
        df = df.rename(columns=column_mapping)
        
        # Parse date column
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        # Add channel column for marketing data
        if channel:
            df['channel'] = channel
            
        # Clean numeric columns - handle any formatting issues
        numeric_columns = ['impression', 'clicks', 'spend', 'attributed_revenue', 
                          'orders', 'new_orders', 'new_customers', 'total_revenue', 
                          'gross_profit', 'COGS']
        
        for col in numeric_columns:
            if col in df.columns:
                # Convert to numeric, handling any string formatting
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    
    except FileNotFoundError:
        print(f"Warning: File {file_path} not found. Returning empty DataFrame.")
        return pd.DataFrame()
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return pd.DataFrame()


def calculate_marketing_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate derived marketing metrics with safe division handling.
    
    Args:
        df: DataFrame with marketing data
        
    Returns:
        DataFrame with calculated metrics
    """
    df = df.copy()
    
    # Ensure we have the required columns
    required_cols = ['impression', 'clicks', 'spend', 'attributed_revenue']
    for col in required_cols:
        if col not in df.columns:
            print(f"Warning: Column {col} not found in marketing data")
            df[col] = 0
    
    # CTR = clicks / impressions  
    df['CTR'] = np.where(df['impression'] > 0, 
                         df['clicks'] / df['impression'], 
                         np.nan)
    
    # CPC = spend / clicks
    df['CPC'] = np.where(df['clicks'] > 0, 
                         df['spend'] / df['clicks'], 
                         np.nan)
    
    # CPM = spend / impressions * 1000
    df['CPM'] = np.where(df['impression'] > 0, 
                         (df['spend'] / df['impression']) * 1000, 
                         np.nan)
    
    # ROAS = attributed_revenue / spend
    df['ROAS'] = np.where(df['spend'] > 0, 
                          df['attributed_revenue'] / df['spend'], 
                          np.nan)
    
    return df


def calculate_business_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate business performance metrics.
    
    Args:
        df: DataFrame with business data
        
    Returns:
        DataFrame with calculated metrics
    """
    df = df.copy()
    
    # Ensure we have the required columns
    required_cols = ['total_revenue', 'gross_profit']
    for col in required_cols:
        if col not in df.columns:
            print(f"Warning: Column {col} not found in business data")
            df[col] = 0
    
    # Gross Margin % = gross_profit / total_revenue
    df['gross_margin_pct'] = np.where(df['total_revenue'] > 0, 
                                      (df['gross_profit'] / df['total_revenue']) * 100, 
                                      np.nan)
    
    return df


def aggregate_marketing_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate marketing data by date for joining with business data.
    
    Args:
        df: Marketing DataFrame
        
    Returns:
        Daily aggregated DataFrame
    """
    # Group by date and sum numerical columns
    agg_dict = {
        'impression': 'sum',
        'clicks': 'sum', 
        'spend': 'sum',
        'attributed_revenue': 'sum'
    }
    
    # Add channel-specific aggregations
    if 'channel' in df.columns:
        daily_agg = df.groupby('date').agg(agg_dict).reset_index()
        
        # Calculate weighted averages for metrics
        daily_agg['CTR'] = np.where(daily_agg['impression'] > 0,
                                   daily_agg['clicks'] / daily_agg['impression'],
                                   np.nan)
        daily_agg['CPC'] = np.where(daily_agg['clicks'] > 0,
                                   daily_agg['spend'] / daily_agg['clicks'],
                                   np.nan)
        daily_agg['CPM'] = np.where(daily_agg['impression'] > 0,
                                   (daily_agg['spend'] / daily_agg['impression']) * 1000,
                                   np.nan)
        daily_agg['ROAS'] = np.where(daily_agg['spend'] > 0,
                                    daily_agg['attributed_revenue'] / daily_agg['spend'],
                                    np.nan)
    else:
        daily_agg = df.groupby('date').agg(agg_dict).reset_index()
    
    return daily_agg


def load_and_prepare_data(marketing_files: Dict[str, str], business_file: str) -> pd.DataFrame:
    """
    Main function to load, clean, and prepare all data for the dashboard.
    
    Args:
        marketing_files: Dict with channel names as keys and file paths as values
                        e.g., {"Facebook": "Facebook.csv", "Google": "Google.csv", "TikTok": "TikTok.csv"}
        business_file: Path to business CSV file
        
    Returns:
        Combined DataFrame with all data and calculated metrics
    """
    
    # Load and process marketing data
    marketing_dfs = []
    
    for channel, file_path in marketing_files.items():
        df = load_csv_with_error_handling(file_path, channel)
        
        if not df.empty:
            # Calculate marketing metrics
            df = calculate_marketing_metrics(df)
            marketing_dfs.append(df)
    
    # Concatenate all marketing data
    if marketing_dfs:
        combined_marketing = pd.concat(marketing_dfs, ignore_index=True)
        
        # Aggregate marketing data by date for joining with business data
        daily_marketing = aggregate_marketing_daily(combined_marketing)
        
        # Also keep channel-level data for channel comparisons
        channel_agg = combined_marketing.groupby(['date', 'channel']).agg({
            'impression': 'sum',
            'clicks': 'sum',
            'spend': 'sum', 
            'attributed_revenue': 'sum'
        }).reset_index()
        
        # Recalculate metrics for channel aggregation
        channel_agg = calculate_marketing_metrics(channel_agg)
        
    else:
        daily_marketing = pd.DataFrame()
        combined_marketing = pd.DataFrame()
        channel_agg = pd.DataFrame()
    
    # Load and process business data  
    business_df = load_csv_with_error_handling(business_file)
    
    if not business_df.empty:
        business_df = calculate_business_metrics(business_df)
    
    # Join marketing and business data on date
    if not daily_marketing.empty and not business_df.empty:
        # Merge on date (outer join to keep all dates)
        final_df = business_df.merge(daily_marketing, on='date', how='outer', suffixes=('', '_marketing'))
        
        # Calculate CAC = spend / new_customers (only where both values exist)
        final_df['CAC'] = np.where((final_df['new_customers'] > 0) & (final_df['spend'].notna()),
                                  final_df['spend'] / final_df['new_customers'],
                                  np.nan)
        
        # Add channel data as attributes for channel analysis  
        final_df.attrs['channel_data'] = channel_agg if not channel_agg.empty else pd.DataFrame()
        final_df.attrs['raw_marketing_data'] = combined_marketing if not combined_marketing.empty else pd.DataFrame()
        
    elif not business_df.empty:
        final_df = business_df
        final_df.attrs['channel_data'] = channel_agg if not channel_agg.empty else pd.DataFrame()
        final_df.attrs['raw_marketing_data'] = combined_marketing if not combined_marketing.empty else pd.DataFrame()
        
    elif not daily_marketing.empty:
        final_df = daily_marketing
        final_df.attrs['channel_data'] = channel_agg if not channel_agg.empty else pd.DataFrame()
        final_df.attrs['raw_marketing_data'] = combined_marketing if not combined_marketing.empty else pd.DataFrame()
        
    else:
        final_df = pd.DataFrame()
        final_df.attrs['channel_data'] = pd.DataFrame()
        final_df.attrs['raw_marketing_data'] = pd.DataFrame()
    
    return final_df


def get_channel_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get summary statistics by channel for dashboard display.
    
    Args:
        df: DataFrame with channel data
        
    Returns:
        Summary DataFrame by channel
    """
    if 'channel_data' in df.attrs and not df.attrs['channel_data'].empty:
        channel_summary = df.attrs['channel_data'].groupby('channel').agg({
            'spend': 'sum',
            'attributed_revenue': 'sum', 
            'impression': 'sum',
            'clicks': 'sum'
        }).reset_index()
        
        # Recalculate metrics
        channel_summary['ROAS'] = np.where(channel_summary['spend'] > 0,
                                          channel_summary['attributed_revenue'] / channel_summary['spend'],
                                          np.nan)
        channel_summary['CTR'] = np.where(channel_summary['impression'] > 0,
                                         channel_summary['clicks'] / channel_summary['impression'],
                                         np.nan)
        channel_summary['CPC'] = np.where(channel_summary['clicks'] > 0,
                                         channel_summary['spend'] / channel_summary['clicks'],
                                         np.nan)
        channel_summary['CPM'] = np.where(channel_summary['impression'] > 0,
                                         (channel_summary['spend'] / channel_summary['impression']) * 1000,
                                         np.nan)
        
        return channel_summary
    else:
        return pd.DataFrame()


def save_processed_data(df, output_dir="processed_data"):
    """
    Save processed data to separate CSV files for the dashboard to use.
    
    Args:
        df: Main combined DataFrame
        output_dir: Directory to save processed files
    """
    import os
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
    
    # Save main dataset (daily aggregated business + marketing data)
    main_file = os.path.join(output_dir, "daily_combined_data.csv")
    df.to_csv(main_file, index=False)
    print(f"Saved main dataset: {main_file} ({df.shape[0]} rows)")
    
    # Save channel-level data if available
    if hasattr(df, 'channel_data') and not df.channel_data.empty:
        channel_file = os.path.join(output_dir, "channel_data.csv")
        df.channel_data.to_csv(channel_file, index=False)
        print(f"Saved channel data: {channel_file} ({df.channel_data.shape[0]} rows)")
    
    # Save raw marketing data if available
    if hasattr(df, 'raw_marketing_data') and not df.raw_marketing_data.empty:
        raw_file = os.path.join(output_dir, "raw_marketing_data.csv")
        df.raw_marketing_data.to_csv(raw_file, index=False)
        print(f"Saved raw marketing data: {raw_file} ({df.raw_marketing_data.shape[0]} rows)")
    
    # Save channel summary
    channel_summary = get_channel_summary(df)
    if not channel_summary.empty:
        summary_file = os.path.join(output_dir, "channel_summary.csv")
        channel_summary.to_csv(summary_file, index=False)
        print(f"Saved channel summary: {summary_file} ({channel_summary.shape[0]} rows)")
    
    print(f"All processed data saved to '{output_dir}' directory")


if __name__ == "__main__":
    print("Starting data cleaning and processing...")
    print("=" * 50)
    print("NOTE: This script is optional. The Streamlit app can process data directly.")
    print("Run 'streamlit run app.py' to use the dashboard with direct CSV processing.")
    print("=" * 50)
    
    # Define input files
    marketing_files = {
        "Facebook": "Facebook.csv",
        "Google": "Google.csv", 
        "TikTok": "TikTok.csv"
    }
    
    business_file = "business.csv"
    
    # Load and process data
    print("Loading and processing data...")
    df = load_and_prepare_data(marketing_files, business_file)
    
    if df.empty:
        print("ERROR: No data could be processed. Please check your CSV files.")
        exit(1)
    
    print("Data processing completed successfully!")
    print(f"Final dataset shape: {df.shape}")
    
    if 'date' in df.columns:
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    print(f"Columns: {list(df.columns)}")
    
    # Save processed data (optional)
    user_input = input("\nSave processed data to files? (y/N): ").lower().strip()
    if user_input == 'y' or user_input == 'yes':
        print("Saving processed data...")
        save_processed_data(df)
        print("Processed data saved!")
    else:
        print("Skipping file save.")
    
    print("Data cleaning script completed!")
    print("You can now run 'streamlit run app.py' to view the dashboard.")
