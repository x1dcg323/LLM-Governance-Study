"""
LLM-DAO Governance Simulation Stage 3.4 Analysis
===============================================
Analyzes the impact of environmental factors (time, market, treasury)
on the agreement rate (LLM simulations vs. real NounsDAO outcomes).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os
import glob
import datetime
import sys
import warnings
from scipy import stats
import logging
import traceback

warnings.filterwarnings('ignore')

# Configuration
SCRIPT_NAME = "stage3_4_environment_impact"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'
ALPHA = 0.05

# Setup paths
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f"stage3_4_analysis_{TIMESTAMP}")
os.makedirs(OUTPUT_DIR, exist_ok=True)
PROPOSAL_SUMMARY_PATH = 's3_2_proposal_summary_metrics.csv'
FULL_DATASET_PATH = 'dataset/analysis_dataset_processed.parquet'

def _resolve_stage3_2_summary():
    for pattern in [
        os.path.join('dao_analysis_results', 'stage3_2_case_prep_extraction_*'),
        os.path.join('results', 'stage3_2_case_prep_extraction_*')
    ]:
        for candidate_dir in sorted(glob.glob(pattern), reverse=True):
            if os.path.isdir(candidate_dir):
                resolved = os.path.join(candidate_dir, os.path.basename(PROPOSAL_SUMMARY_PATH))
                if os.path.exists(resolved):
                    return resolved
    return None

resolved_summary = _resolve_stage3_2_summary()
if resolved_summary:
    PROPOSAL_SUMMARY_PATH = resolved_summary

if not os.path.exists(FULL_DATASET_PATH):
    fallback_dataset = os.path.join('results', 'processed_data', os.path.basename(FULL_DATASET_PATH))
    if os.path.exists(fallback_dataset):
        FULL_DATASET_PATH = fallback_dataset

# Logging setup
LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'), 
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Pandas display options
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_colwidth', None)

# Plot styling
sns.set(style="whitegrid")
plt.style.use('seaborn-v0_8-pastel')

logger.info("Stage 3.4: Environmental Factor Impact Analysis Started")
logger.info(f"Output directory: {OUTPUT_DIR}")
logger.info(f"Proposal summary path: {PROPOSAL_SUMMARY_PATH}")
logger.info(f"Full dataset path: {FULL_DATASET_PATH}")

def load_data():
    """Load and prepare datasets."""
    logger.info("Loading data")
    
    # Load proposal summary data
    if not os.path.exists(PROPOSAL_SUMMARY_PATH):
        logger.error(f"Proposal summary file not found: {PROPOSAL_SUMMARY_PATH}")
        sys.exit(1)
    
    try:
        proposal_df = pd.read_csv(PROPOSAL_SUMMARY_PATH)
        proposal_df['proposal_id'] = proposal_df['proposal_id'].astype(str)
        logger.info(f"Loaded proposal summary data. Shape: {proposal_df.shape}")
    except Exception as e:
        logger.error(f"Error loading proposal summary data: {e}")
        sys.exit(1)

    # Load full dataset
    if not os.path.exists(FULL_DATASET_PATH):
        logger.error(f"Full dataset file not found: {FULL_DATASET_PATH}")
        sys.exit(1)
    
    try:
        full_df = pd.read_parquet(FULL_DATASET_PATH)
        full_df['proposal_id'] = full_df['proposal_id'].astype(str)
        logger.info(f"Loaded full dataset. Shape: {full_df.shape}")
    except Exception as e:
        logger.error(f"Error loading full dataset: {e}")
        sys.exit(1)
    
    return proposal_df, full_df

def prepare_features(proposal_df, full_df):
    """Merge environmental features with proposal summary data."""
    logger.info("Preparing features and merging data")
    
    target_variable = 'agreement_rate'
    
    # Environmental features from full dataset
    env_features = [
        'td_current_date', 'td_current_eth_usdc_price', 'td_current_total_usdc_value',
        'td_change90d_eth_usdc_price_change_pct', 'td_change1y_eth_usdc_price_change_pct',
        'td_change90d_total_usdc_value_change_pct', 'td_change1y_total_usdc_value_change_pct',
        'avg_auction_price_eth'
    ]
    
    available_env_features = [col for col in env_features if col in full_df.columns]
    logger.info(f"Available environmental features: {available_env_features}")
    
    # Extract unique environmental data per proposal
    env_data = full_df[['proposal_id'] + available_env_features].drop_duplicates(subset=['proposal_id'])
    
    # Merge datasets
    analysis_df = pd.merge(proposal_df, env_data, on='proposal_id', how='left')
    logger.info(f"Shape after merging: {analysis_df.shape}")
    
    # Data type conversions
    if 'td_current_date' in analysis_df.columns:
        analysis_df['td_current_date'] = pd.to_datetime(analysis_df['td_current_date'], errors='coerce')
    
    numerical_features = [col for col in available_env_features if col != 'td_current_date']
    for col in numerical_features:
        if col in analysis_df.columns:
            analysis_df[col] = pd.to_numeric(analysis_df[col], errors='coerce')
    
    # Remove rows with missing critical data
    critical_cols = [target_variable, 'td_current_date'] + numerical_features
    initial_rows = len(analysis_df)
    analysis_df.dropna(subset=critical_cols, inplace=True)
    logger.info(f"Dropped {initial_rows - len(analysis_df)} rows with missing data. Final shape: {analysis_df.shape}")
    
    if analysis_df.empty:
        logger.error("No data remaining after cleaning. Cannot proceed.")
        sys.exit(1)
    
    return analysis_df, target_variable, numerical_features

def analyze_time_series(df, target_variable):
    """Analyze agreement rate over time."""
    logger.info("Time Series Analysis of Agreement Rate")
    
    if 'td_current_date' not in df.columns or df['td_current_date'].isna().all():
        logger.warning("No valid date data for time series analysis")
        return
    
    df_sorted = df.sort_values('td_current_date').copy()
    df_sorted['year_month'] = df_sorted['td_current_date'].dt.to_period('M')
    
    # Monthly aggregation (minimum 3 proposals per month)
    monthly_stats = df_sorted.groupby('year_month')[target_variable].agg(['mean', 'count', 'std'])
    monthly_filtered = monthly_stats[monthly_stats['count'] >= 3].copy()
    monthly_filtered['mean'] *= 100  # Convert to percentage
    
    if monthly_filtered.empty:
        logger.warning("Insufficient monthly data for time series plot")
        return
    
    logger.info(f"Monthly agreement rates (≥3 proposals per month):\n{monthly_filtered.head()}")
    monthly_filtered.to_csv(os.path.join(OUTPUT_DIR, f"s3_4_monthly_{target_variable}.csv"))
    
    # Plot time series
    fig, ax = plt.subplots(figsize=(15, 7))
    ax.plot(monthly_filtered.index.to_timestamp(), monthly_filtered['mean'], 
            marker='o', linestyle='-')
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45, ha='right')
    ax.set_title('LLM-Reality Agreement Rate Over Time (Monthly Average)', fontsize=16)
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Average Agreement Rate (%)', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    plot_path = os.path.join(OUTPUT_DIR, f's3_4_timeseries_{target_variable}.png')
    plt.savefig(plot_path, dpi=300)
    logger.info(f"Time series plot saved: {plot_path}")
    plt.close()

def analyze_correlations(df, target_variable, numerical_features):
    """Analyze correlations between environmental factors and agreement rate."""
    logger.info("Correlation Analysis with Environmental Factors")
    
    if not numerical_features:
        logger.info("No numerical environmental features for correlation analysis")
        return
    
    correlation_results = {}
    
    for feature in numerical_features:
        if feature not in df.columns:
            continue
        
        # Prepare data for correlation
        corr_df = df.dropna(subset=[feature, target_variable])
        if len(corr_df) < 3 or corr_df[feature].nunique() < 2 or corr_df[target_variable].nunique() < 2:
            logger.warning(f"Insufficient data for correlation analysis: {feature}")
            correlation_results[feature] = {'correlation_rho': np.nan, 'p_value': np.nan}
            continue
        
        # Calculate Spearman correlation
        try:
            corr_val, p_val = stats.spearmanr(corr_df[feature], corr_df[target_variable], nan_policy='omit')
            correlation_results[feature] = {'correlation_rho': corr_val, 'p_value': p_val}
            
            significance = "(Significant)" if p_val < ALPHA else ""
            logger.info(f"Correlation for {feature}: rho = {corr_val:.3f}, p = {p_val:.3g} {significance}")
        except Exception as e:
            logger.error(f"Correlation calculation error for {feature}: {e}")
            correlation_results[feature] = {'correlation_rho': np.nan, 'p_value': np.nan}
        
        # Create scatter plot
        plt.figure(figsize=(10, 6))
        plot_df = corr_df.copy()
        
        # Outlier clipping for better visualization
        if any(keyword in feature for keyword in ['change_pct', 'price', 'value']):
            try:
                q_low, q_high = plot_df[feature].quantile([0.01, 0.99])
                if pd.notna(q_low) and pd.notna(q_high) and q_high > q_low:
                    plot_df = plot_df[(plot_df[feature] >= q_low) & (plot_df[feature] <= q_high)]
            except Exception:
                pass
        
        if not plot_df.empty:
            sns.scatterplot(x=feature, y=target_variable, data=plot_df, alpha=0.5, s=30)
            
            # Add trend line if possible
            try:
                import statsmodels.api as sm
                if plot_df[feature].nunique() > 5 and len(plot_df) > 10:
                    plot_df_sorted = plot_df.sort_values(feature)
                    trend = sm.nonparametric.lowess(plot_df_sorted[target_variable], 
                                                  plot_df_sorted[feature], frac=0.5)
                    plt.plot(trend[:, 0], trend[:, 1], color='red', linestyle='--', 
                            linewidth=2, label='Trend')
                    plt.legend()
            except ImportError:
                pass
            except Exception:
                pass
            
            plt.title(f'{target_variable.replace("_", " ").title()} vs {feature.replace("_", " ").title()}')
            plt.xlabel(feature.replace("_", " ").title())
            plt.ylabel(target_variable.replace("_", " ").title())
            plt.tight_layout()
            
            plot_path = os.path.join(OUTPUT_DIR, f's3_4_scatter_{feature}_vs_{target_variable}.png')
            plt.savefig(plot_path, dpi=300)
            plt.close()
    
    # Save correlation results
    if correlation_results:
        corr_df = pd.DataFrame(correlation_results).T.sort_values('correlation_rho', key=abs, ascending=False)
        logger.info(f"Environmental feature correlations:\n{corr_df}")
        corr_df.to_csv(os.path.join(OUTPUT_DIR, "s3_4_numerical_env_feature_correlations.csv"))

def analyze_market_periods(df, target_variable):
    """Analyze agreement rate by market periods based on price changes."""
    logger.info("Market Period Analysis")
    
    market_change_col = 'td_change90d_eth_usdc_price_change_pct'
    if market_change_col not in df.columns:
        logger.warning(f"Column {market_change_col} not found. Skipping market period analysis.")
        return
    
    # Create market period categories
    bins = [-np.inf, -10, 10, np.inf]
    labels = ['Decline (< -10%)', 'Stable (-10% to 10%)', 'Growth (> 10%)']
    df['market_period_90d'] = pd.cut(df[market_change_col], bins=bins, labels=labels, right=False)
    
    logger.info(f"Market period distribution:\n{df['market_period_90d'].value_counts()}")
    
    # Group analysis
    feature = 'market_period_90d'
    grouped_df = df.dropna(subset=[feature, target_variable])
    
    if grouped_df.empty or grouped_df[feature].nunique() < 2:
        logger.warning("Insufficient data for market period analysis")
        return
    
    # Calculate group statistics
    group_stats = grouped_df.groupby(feature, observed=False)[target_variable].agg(['mean', 'count', 'std'])
    group_stats = group_stats.sort_values('mean', ascending=False)
    logger.info(f"Market period statistics:\n{group_stats}")
    group_stats.to_csv(os.path.join(OUTPUT_DIR, f"s3_4_stats_{feature}_vs_{target_variable}.csv"))
    
    # Statistical test
    groups = [group[target_variable].values for name, group in grouped_df.groupby(feature, observed=False) 
              if len(group) > 1 and group[target_variable].nunique() > 0]
    
    test_result = {
        'Feature': feature, 
        'Test': 'ANOVA/Kruskal-Wallis', 
        'F_or_H_Statistic': np.nan, 
        'p_value': np.nan, 
        'Levene_p_value': np.nan,
        'Significant': False
    }
    
    if len(groups) > 1:
        try:
            # Test for equal variances
            levene_stat, levene_p = stats.levene(*groups)
            test_result['Levene_p_value'] = levene_p
            logger.info(f"Levene test p-value: {levene_p:.3g}")
            
            if levene_p >= ALPHA:
                # Use ANOVA if variances are equal
                f_stat, p_val = stats.f_oneway(*groups)
                test_result.update({
                    'Test': 'ANOVA',
                    'F_or_H_Statistic': f_stat,
                    'p_value': p_val,
                    'Significant': p_val < ALPHA
                })
                logger.info(f"ANOVA: F = {f_stat:.3f}, p = {p_val:.3g}")
            else:
                # Use Kruskal-Wallis if variances are unequal
                h_stat, p_val = stats.kruskal(*groups)
                test_result.update({
                    'Test': 'Kruskal-Wallis',
                    'F_or_H_Statistic': h_stat,
                    'p_value': p_val,
                    'Significant': p_val < ALPHA
                })
                logger.info(f"Kruskal-Wallis: H = {h_stat:.3f}, p = {p_val:.3g}")
        except Exception as e:
            logger.error(f"Statistical test error: {e}")
    
    pd.DataFrame([test_result]).to_csv(os.path.join(OUTPUT_DIR, f"s3_4_test_{feature}_vs_{target_variable}.csv"), index=False)
    
    # Create box plot
    plt.figure(figsize=(10, 6))
    order = group_stats.index.tolist()
    sns.boxplot(x=feature, y=target_variable, data=grouped_df, order=order, palette='coolwarm')
    plt.title(f'{target_variable.replace("_", " ").title()} by Market Period (90d ETH Price Change)')
    plt.xlabel('Market Period')
    plt.ylabel(target_variable.replace("_", " ").title())
    plt.tight_layout()
    
    plot_path = os.path.join(OUTPUT_DIR, f's3_4_boxplot_{feature}_vs_{target_variable}.png')
    plt.savefig(plot_path, dpi=300)
    logger.info(f"Box plot saved: {plot_path}")
    plt.close()

def main():
    """Main analysis pipeline."""
    # Load data
    proposal_df, full_df = load_data()
    
    # Prepare features
    analysis_df, target_variable, numerical_features = prepare_features(proposal_df, full_df)
    
    # Run analyses
    analyze_time_series(analysis_df, target_variable)
    analyze_correlations(analysis_df, target_variable, numerical_features)
    analyze_market_periods(analysis_df, target_variable)
    
    logger.info("Stage 3.4 Environmental Factor Impact Analysis Complete")
    logger.info(f"Results saved in: {OUTPUT_DIR}")
    logger.info(f"Log file: {LOG_FILE}")

if __name__ == "__main__":
    main()