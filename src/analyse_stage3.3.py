"""
LLM-DAO Governance Simulation Stage 3.3 Analysis
================================================
Analyzes the impact of proposal features on the agreement rate
(LLM simulations vs. real NounsDAO outcomes), using proposal-level summary data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

# Basic configuration and logging setup
SCRIPT_NAME = "stage3_3_proposal_feature_impact"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'

# Setup input and output paths
PROPOSAL_SUMMARY_PATH = 's3_2_proposal_summary_metrics.csv'
FULL_DATASET_FOR_BOOL_FEATURES_PATH = 'dataset/analysis_dataset_processed.parquet'

# Utility to locate latest generated artifacts
def _find_latest(path_glob, filename):
    for candidate_dir in sorted(glob.glob(path_glob), reverse=True):
        if os.path.isdir(candidate_dir):
            resolved = os.path.join(candidate_dir, filename)
            if os.path.exists(resolved):
                return resolved
    return None

resolved_summary = None
for pattern in [
    os.path.join('dao_analysis_results', 'stage3_2_case_prep_extraction_*'),
    os.path.join('results', 'stage3_2_case_prep_extraction_*')
]:
    resolved_summary = _find_latest(pattern, os.path.basename(PROPOSAL_SUMMARY_PATH))
    if resolved_summary:
        break
if resolved_summary:
    PROPOSAL_SUMMARY_PATH = resolved_summary

if not os.path.exists(FULL_DATASET_FOR_BOOL_FEATURES_PATH):
    fallback_dataset = os.path.join('results', 'processed_data', os.path.basename(FULL_DATASET_FOR_BOOL_FEATURES_PATH))
    if os.path.exists(fallback_dataset):
        FULL_DATASET_FOR_BOOL_FEATURES_PATH = fallback_dataset

# Store original stdout at the very beginning, before any potential reassignment
original_stdout = sys.stdout

# Create output directory directly in dao_analysis_results
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')

try:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Stage 3.3 Analysis results will be saved to: {OUTPUT_DIR}/", file=original_stdout)
except Exception as e:
    print(f"CRITICAL: Could not create output directory {OUTPUT_DIR}. Error: {e}", file=original_stdout)
    sys.exit(1)

# Check if input files exist
if not os.path.exists(PROPOSAL_SUMMARY_PATH):
    print(f"Error: Proposal summary file not found at '{PROPOSAL_SUMMARY_PATH}'. Please ensure the file exists in the current directory.", file=original_stdout)
    sys.exit(1)

# Setup Logging
LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s',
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

# Seaborn style
sns.set(style="whitegrid")
plt.style.use('seaborn-v0_8-pastel')

logger.info(f"--- Stage 3.3: Proposal Feature Impact Analysis Script Started ---")
logger.info(f"Output directory: {OUTPUT_DIR}")
logger.info(f"Log file: {LOG_FILE}")
logger.info(f"Input proposal summary data path: {PROPOSAL_SUMMARY_PATH}")
logger.info(f"Input full dataset for boolean features: {FULL_DATASET_FOR_BOOL_FEATURES_PATH}")

# Configuration
ALPHA = 0.05

# 1. Data Loading
logger.info("=" * 70)
logger.info("1. Loading Proposal Summary Data")
logger.info("=" * 70)
try:
    proposal_summary_df = pd.read_csv(PROPOSAL_SUMMARY_PATH)
    logger.info(f"Successfully loaded proposal summary data. Shape: {proposal_summary_df.shape}")
    logger.info(f"Columns available in proposal_summary_df: {proposal_summary_df.columns.tolist()}")
except FileNotFoundError:
    logger.error(f"FATAL Error: Proposal summary file not found at '{PROPOSAL_SUMMARY_PATH}'.")
    sys.exit(1)
except Exception as e:
    logger.error(f"FATAL Error loading proposal summary data: {e}", exc_info=True)
    sys.exit(1)

# 2. Feature Preparation
logger.info("\n" + "=" * 70)
logger.info("2. Feature Preparation")
logger.info("=" * 70)

target_variable = 'agreement_rate'

if target_variable not in proposal_summary_df.columns:
    logger.error(f"FATAL: Target variable '{target_variable}' not found in proposal summary data.")
    sys.exit(1)
proposal_summary_df[target_variable] = pd.to_numeric(proposal_summary_df[target_variable], errors='coerce')
initial_rows_summary_s33 = len(proposal_summary_df)
proposal_summary_df.dropna(subset=[target_variable], inplace=True)
logger.info(f"Shape after dropping rows with NaN target variable '{target_variable}': {proposal_summary_df.shape} (dropped {initial_rows_summary_s33 - len(proposal_summary_df)} rows).")

if proposal_summary_df.empty:
    logger.error("FATAL: No data remaining after dropping NaN target variable. Cannot proceed.")
    sys.exit(1)

categorical_features_s33 = []
if 'new_category' in proposal_summary_df.columns:
    proposal_summary_df['new_category'] = proposal_summary_df['new_category'].astype('category')
    categorical_features_s33.append('new_category')

numerical_features_s33 = []
num_cols_to_check_s33 = ['total_value_eth', 'desc_length', 'run_count', 
                         'for_votes', 'against_votes', 'total_votes', 'unique_voters_count',
                         'vote_std_dev', 'avg_for_rate']
if 'eth_request_pct' in proposal_summary_df.columns:
    num_cols_to_check_s33.append('eth_request_pct')

for col_num in num_cols_to_check_s33:
    if col_num in proposal_summary_df.columns:
        proposal_summary_df[col_num] = pd.to_numeric(proposal_summary_df[col_num], errors='coerce')
        if not proposal_summary_df[col_num].isnull().all() and proposal_summary_df[col_num].nunique(dropna=True) > 1:
            numerical_features_s33.append(col_num)
        else:
            logger.info(f"Note: Numerical feature '{col_num}' is all NaN or has no variance. Skipping.")
logger.info(f"Identified numerical features from summary: {numerical_features_s33}")

# Merge boolean features
boolean_features_s33 = []
bool_cols_to_check_s33 = ['has_eth_transfer', 'has_weth_interaction', 'has_approve', 'has_create_stream']
logger.info(f"Attempting to merge boolean features: {bool_cols_to_check_s33}")
try:
    df_full_for_bool = pd.read_parquet(FULL_DATASET_FOR_BOOL_FEATURES_PATH)
    logger.info(f"Loaded full dataset for boolean features. Shape: {df_full_for_bool.shape}")

    # Ensure proposal_id types match for merging
    df_full_for_bool['proposal_id'] = df_full_for_bool['proposal_id'].astype(str)
    proposal_summary_df['proposal_id'] = proposal_summary_df['proposal_id'].astype(str)

    actual_bool_cols_in_full = [col for col in bool_cols_to_check_s33 if col in df_full_for_bool.columns]
    if not actual_bool_cols_in_full:
        logger.warning("None of the specified boolean feature columns found in the full dataset.")
    else:
        # Select only necessary columns from df_full_for_bool and drop duplicates by proposal_id
        bool_features_to_merge_df = df_full_for_bool[['proposal_id'] + actual_bool_cols_in_full].drop_duplicates(subset=['proposal_id'])
        
        proposal_summary_df = pd.merge(proposal_summary_df, bool_features_to_merge_df, on='proposal_id', how='left')
        logger.info(f"Shape after merging boolean features: {proposal_summary_df.shape}")

        for col_bool in actual_bool_cols_in_full:
            if col_bool in proposal_summary_df.columns:
                if proposal_summary_df[col_bool].isnull().any():
                    logger.info(f"Note: Boolean feature '{col_bool}' has {proposal_summary_df[col_bool].isnull().sum()} missing values after merge. Filling with False.")
                    proposal_summary_df[col_bool].fillna(False, inplace=True)

                if proposal_summary_df[col_bool].dtype == 'object':
                    proposal_summary_df[col_bool] = proposal_summary_df[col_bool].astype(str).str.lower().map({'true': True, 'false': False}).fillna(False)
                
                try:
                    proposal_summary_df[col_bool] = proposal_summary_df[col_bool].astype('boolean')
                except Exception:
                    proposal_summary_df[col_bool] = proposal_summary_df[col_bool].astype(bool)
                boolean_features_s33.append(col_bool)
        logger.info(f"Successfully merged and processed boolean features: {boolean_features_s33}")

except FileNotFoundError:
    logger.warning(f"Full dataset parquet file '{FULL_DATASET_FOR_BOOL_FEATURES_PATH}' not found. Cannot load boolean features.")
except Exception as e:
    logger.error(f"Error loading or merging boolean features from full dataset: {e}", exc_info=True)

logger.info(f"\nFinal Features for Analysis:")
logger.info(f"- Target Variable: {target_variable}")
logger.info(f"- Categorical Features: {categorical_features_s33}")
logger.info(f"- Numerical Features: {numerical_features_s33}")
logger.info(f"- Boolean Features: {boolean_features_s33}")

# 3.1 Categorical Features vs. Agreement Rate
logger.info("\n" + "-" * 70)
logger.info("3.1 Categorical Feature Analysis vs. Agreement Rate")
logger.info("-" * 70)
if not categorical_features_s33:
     logger.info("No categorical features identified for analysis. Skipping this section.")
else:
    all_cat_anova_results = []
    for feature_cat in categorical_features_s33:
        logger.info(f"\nAnalyzing '{feature_cat}' vs. '{target_variable}'...")
        if feature_cat not in proposal_summary_df.columns or proposal_summary_df[feature_cat].isnull().all():
            logger.warning(f"Categorical feature '{feature_cat}' not found or all NaN. Skipping."); continue
        
        # Ensure feature is category type for groupby behavior
        proposal_summary_df[feature_cat] = proposal_summary_df[feature_cat].astype('category')
        analysis_df_cat = proposal_summary_df.dropna(subset=[feature_cat, target_variable])

        if analysis_df_cat.empty or analysis_df_cat[feature_cat].nunique() < 2:
            logger.warning(f"Not enough valid data or groups for '{feature_cat}'. Skipping ANOVA/plot."); continue

        group_stats_cat = analysis_df_cat.groupby(feature_cat, observed=False)[target_variable].agg(['mean', 'count', 'std']).sort_values(by='mean', ascending=False)
        logger.info(f"Group Statistics for '{feature_cat}' (Mean, Count, Std of {target_variable}):\n{group_stats_cat.to_string(float_format='%.3f')}")
        group_stats_cat.to_csv(os.path.join(OUTPUT_DIR, f"s3_3_stats_{feature_cat}_vs_{target_variable}.csv"))
        
        groups_for_test = [group_data[target_variable].values for name, group_data in analysis_df_cat.groupby(feature_cat, observed=False) if len(group_data) > 1 and group_data[target_variable].nunique() > 0]

        current_anova_result = {'Feature': feature_cat, 'Test': 'ANOVA/K-W', 'F_or_H_Statistic': np.nan, 'p_value': np.nan, 'Levene_p_value': np.nan, 'Significant': False}
        if len(groups_for_test) > 1:
            try:
                levene_stat, levene_p = stats.levene(*groups_for_test)
                current_anova_result['Levene_p_value'] = levene_p
                logger.info(f"  Levene test for '{feature_cat}': p-value = {levene_p:.3g}")
                
                # Perform ANOVA if variances are equal, otherwise Kruskal-Wallis as a fallback
                if levene_p >= ALPHA:
                    f_stat, p_value_anova = stats.f_oneway(*groups_for_test)
                    logger.info(f"  ANOVA Test for '{feature_cat}': F-statistic = {f_stat:.3f}, p-value = {p_value_anova:.3g}")
                    current_anova_result.update({'Test': 'ANOVA', 'F_or_H_Statistic': f_stat, 'p_value': p_value_anova, 'Significant': p_value_anova < ALPHA})
                else:
                    logger.warning(f"  Variances for '{feature_cat}' are not equal (Levene p < {ALPHA}). Performing Kruskal-Wallis test.")
                    h_stat, p_value_kw = stats.kruskal(*groups_for_test)
                    logger.info(f"  Kruskal-Wallis Test for '{feature_cat}': H-statistic = {h_stat:.3f}, p-value = {p_value_kw:.3g}")
                    current_anova_result.update({'Test': 'Kruskal-Wallis', 'F_or_H_Statistic': h_stat, 'p_value': p_value_kw, 'Significant': p_value_kw < ALPHA})
            except ValueError as ve:
                 logger.warning(f"  Statistical Test Error for '{feature_cat}' (likely due to group size/variance): {ve}. Trying Kruskal-Wallis if not already done.")
                 if current_anova_result['Test'] == 'ANOVA/K-W':
                     try:
                         h_stat, p_value_kw = stats.kruskal(*groups_for_test)
                         logger.info(f"  Kruskal-Wallis Test for '{feature_cat}': H-statistic = {h_stat:.3f}, p-value = {p_value_kw:.3g}")
                         current_anova_result.update({'Test': 'Kruskal-Wallis', 'F_or_H_Statistic': h_stat, 'p_value': p_value_kw, 'Significant': p_value_kw < ALPHA})
                     except Exception as e_kw_fallback: logger.error(f"  Kruskal-Wallis Fallback Test Error for '{feature_cat}': {e_kw_fallback}", exc_info=True)
            except Exception as e_stat: logger.error(f"  General Statistical Test Error for '{feature_cat}': {e_stat}", exc_info=True)
        else:
            logger.warning(f"  Not enough groups with sufficient data for statistical test on '{feature_cat}'.")
        all_cat_anova_results.append(current_anova_result)

        # Visualization
        plt.figure(figsize=(max(10, len(group_stats_cat.index) * 0.8), 7))
        order_cat = group_stats_cat.index.tolist()
        sns.boxplot(x=feature_cat, y=target_variable, data=analysis_df_cat, order=order_cat, palette='viridis')
        plt.title(f'{target_variable.replace("_"," ").title()} Distribution by {feature_cat.replace("_"," ").title()}', fontsize=16)
        plt.xlabel(feature_cat.replace("_"," ").title(), fontsize=12); plt.ylabel(target_variable.replace("_"," ").title(), fontsize=12)
        plt.xticks(rotation=45, ha='right'); plt.tight_layout()
        plot_filename_cat = os.path.join(OUTPUT_DIR, f's3_3_boxplot_{feature_cat}_vs_{target_variable}.png')
        try: plt.savefig(plot_filename_cat, dpi=300); logger.info(f"Box plot saved: {plot_filename_cat}"); plt.close()
        except Exception as e_plot: logger.error(f"Error saving boxplot for {feature_cat}: {e_plot}", exc_info=True)
    
    if all_cat_anova_results:
        cat_anova_summary_df = pd.DataFrame(all_cat_anova_results)
        logger.info(f"\nSummary of Categorical Feature Analysis vs {target_variable}:\n{cat_anova_summary_df.to_string()}")
        cat_anova_summary_df.to_csv(os.path.join(OUTPUT_DIR, f"s3_3_categorical_features_vs_{target_variable}_summary.csv"), index=False)


# 3.2 Numerical Features vs. Agreement Rate
logger.info("\n" + "-" * 70)
logger.info("3.2 Numerical Feature Analysis vs. Agreement Rate")
logger.info("-" * 70)
if not numerical_features_s33:
     logger.info("No numerical features identified for analysis. Skipping this section.")
else:
    correlation_results_s33 = {}
    for feature_num in numerical_features_s33:
        logger.info(f"\nAnalyzing '{feature_num}' vs. '{target_variable}'...")
        if feature_num not in proposal_summary_df.columns:
            logger.warning(f"Numerical feature '{feature_num}' not found. Skipping."); continue
        
        analysis_df_num = proposal_summary_df.dropna(subset=[feature_num, target_variable])
        if analysis_df_num.empty or len(analysis_df_num) < 3 or \
           analysis_df_num[feature_num].nunique(dropna=True) < 2 or \
           analysis_df_num[target_variable].nunique(dropna=True) < 2:
            logger.warning(f"Not enough valid or varying data for '{feature_num}'. Skipping correlation.")
            correlation_results_s33[feature_num] = {'correlation_rho': np.nan, 'p_value': np.nan}
            continue
        try:
            corr_val, p_val_corr = stats.spearmanr(analysis_df_num[feature_num], analysis_df_num[target_variable], nan_policy='omit')
            correlation_results_s33[feature_num] = {'correlation_rho': corr_val, 'p_value': p_val_corr}
            logger.info(f"  Spearman Correlation for '{feature_num}': rho = {corr_val:.3f}, p-value = {p_val_corr:.3g} {'(Significant)' if p_val_corr < ALPHA else ''}")
        except Exception as e_corr:
            logger.error(f"  Correlation Calculation Error for '{feature_num}': {e_corr}", exc_info=True)
            correlation_results_s33[feature_num] = {'correlation_rho': np.nan, 'p_value': np.nan}

        # Visualization (Scatter Plot with optional LOWESS)
        plt.figure(figsize=(10, 6)); plot_df_num = analysis_df_num.copy()
        # Outlier clipping for visualization
        if plot_df_num[feature_num].nunique() > 10:
             try:
                 q_low_num, q_high_num = plot_df_num[feature_num].quantile([0.01, 0.99])
                 if pd.notna(q_low_num) and pd.notna(q_high_num) and q_high_num > q_low_num and not np.isclose(q_high_num, q_low_num):
                     plot_df_num = plot_df_num[(plot_df_num[feature_num] >= q_low_num) & (plot_df_num[feature_num] <= q_high_num)]
             except Exception as e_clip: logger.warning(f"  Warning: Outlier clipping failed for '{feature_num}' visualization: {e_clip}")
        
        if not plot_df_num.empty:
            sns.scatterplot(x=feature_num, y=target_variable, data=plot_df_num, alpha=0.5, s=30, edgecolor=None)
            try:
                import statsmodels.api as sm
                lowess_trend = sm.nonparametric.lowess
                plot_df_num_sorted = plot_df_num.sort_values(feature_num)
                if plot_df_num_sorted[feature_num].nunique() > 5 and len(plot_df_num_sorted) > 10:
                    trend_line = lowess_trend(plot_df_num_sorted[target_variable], plot_df_num_sorted[feature_num], frac=0.5)
                    plt.plot(trend_line[:, 0], trend_line[:, 1], color='red', linestyle='--', linewidth=2, label='LOWESS Trend')
                    plt.legend()
                else: logger.info(f"  Note: Not enough unique/total X values for LOWESS trend line on '{feature_num}'.")
            except ImportError: logger.warning("  Note: statsmodels not installed, skipping LOWESS trend line.")
            except Exception as e_lowess: logger.warning(f"  Warning: Could not plot LOWESS trend for '{feature_num}': {e_lowess}")

            plt.title(f'{target_variable.replace("_"," ").title()} vs. {feature_num.replace("_"," ").title()}', fontsize=16)
            plt.xlabel(feature_num.replace("_"," ").title(), fontsize=12); plt.ylabel(target_variable.replace("_"," ").title(), fontsize=12)
            plt.tight_layout()
            plot_filename_num = os.path.join(OUTPUT_DIR, f's3_3_scatter_{feature_num}_vs_{target_variable}.png')
            try: plt.savefig(plot_filename_num, dpi=300); logger.info(f"Scatter plot saved: {plot_filename_num}"); plt.close()
            except Exception as e_plot_num: logger.error(f"Error saving scatter plot for {feature_num}: {e_plot_num}", exc_info=True)
        else: logger.warning(f"No data left for scatter plot after outlier clipping for '{feature_num}'.")

    if correlation_results_s33:
        correlation_df_s33 = pd.DataFrame(correlation_results_s33).T.sort_values('correlation_rho', key=abs, ascending=False)
        logger.info(f"\nSummary of Numerical Feature Correlations with {target_variable}:\n{correlation_df_s33.to_string(float_format='%.3f')}")
        correlation_df_s33.to_csv(os.path.join(OUTPUT_DIR, f"s3_3_numerical_feature_correlations_vs_{target_variable}.csv"))
        logger.info(f"Numerical feature correlation results saved.")

# 3.3 Boolean Features vs. Agreement Rate
logger.info("\n" + "-" * 70)
logger.info("3.3 Boolean Feature Analysis vs. Agreement Rate")
logger.info("-" * 70)
if not boolean_features_s33:
     logger.info("No boolean features identified or loaded. Skipping this section.")
else:
    all_bool_test_results = []
    for feature_bool in boolean_features_s33:
        logger.info(f"\nAnalyzing '{feature_bool}' vs. '{target_variable}'...")
        if feature_bool not in proposal_summary_df.columns:
            logger.warning(f"Boolean feature '{feature_bool}' not found. Skipping."); continue
        
        analysis_df_bool = proposal_summary_df.dropna(subset=[feature_bool, target_variable])
        if analysis_df_bool.empty or analysis_df_bool[feature_bool].nunique() < 2:
            logger.warning(f"Not enough valid data or groups for '{feature_bool}'. Skipping analysis."); continue

        group_true_bool = analysis_df_bool.loc[analysis_df_bool[feature_bool] == True, target_variable]
        group_false_bool = analysis_df_bool.loc[analysis_df_bool[feature_bool] == False, target_variable]

        if len(group_true_bool) < 2 or len(group_false_bool) < 2:
            logger.warning(f"  Not enough data in one or both groups for '{feature_bool}' (True: {len(group_true_bool)}, False: {len(group_false_bool)}). Skipping test."); continue

        logger.info(f"  Mean {target_variable} when {feature_bool}=True: {group_true_bool.mean():.3f} (n={len(group_true_bool)})")
        logger.info(f"  Mean {target_variable} when {feature_bool}=False: {group_false_bool.mean():.3f} (n={len(group_false_bool)})")
        
        current_bool_test_result = {'Feature': feature_bool, 'Test': 'T-test/M-W U', 'Statistic': np.nan, 'p_value': np.nan, 'Levene_p_value': np.nan, 'Significant': False}
        try:
            levene_stat_bool, levene_p_bool = stats.levene(group_true_bool.dropna(), group_false_bool.dropna())
            current_bool_test_result['Levene_p_value'] = levene_p_bool
            equal_var_bool = levene_p_bool >= ALPHA
            logger.info(f"  Levene test for '{feature_bool}': p-value = {levene_p_bool:.3g} (Equal variances: {equal_var_bool})")
            
            t_stat_bool, p_value_ttest = stats.ttest_ind(group_true_bool.dropna(), group_false_bool.dropna(), equal_var=equal_var_bool, nan_policy='omit')
            logger.info(f"  T-test (equal_var={equal_var_bool}) for '{feature_bool}': t-statistic = {t_stat_bool:.3f}, p-value = {p_value_ttest:.3g} {'(Significant)' if p_value_ttest < ALPHA else ''}")
            current_bool_test_result.update({'Test': f'T-test (eq_var={equal_var_bool})', 'Statistic': t_stat_bool, 'p_value': p_value_ttest, 'Significant': p_value_ttest < ALPHA})
        except Exception as e_ttest:
            logger.warning(f"  T-test Error for '{feature_bool}': {e_ttest}. Trying Mann-Whitney U.")
            try:
                u_stat_bool, p_value_mw_bool = stats.mannwhitneyu(group_true_bool.dropna(), group_false_bool.dropna(), alternative='two-sided', nan_policy='omit')
                logger.info(f"  Mann-Whitney U Test for '{feature_bool}': U-statistic = {u_stat_bool:.1f}, p-value = {p_value_mw_bool:.3g} {'(Significant)' if p_value_mw_bool < ALPHA else ''}")
                current_bool_test_result.update({'Test': 'Mann-Whitney U', 'Statistic': u_stat_bool, 'p_value': p_value_mw_bool, 'Significant': p_value_mw_bool < ALPHA})
            except Exception as e_mw_bool:
                logger.error(f"  Mann-Whitney U Test Error for '{feature_bool}': {e_mw_bool}", exc_info=True)
        all_bool_test_results.append(current_bool_test_result)

        # Visualization
        plt.figure(figsize=(8, 6))
        sns.boxplot(x=feature_bool, y=target_variable, data=analysis_df_bool, palette='viridis', order=[True, False])
        plt.title(f'{target_variable.replace("_"," ").title()} Distribution by {feature_bool.replace("_"," ").title()}', fontsize=16)
        plt.xlabel(str(feature_bool).replace("_"," ").title(), fontsize=12); plt.ylabel(target_variable.replace("_"," ").title(), fontsize=12)
        plt.tight_layout()
        plot_filename_bool = os.path.join(OUTPUT_DIR, f's3_3_boxplot_{feature_bool}_vs_{target_variable}.png')
        try: plt.savefig(plot_filename_bool, dpi=300); logger.info(f"Box plot saved: {plot_filename_bool}"); plt.close()
        except Exception as e_plot_bool: logger.error(f"Error saving boxplot for {feature_bool}: {e_plot_bool}", exc_info=True)

    if all_bool_test_results:
        bool_test_summary_df = pd.DataFrame(all_bool_test_results)
        logger.info(f"\nSummary of Boolean Feature Analysis vs {target_variable}:\n{bool_test_summary_df.to_string()}")
        bool_test_summary_df.to_csv(os.path.join(OUTPUT_DIR, f"s3_3_boolean_features_vs_{target_variable}_summary.csv"), index=False)

# End of Analysis
logger.info("\n" + "=" * 70)
logger.info("Stage 3.3 Proposal Feature Impact Analysis Complete")
logger.info("=" * 70)
logger.info(f"Results saved in: {OUTPUT_DIR}")
logger.info(f"Log file saved to: {LOG_FILE}")

# Restore original stdout
if 'original_stdout' in locals():
    print(f"\nStage 3.3 analysis complete. Results saved in {OUTPUT_DIR}", file=original_stdout)
else:
    print(f"\nStage 3.3 analysis complete. Results saved in {OUTPUT_DIR}")
