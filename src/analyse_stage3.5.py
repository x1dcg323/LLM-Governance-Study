"""
LLM-DAO Governance Simulation: P7 Deep Dive Analysis
====================================================
Analyzes P7's voting/scoring patterns and compares them to other personas,
using the preprocessed dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import datetime
import sys
import warnings
from scipy import stats
import logging
import traceback

warnings.filterwarnings('ignore')

# Basic Configuration
SCRIPT_NAME = "stage_p7_deep_dive"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')

# Create output directory
try:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"P7 Deep Dive Analysis results will be saved to: {OUTPUT_DIR}/")
except Exception as e:
    print(f"CRITICAL: Could not create output directory {OUTPUT_DIR}. Error: {e}")
    sys.exit(1)

# Setup Logging
LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')
original_stdout = sys.stdout

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s',
    handlers=[logging.FileHandler(LOG_FILE, encoding='utf-8'), logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_colwidth', None)
sns.set(style="whitegrid")
plt.style.use('seaborn-v0_8-pastel')

logger.info(f"--- P7 Deep Dive: Behavior & Comparison Analysis Script Started ---")
logger.info(f"Output directory: {OUTPUT_DIR}")
logger.info(f"Log file: {LOG_FILE}")

# Configuration
PROCESSED_DATA_PATH = 'dataset/analysis_dataset_processed.parquet'
if not os.path.exists(PROCESSED_DATA_PATH):
    fallback_dataset = os.path.join('results', 'processed_data', os.path.basename(PROCESSED_DATA_PATH))
    if os.path.exists(fallback_dataset):
        PROCESSED_DATA_PATH = fallback_dataset
P7_PERSONA_NAME = 'P7_Rational_AI_Governor'
ALPHA_P7 = 0.05

# 1. Data Loading
logger.info("=" * 70)
logger.info("1. Loading Preprocessed Data")
logger.info("=" * 70)
try:
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    logger.info(f"Successfully loaded preprocessed dataset. Shape: {df.shape}")
    logger.info(f"Input data file used: {PROCESSED_DATA_PATH}")
except FileNotFoundError:
    logger.error(f"FATAL Error: Preprocessed data file '{PROCESSED_DATA_PATH}' not found.")
    sys.exit(1)
except Exception as e:
    logger.error(f"FATAL Error loading preprocessed dataset: {e}", exc_info=True)
    sys.exit(1)

# 2. Data Preparation
logger.info("\n" + "=" * 70)
logger.info("2. Data Preparation for P7 Analysis")
logger.info("=" * 70)

# Ensure categorical columns are category type
for col_p7_cat in ['vote', 'persona', 'model']:
    if col_p7_cat in df.columns:
        if df[col_p7_cat].isnull().any() and df[col_p7_cat].dtype != 'category':
            df[col_p7_cat] = df[col_p7_cat].astype(str).astype('category')
        elif df[col_p7_cat].dtype != 'category':
            df[col_p7_cat] = df[col_p7_cat].astype('category')

# Get score columns
score_columns_p7 = [col for col in df.columns if col.startswith('score_') and col != 'avg_score']
if not score_columns_p7:
    logger.warning("No primary 'score_*' columns found for P7 analysis.")
else:
    logger.info(f"Using primary score columns for P7 analysis: {score_columns_p7}")

if 'avg_score' not in df.columns and score_columns_p7:
    logger.warning("'avg_score' not found, recalculating for P7 analysis.")
    df['avg_score'] = df[score_columns_p7].mean(axis=1)

# Create vote_numeric_binary for correlation analysis
if 'vote' in df.columns:
    df['vote_numeric_binary'] = df['vote'].astype(str).map({'For': 1, 'Against': 0, 'Abstain': np.nan})
    logger.info("Created 'vote_numeric_binary' (1=For, 0=Against, NaN=Abstain) for P7 score-vote correlation.")
else:
    logger.error("FATAL: 'vote' column missing. Cannot create 'vote_numeric_binary'.")
    df['vote_numeric_binary'] = np.nan

# Filter data for Persona P7
if 'persona' not in df.columns or P7_PERSONA_NAME not in df['persona'].cat.categories:
    logger.error(f"FATAL: Persona '{P7_PERSONA_NAME}' not found in 'persona' column categories or column missing. Cannot proceed.")
    sys.exit(1)

p7_df = df[df['persona'] == P7_PERSONA_NAME].copy()
if p7_df.empty:
    logger.error(f"Error: No data found for Persona P7 ('{P7_PERSONA_NAME}'). Cannot proceed with P7 specific analysis.")
else:
    logger.info(f"Filtered data for P7 ('{P7_PERSONA_NAME}'). Shape: {p7_df.shape}")

# 3. Analysis: P7 Voting & Scoring Patterns
logger.info("\n" + "=" * 70)
logger.info(f"3. {P7_PERSONA_NAME} Voting & Scoring Patterns")
logger.info("=" * 70)

if not p7_df.empty:
    # 3.1 P7 Vote Distribution
    logger.info(f"\n{P7_PERSONA_NAME} Vote Distribution:")
    p7_vote_dist_series = p7_df['vote'].value_counts(normalize=True, dropna=False).sort_index() * 100
    p7_vote_dist_df = p7_vote_dist_series.reset_index()
    p7_vote_dist_df.columns = ['Vote', 'Percentage (%)']
    logger.info(f"\n{p7_vote_dist_df.to_string(index=False, float_format='%.2f')}")
    p7_vote_dist_df.to_csv(os.path.join(OUTPUT_DIR, "p7_vote_distribution.csv"), index=False)

    plt.figure(figsize=(8, 5))
    vote_order_p7 = ['Against', 'Abstain', 'For']
    p7_vote_dist_series_plot = p7_vote_dist_series.reindex(vote_order_p7, fill_value=0)
    colors_p7 = {'For': 'green', 'Against': 'red', 'Abstain': 'grey'}
    bar_colors = [colors_p7.get(vote_type, 'blue') for vote_type in p7_vote_dist_series_plot.index]
    p7_vote_dist_series_plot.plot(kind='bar', color=bar_colors)
    plt.title(f'{P7_PERSONA_NAME} Vote Distribution', fontsize=14)
    plt.ylabel('Percentage (%)', fontsize=12)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plot_filename_p7_vote_dist = os.path.join(OUTPUT_DIR, 'p7_vote_distribution.png')
    try:
        plt.savefig(plot_filename_p7_vote_dist, dpi=300)
        logger.info(f"P7 vote distribution plot saved: {plot_filename_p7_vote_dist}")
        plt.close()
    except Exception as e_plot_p7vd:
        logger.error(f"Error saving P7 vote distribution plot: {e_plot_p7vd}", exc_info=True)

    # 3.2 P7 Scoring Statistics
    if score_columns_p7:
        logger.info(f"\n{P7_PERSONA_NAME} Scoring Statistics:")
        p7_score_stats_df = p7_df[score_columns_p7].agg(['mean', 'median', 'std', 'min', 'max']).T
        logger.info(f"\n{p7_score_stats_df.to_string(float_format='%.3f')}")
        p7_score_stats_df.to_csv(os.path.join(OUTPUT_DIR, "p7_scoring_statistics.csv"))

        plt.figure(figsize=(12, 7))
        p7_scores_melted_df = pd.melt(p7_df[score_columns_p7], var_name='Score Dimension', value_name='Score')
        sns.violinplot(x='Score Dimension', y='Score', data=p7_scores_melted_df, palette='viridis', inner='box')
        plt.title(f'{P7_PERSONA_NAME} Score Distribution by Dimension', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.xlabel('Score Dimension', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.tight_layout()
        plot_filename_p7_score_dist = os.path.join(OUTPUT_DIR, 'p7_score_distributions.png')
        try:
            plt.savefig(plot_filename_p7_score_dist, dpi=300)
            logger.info(f"P7 score distribution plot saved: {plot_filename_p7_score_dist}")
            plt.close()
        except Exception as e_plot_p7sd:
            logger.error(f"Error saving P7 score distribution plot: {e_plot_p7sd}", exc_info=True)
    else:
        logger.warning("No score columns available for P7 scoring statistics.")

    # 3.3 P7 Score-Vote Correlation
    logger.info(f"\n{P7_PERSONA_NAME} Score-Vote Correlation (Spearman's Rho with binary vote For=1, Against=0):")
    p7_score_vote_corr_results = {}
    p7_corr_analysis_df = p7_df.dropna(subset=['vote_numeric_binary'] + score_columns_p7 + 
                                      (['avg_score'] if 'avg_score' in p7_df.columns else []))
    
    if len(p7_corr_analysis_df) > 2 and p7_corr_analysis_df['vote_numeric_binary'].nunique() > 1:
        cols_for_p7_corr = score_columns_p7[:]
        if 'avg_score' in p7_corr_analysis_df.columns:
            cols_for_p7_corr.append('avg_score')

        for col_p7c in cols_for_p7_corr:
            if col_p7c in p7_corr_analysis_df.columns and p7_corr_analysis_df[col_p7c].nunique(dropna=True) > 1:
                try:
                    corr_p7, p_val_p7 = stats.spearmanr(p7_corr_analysis_df[col_p7c], 
                                                       p7_corr_analysis_df['vote_numeric_binary'], 
                                                       nan_policy='omit')
                    p7_score_vote_corr_results[col_p7c] = {'correlation_rho': corr_p7, 'p_value': p_val_p7}
                    significance = '(Significant at ALPHA=' + str(ALPHA_P7) + ')' if p_val_p7 < ALPHA_P7 else ''
                    logger.info(f"- {col_p7c}: rho={corr_p7:.3f}, p={p_val_p7:.3g} {significance}")
                except Exception as e_p7c:
                    logger.error(f"- {col_p7c}: Error calculating correlation: {e_p7c}", exc_info=True)
                    p7_score_vote_corr_results[col_p7c] = {'correlation_rho': np.nan, 'p_value': np.nan}
            else:
                logger.warning(f"- {col_p7c}: Skipping correlation due to insufficient data or variance in P7 data.")
                p7_score_vote_corr_results[col_p7c] = {'correlation_rho': np.nan, 'p_value': np.nan}
        
        if p7_score_vote_corr_results:
            p7_corr_summary_df = pd.DataFrame(p7_score_vote_corr_results).T.sort_values('correlation_rho', key=abs, ascending=False)
            logger.info(f"\n{P7_PERSONA_NAME} Sorted Score-Vote Correlations:\n{p7_corr_summary_df.to_string(float_format='%.3f')}")
            p7_corr_summary_df.to_csv(os.path.join(OUTPUT_DIR, "p7_score_vote_correlations.csv"))
        else:
            logger.warning("No score-vote correlations calculated for P7.")
    else:
        logger.warning("Not enough valid data points or vote variance to calculate score-vote correlations for P7.")
else:
    logger.warning(f"No data for {P7_PERSONA_NAME}, skipping P7-specific voting and scoring pattern analysis.")

# 4. Analysis: P7 Comparison with Other Personas
logger.info("\n" + "=" * 70)
logger.info(f"4. {P7_PERSONA_NAME} Comparison with Other Personas")
logger.info("=" * 70)

if 'persona' not in df.columns or df['persona'].nunique() < 2:
    logger.warning("Not enough personas or 'persona' column missing. Skipping P7 comparison.")
else:
    personas_list_p7comp = df['persona'].cat.categories.tolist()
    
    logger.info(f"\n{P7_PERSONA_NAME} Pairwise Vote Agreement (vs. Others):")
    p7_pairwise_agreement_results = {}
    try:
        if 'proposal_id' in df.columns and 'model' in df.columns and 'vote' in df.columns:
            vote_pivot_p7comp_cat = df.pivot_table(index=['proposal_id', 'model'], columns='persona', 
                                                  values='vote', aggfunc='first')
            
            # Convert to string and handle missing values
            vote_pivot_p7comp = vote_pivot_p7comp_cat.astype(str)
            vote_pivot_p7comp = vote_pivot_p7comp.replace({pd.NA: 'MissingVoteValue', 
                                                         'nan': 'MissingVoteValue', 
                                                         '<NA>': 'MissingVoteValue'}).fillna('MissingVoteValue')

            if P7_PERSONA_NAME in vote_pivot_p7comp.columns:
                for other_persona in personas_list_p7comp:
                    if other_persona != P7_PERSONA_NAME and other_persona in vote_pivot_p7comp.columns:
                        valid_comparison_mask = (vote_pivot_p7comp[P7_PERSONA_NAME] != 'MissingVoteValue') & \
                                              (vote_pivot_p7comp[other_persona] != 'MissingVoteValue')
                        if valid_comparison_mask.sum() > 0:
                            agreement_val_p7 = (vote_pivot_p7comp.loc[valid_comparison_mask, P7_PERSONA_NAME] == \
                                             vote_pivot_p7comp.loc[valid_comparison_mask, other_persona]).mean()
                            p7_pairwise_agreement_results[other_persona] = agreement_val_p7
                            logger.info(f"- Agreement with {other_persona}: {agreement_val_p7:.3f} (N={valid_comparison_mask.sum()})")
                        else: 
                            p7_pairwise_agreement_results[other_persona] = np.nan
                            logger.info(f"- Agreement with {other_persona}: Not enough comparable data points.")
                
                if p7_pairwise_agreement_results:
                    p7_agreement_series_df = pd.Series(p7_pairwise_agreement_results).sort_values(ascending=False).reset_index()
                    p7_agreement_series_df.columns = ['Compared_Persona', 'Agreement_Rate_With_P7']
                    logger.info(f"\nSorted Agreement Rates with {P7_PERSONA_NAME}:\n{p7_agreement_series_df.to_string(index=False, float_format='%.3f')}")
                    p7_agreement_series_df.to_csv(os.path.join(OUTPUT_DIR, "p7_pairwise_vote_agreement.csv"), index=False)

                    plt.figure(figsize=(10, 6))
                    sns.barplot(x='Agreement_Rate_With_P7', y='Compared_Persona', 
                              data=p7_agreement_series_df, palette='coolwarm_r', orient='h')
                    plt.title(f'Pairwise Vote Agreement Rate with {P7_PERSONA_NAME}', fontsize=14)
                    plt.xlabel('Agreement Rate', fontsize=12)
                    plt.ylabel('Compared Persona', fontsize=12)
                    plt.xlim(0,1)
                    plt.tight_layout()
                    plot_filename_p7_pair_agree = os.path.join(OUTPUT_DIR, 'p7_pairwise_agreement_barplot.png')
                    try:
                        plt.savefig(plot_filename_p7_pair_agree, dpi=300)
                        logger.info(f"P7 pairwise agreement plot saved: {plot_filename_p7_pair_agree}")
                        plt.close()
                    except Exception as e:
                        logger.error(f"Error saving P7 pairwise agreement plot: {e}", exc_info=True)

            else: 
                logger.warning(f"{P7_PERSONA_NAME} column not found in vote_pivot_p7comp after type conversion and fillna. Check column names and data.")
        else: 
            logger.warning("Missing key columns ('proposal_id', 'model', 'vote') for P7 pairwise vote agreement pivot.")
    except Exception as e_p7a: 
        logger.error(f"Error calculating P7 pairwise vote agreement: {e_p7a}", exc_info=True)

    # 4.2 P7 Average Score Difference vs. Other Personas
    logger.info(f"\n{P7_PERSONA_NAME} Average Score Difference (vs. Others):")
    p7_score_diffs_results = {}
    if not score_columns_p7:
        logger.warning("No score columns to compare for P7 vs Others.")
    else:
        try:
            # Ensure score columns are numeric before pivoting
            for col_sc_p7d in score_columns_p7:
                df[col_sc_p7d] = pd.to_numeric(df[col_sc_p7d], errors='coerce')
            
            # Pivot scores by persona
            score_pivot_p7comp = df.pivot_table(index=['proposal_id', 'model'], columns='persona', values=score_columns_p7)
            
            if ('score_alignment_ethos_mission', P7_PERSONA_NAME) in score_pivot_p7comp.columns:
                p7_scores_df = score_pivot_p7comp.xs(P7_PERSONA_NAME, level='persona', axis=1)
                
                for other_persona_sd in personas_list_p7comp:
                    if other_persona_sd != P7_PERSONA_NAME and \
                       any((sc, other_persona_sd) in score_pivot_p7comp.columns for sc in score_columns_p7):
                        
                        other_scores_df = score_pivot_p7comp.xs(other_persona_sd, level='persona', axis=1)
                        p7_aligned_sd, other_aligned_sd = p7_scores_df.align(other_scores_df, join='inner', axis=0)
                        p7_aligned_sd, other_aligned_sd = p7_aligned_sd.align(other_aligned_sd, join='inner', axis=1)

                        if not p7_aligned_sd.empty and not other_aligned_sd.empty:
                            diff_scores = (p7_aligned_sd - other_aligned_sd).mean()
                            p7_score_diffs_results[other_persona_sd] = diff_scores
                            logger.info(f"\nAverage Score Difference ({P7_PERSONA_NAME} - {other_persona_sd}):\n{diff_scores.to_string(float_format='%.3f')}")
                        else:
                            logger.info(f"\nNo common data points or score columns for comparison between {P7_PERSONA_NAME} and {other_persona_sd}.")
                    elif other_persona_sd != P7_PERSONA_NAME:
                        logger.info(f"\nPersona {other_persona_sd} not found in score_pivot_p7comp columns for score difference.")
                
                if p7_score_diffs_results:
                    p7_score_diff_summary_df = pd.DataFrame(p7_score_diffs_results)
                    logger.info(f"\nSummary of Average Score Differences ({P7_PERSONA_NAME} - Other Personas):\n{p7_score_diff_summary_df.to_string(float_format='%.3f')}")
                    p7_score_diff_summary_df.to_csv(os.path.join(OUTPUT_DIR, "p7_average_score_differences.csv"))

                    plt.figure(figsize=(max(10, len(p7_score_diff_summary_df.columns)*1.5), 7))
                    sns.heatmap(p7_score_diff_summary_df, annot=True, fmt=".2f", cmap="coolwarm_r", 
                              center=0, annot_kws={"size":9})
                    plt.title(f'Average Score Difference ({P7_PERSONA_NAME} minus Other Persona)', fontsize=16)
                    plt.ylabel('Score Dimension', fontsize=12)
                    plt.xlabel('Compared Persona', fontsize=12)
                    plt.xticks(rotation=45, ha='right')
                    plt.yticks(rotation=0)
                    plt.tight_layout()
                    plot_filename_p7_score_diff = os.path.join(OUTPUT_DIR, 'p7_score_difference_heatmap.png')
                    try:
                        plt.savefig(plot_filename_p7_score_diff, dpi=300)
                        logger.info(f"P7 score difference heatmap saved: {plot_filename_p7_score_diff}")
                        plt.close()
                    except Exception as e_plot_p7sdh:
                        logger.error(f"Error saving P7 score difference heatmap: {e_plot_p7sdh}", exc_info=True)
                else:
                    logger.warning(f"Could not calculate any score differences for {P7_PERSONA_NAME} vs others.")
            else:
                logger.warning(f"{P7_PERSONA_NAME} scores not found in score_pivot_p7comp. Cannot calculate score differences.")
        except KeyError as ke_p7sd:
            logger.error(f"KeyError in P7 average score difference: {ke_p7sd}", exc_info=True)
        except Exception as e_p7sd:
            logger.error(f"Error calculating P7 average score difference: {e_p7sd}", exc_info=True)

# End of Analysis
logger.info("\n" + "=" * 70)
logger.info("P7 Deep Dive (Behavior & Comparison) Complete")
logger.info("=" * 70)
logger.info(f"Results saved in: {OUTPUT_DIR}")
logger.info(f"Log file saved to: {LOG_FILE}")

# Restore original stdout
if 'original_stdout' in locals() and original_stdout is not None:
    current_stdout_p7 = sys.stdout
    if hasattr(current_stdout_p7, 'close') and hasattr(current_stdout_p7, 'log'):
        current_stdout_p7.close()
    sys.stdout = original_stdout
    print(f"\nP7 Deep Dive analysis complete. Results saved in {OUTPUT_DIR}")
else:
    print(f"\nP7 Deep Dive analysis complete. Results saved in {OUTPUT_DIR}")