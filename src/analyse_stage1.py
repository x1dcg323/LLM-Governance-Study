"""
LLM-DAO Governance Simulation Exploratory Data Analysis
=================================================================
This script performs comprehensive exploratory data analysis on a preprocessed dataset
of LLM simulated DAO governance decisions, including data integrity checking,
basic descriptive statistics, representativeness assessment, and initial insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import json
import os
import datetime
import sys
from wordcloud import WordCloud
from collections import Counter
import re
import warnings
import logging
import traceback
from nltk.tokenize import WordPunctTokenizer

warnings.filterwarnings('ignore')

WORD_TOKENIZER = WordPunctTokenizer()

# Basic configuration and logging setup
SCRIPT_NAME = "eda_analysis"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

SCORE_MIN = 1
SCORE_MAX = 5
LLM_VOTE_FOR = 'For'
LLM_VOTE_AGAINST = 'Against'
LLM_VOTE_ABSTAIN = 'Abstain'

LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', None)

logger.info(f"--- Exploratory Data Analysis (EDA) Script Started ---")
logger.info(f"Analysis results will be saved to: {OUTPUT_DIR}/")
logger.info(f"Console output is being logged to: {LOG_FILE}")

# Data Loading
PROCESSED_DATA_PATH = 'dataset/analysis_dataset_processed.parquet'

logger.info(f"Loading preprocessed data from: {PROCESSED_DATA_PATH}")
try:
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    logger.info(f"Successfully loaded preprocessed dataset. Shape: {df.shape}")
    logger.info(f"Columns in loaded dataset: {df.columns.tolist()}")
except FileNotFoundError:
    logger.error(f"FATAL: Preprocessed data file '{PROCESSED_DATA_PATH}' not found. Please run the main preprocessing script first.")
    sys.exit(1)
except Exception as e:
    logger.error(f"FATAL: Error loading preprocessed data: {e}", exc_info=True)
    sys.exit(1)

categorical_cols_eda = ['vote', 'persona', 'model', 'real_outcome', 'state', 'new_category']
logger.info(f"Ensuring correct dtypes for categorical columns: {categorical_cols_eda}")
for col in categorical_cols_eda:
    if col in df.columns:
        try:
            df[col] = df[col].astype('category')
        except Exception as e:
            logger.warning(f"Could not convert column '{col}' to category dtype: {e}. It will be treated as object.")
    else:
        logger.warning(f"Categorical column '{col}' not found in the loaded dataset.")

logger.info("=" * 70)
logger.info("Dataset Basic Information (from preprocessed data)")
logger.info("=" * 70)
logger.info(f"Dataset size: {df.shape}")

if 'proposal_id' in df.columns:
    logger.info(f"Number of unique proposals: {df['proposal_id'].nunique()}")
if 'model' in df.columns and df['model'].dtype == 'category':
    logger.info(f"Number of unique models: {df['model'].nunique()}")
    logger.info(f"Models: {', '.join(df['model'].cat.categories)}")
elif 'model' in df.columns:
     logger.info(f"Number of unique models: {df['model'].nunique()}")
     logger.info(f"Models: {', '.join(df['model'].unique())}")

if 'persona' in df.columns and df['persona'].dtype == 'category':
    logger.info(f"Number of unique personas: {df['persona'].nunique()}")
    logger.info(f"Personas: {', '.join(df['persona'].cat.categories)}")
elif 'persona' in df.columns:
    logger.info(f"Number of unique personas: {df['persona'].nunique()}")
    logger.info(f"Personas: {', '.join(df['persona'].unique())}")

# Data Integrity Check (on preprocessed data)
logger.info("\n" + "=" * 70)
logger.info("Data Integrity Check (on preprocessed data)")
logger.info("=" * 70)

logger.info("\nData types of loaded preprocessed data:")
df_types = pd.DataFrame(df.dtypes, columns=['Data Type'])
logger.info(f"\n{df_types.to_string()}")

logger.info("\nMissing value statistics (from preprocessed data):")
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_values,
    'Missing Percentage (%)': missing_percentage.round(2)
})
significant_missing_eda = missing_df[missing_df['Missing Count'] > 0].sort_values(by='Missing Count', ascending=False)
if not significant_missing_eda.empty:
    logger.info(f"Columns with missing values:\n{significant_missing_eda.to_string()}")
    significant_missing_eda.to_csv(os.path.join(OUTPUT_DIR, 'eda_missing_values_in_processed_data.csv'))
    logger.info(f"Missing value report saved to: {os.path.join(OUTPUT_DIR, 'eda_missing_values_in_processed_data.csv')}")
else:
    logger.info("No missing values found in the preprocessed dataset (this is excellent!).")

logger.info("\nValue distributions for key categorical columns:")
for col in categorical_cols_eda:
    if col in df.columns:
        logger.info(f"\nDistribution for '{col}':")
        value_counts = df[col].value_counts(dropna=False)
        logger.info(f"\n{value_counts.to_string()}")
        value_counts.to_csv(os.path.join(OUTPUT_DIR, f'eda_{col}_distribution.csv'))
        logger.info(f"Distribution for '{col}' saved to CSV.")
        
        if not value_counts.empty:
            plt.figure(figsize=(10, max(6, len(value_counts) * 0.5)))
            try:
                sns.barplot(x=value_counts.index.astype(str), y=value_counts.values)
                plt.title(f'{col} Distribution (from processed data)', fontsize=14)
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                plt.savefig(f'{OUTPUT_DIR}/eda_{col}_distribution.png', dpi=300); plt.close()
                logger.info(f"Plot for '{col}' distribution saved.")
            except Exception as e:
                logger.warning(f"Could not plot distribution for '{col}': {e}")
        else:
            logger.info(f"No data to plot for '{col}' distribution.")

logger.info("\nScore range verification (expected 1-5):")
score_columns_found = [col for col in df.columns if col.startswith('score_') and col != 'avg_score' and col != 'score_std' and col != 'score_range']
if score_columns_found:
    score_ranges_verified = {}
    all_scores_valid = True
    for col in score_columns_found:
        min_val, max_val = df[col].min(), df[col].max()
        score_ranges_verified[col] = (min_val, max_val)
        if not (pd.isna(min_val) or (SCORE_MIN <= min_val <= SCORE_MAX and SCORE_MIN <= max_val <= SCORE_MAX)):
            logger.warning(f"VERIFICATION WARNING: Column '{col}' has values outside [1,5] or is all NaN! Min: {min_val}, Max: {max_val}. This should have been handled in preprocessing.")
            all_scores_valid = False
    if all_scores_valid:
        logger.info("All score columns successfully verified to be within [1,5] or NaN.")
    logger.info(f"Verified score ranges:\n{pd.Series(score_ranges_verified).to_string()}")
else:
    logger.info("No 'score_*' columns (excluding derived) found for range verification.")

if 'avg_score' in df.columns and 'vote' in df.columns:
    logger.info("\nChecking for potential inconsistencies between LLM's avg_score and LLM's vote:")
    df_vote_str = df['vote'].astype(str)
    inconsistent_rows = df[((df['avg_score'] >= 4) & (df_vote_str == LLM_VOTE_AGAINST)) |
                           ((df['avg_score'] <= 2) & (df_vote_str == LLM_VOTE_FOR))]
    num_inconsistent = len(inconsistent_rows)
    if num_inconsistent > 0:
        logger.warning(f"Found {num_inconsistent} rows with potentially inconsistent avg_score and vote.")
        logger.warning(f"This represents {num_inconsistent/len(df)*100:.2f}% of the data.")
        inconsistent_rows.to_csv(os.path.join(OUTPUT_DIR, 'eda_score_vote_inconsistencies.csv'), index=False)
        logger.info(f"Details of score-vote inconsistencies saved to CSV.")
    else:
        logger.info("No obvious inconsistencies found between avg_score and vote based on defined thresholds.")
else:
    logger.warning("Cannot check score-vote consistency: 'avg_score' or 'vote' column missing.")

logger.info("\n" + "=" * 70)
logger.info("Basic Descriptive Statistics")
logger.info("=" * 70)

if 'vote' in df.columns:
    vote_dist = df['vote'].value_counts(normalize=True) * 100
    logger.info(f"\nOverall LLM vote distribution (%):\n{vote_dist.to_string()}")
    vote_dist.to_csv(os.path.join(OUTPUT_DIR, 'eda_overall_vote_distribution.csv'))

if 'model' in df.columns and 'vote' in df.columns:
    vbmd = pd.crosstab(df['model'], df['vote'], normalize='index') * 100
    vbmd.to_csv(os.path.join(OUTPUT_DIR, 'eda_vote_distribution_by_model.csv'))
    plt.figure(figsize=(14, 8))
    vbmd.plot(kind='bar', stacked=True, cmap='viridis', ax=plt.gca())
    plt.title('Vote Distribution by Model', fontsize=14)
    plt.xlabel('Model'); plt.ylabel('Percentage (%)')
    plt.xticks(rotation=45, ha='right'); plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/eda_vote_by_model.png', dpi=300)
    plt.close()
    logger.info("Plot for vote distribution by model saved.")

if 'persona' in df.columns and 'vote' in df.columns:
    vote_by_persona_df = pd.crosstab(df['persona'], df['vote'], normalize='index') * 100
    vote_by_persona_df.to_csv(
        os.path.join(OUTPUT_DIR, 'eda_vote_distribution_by_persona.csv')
    )

    logger.info(f"[DEBUG] vote_by_persona_df.shape = {vote_by_persona_df.shape}, empty = {vote_by_persona_df.empty}")

    if vote_by_persona_df.empty:
        logger.warning("[DEBUG] vote_by_persona_df is empty, skipping Figure 1 plotting")
    else:
        plt.figure(figsize=(14, 8))
        vote_by_persona_df.plot(
            kind='bar',
            stacked=True,
            cmap='viridis',
            ax=plt.gca()
        )
        plt.title('', fontsize=16)
        plt.xlabel('Persona', fontsize=12)
        plt.ylabel('Percentage of Votes (%)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Vote Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        fig1_path = os.path.join(
            OUTPUT_DIR,
            'figure1_vote_distribution_by_persona.png'
        )
        plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✅ Figure 1 saved to: {fig1_path}")

if score_columns_found:
    logger.info("\nScore dimension statistics (from processed data):")
    score_stats_df = df[score_columns_found].describe().T
    if not score_stats_df.empty and 'mean' in score_stats_df.columns and 'std' in score_stats_df.columns:
         score_stats_df['CV'] = score_stats_df['std'] / score_stats_df['mean']
    logger.info(f"\n{score_stats_df.to_string()}")
    score_stats_df.to_csv(os.path.join(OUTPUT_DIR, 'eda_score_statistics.csv'))
else:
    logger.info("No score columns found for statistical summary.")

if 'real_outcome' in df.columns:
    logger.info("\nReal proposal outcome distribution:")
    real_outcome_dist_series = df['real_outcome'].value_counts(normalize=True, dropna=False) * 100
    logger.info(f"\n{real_outcome_dist_series.to_string()}")
    real_outcome_dist_series.to_csv(os.path.join(OUTPUT_DIR, 'eda_real_outcome_distribution.csv'))
else:
    logger.warning("Skipping real outcome distribution: 'real_outcome' column missing.")

logger.info("\nLLM vote agreement with real outcomes (using precalculated 'agreement_numeric'):")
if 'agreement_numeric' in df.columns:
    df_agreement_analysis = df.dropna(subset=['agreement_numeric'])
    if not df_agreement_analysis.empty:
        overall_agreement_rate = df_agreement_analysis['agreement_numeric'].mean() * 100
        logger.info(f"Overall agreement rate (excluding Abstain & non-binary real_outcomes): {overall_agreement_rate:.2f}% (N={len(df_agreement_analysis)})")
        pd.Series({'Overall Agreement Rate (%)': overall_agreement_rate, 'N_for_agreement_calc': len(df_agreement_analysis)}).to_csv(os.path.join(OUTPUT_DIR, 'eda_overall_agreement_rate.csv'))

        if 'model' in df_agreement_analysis.columns:
            agreement_by_model = df_agreement_analysis.groupby('model')['agreement_numeric'].agg(['mean', 'count'])
            agreement_by_model['mean'] *= 100
            agreement_by_model.rename(columns={'mean': 'Agreement Rate (%)', 'count': 'N'}, inplace=True)
            logger.info(f"\nAgreement rate by model (%):\n{agreement_by_model.sort_values('Agreement Rate (%)', ascending=False).to_string()}")
            agreement_by_model.to_csv(os.path.join(OUTPUT_DIR, 'eda_agreement_by_model.csv'))
            if not agreement_by_model.empty:
                plt.figure(figsize=(12, 6)); agreement_by_model['Agreement Rate (%)'].sort_values().plot(kind='barh');
                plt.title('Agreement Rate with Real Outcomes by Model', fontsize=14); plt.xlabel('Agreement Rate (%)', fontsize=12);
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/eda_model_agreement_rates.png', dpi=300); plt.close()

        if 'persona' in df_agreement_analysis.columns:
            agreement_by_persona = df_agreement_analysis.groupby('persona')['agreement_numeric'].agg(['mean', 'count'])
            agreement_by_persona['mean'] *= 100
            agreement_by_persona.rename(columns={'mean': 'Agreement Rate (%)', 'count': 'N'}, inplace=True)
            logger.info(f"\nAgreement rate by persona (%):\n{agreement_by_persona.sort_values('Agreement Rate (%)', ascending=False).to_string()}")
            agreement_by_persona.to_csv(os.path.join(OUTPUT_DIR, 'eda_agreement_by_persona.csv'))
            if not agreement_by_persona.empty:
                plt.figure(figsize=(12, 6)); agreement_by_persona['Agreement Rate (%)'].sort_values().plot(kind='barh');
                plt.title('Agreement Rate with Real Outcomes by Persona (Figure 2)', fontsize=14); plt.xlabel('Agreement Rate (%)', fontsize=12);
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/eda_persona_agreement_rates.png', dpi=300); plt.close()

        if 'model' in df_agreement_analysis.columns and 'persona' in df_agreement_analysis.columns:
            agreement_by_model_persona = df_agreement_analysis.groupby(['model', 'persona'])['agreement_numeric'].mean().unstack() * 100
            logger.info(f"\nAgreement rate by model-persona combination (%):\n{agreement_by_model_persona.to_string()}")
            agreement_by_model_persona.to_csv(os.path.join(OUTPUT_DIR, 'eda_agreement_by_model_persona.csv'))
            if not agreement_by_model_persona.empty:
                plt.figure(figsize=(14, 10)); sns.heatmap(agreement_by_model_persona, annot=True, fmt='.1f', cmap='RdYlGn', vmin=0, vmax=100);
                plt.title('', fontsize=14);
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/eda_model_persona_agreement_heatmap.png', dpi=300); plt.close()
    else:
        logger.warning("No valid data for agreement analysis after dropping NaNs from 'agreement_numeric'.")
else:
    logger.warning("Skipping LLM vote agreement analysis: 'agreement_numeric' column missing in processed data.")

# Dataset Representativeness Assessment
logger.info("\n" + "=" * 70)
logger.info("Dataset Representativeness Assessment")
logger.info("=" * 70)

if 'proposal_id' in df.columns:
    proposal_ids = sorted(df['proposal_id'].astype(str).unique())
    proposal_id_numbers = []
    for pid_str in proposal_ids:
        try:
            proposal_id_numbers.append(int(pid_str))
        except ValueError:
            logger.debug(f"Non-integer proposal_id found and skipped for range calculation: {pid_str}")
            continue

if 'td_current_date' in df.columns:
    if not pd.api.types.is_datetime64_any_dtype(df['td_current_date']):
        df['td_current_date'] = pd.to_datetime(df['td_current_date'], errors='coerce')
    if df['td_current_date'].notna().any():
        df['year_month'] = df['td_current_date'].dt.to_period('M')
        time_coverage = df.groupby('year_month')['proposal_id'].nunique().sort_index()
        logger.info(f"\nProposal count by month:\n{time_coverage.to_string()}")
        time_coverage.to_csv(os.path.join(OUTPUT_DIR, 'eda_proposal_time_distribution.csv'))
    else:
        logger.warning("No valid dates in 'td_current_date' for time distribution analysis.")

if 'new_category' in df.columns:
    category_counts = df.groupby('new_category')['proposal_id'].nunique().sort_values(ascending=False)
    logger.info(f"\nProposal category distribution (unique proposals per category):\n{category_counts.to_string()}")
    category_counts.to_csv(os.path.join(OUTPUT_DIR, 'eda_proposal_category_distribution.csv'))

if 'model' in df.columns and 'persona' in df.columns:
    model_persona_counts = pd.crosstab(df['model'], df['persona'])
    logger.info(f"\nModel-persona combination distribution (simulation runs):\n{model_persona_counts.to_string()}")
    model_persona_counts.to_csv(os.path.join(OUTPUT_DIR, 'eda_model_persona_simulation_counts.csv'))

if 'total_value_eth' in df.columns:
    df['total_value_eth'] = pd.to_numeric(df['total_value_eth'], errors='coerce')
    eth_value_stats = df['total_value_eth'].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).dropna()
    logger.info(f"\nETH request amount statistics:\n{eth_value_stats.to_string()}")
    eth_value_stats.to_csv(os.path.join(OUTPUT_DIR, 'eda_eth_request_stats.csv'))

# Initial Data Insights (using processed data)
logger.info("\n" + "=" * 70)
logger.info("Initial Data Insights (using processed data)")
logger.info("=" * 70)

if 'vote' in df.columns and 'model' in df.columns:
    df['llm_vote_numeric_for_analysis'] = df['vote'].astype(str).map({LLM_VOTE_FOR: 1, LLM_VOTE_AGAINST: 0, LLM_VOTE_ABSTAIN: 0.5}).fillna(0.5)

    proposal_model_votes_pivot = pd.pivot_table(
        df, index='proposal_id', columns='model',
        values='llm_vote_numeric_for_analysis', aggfunc='mean'
    )
    if not proposal_model_votes_pivot.empty:
        model_voting_correlation = proposal_model_votes_pivot.corr()
        logger.info(f"\nVoting pattern correlation between models (based on mean persona vote per proposal):\n{model_voting_correlation.to_string()}")
        model_voting_correlation.to_csv(os.path.join(OUTPUT_DIR, 'eda_model_voting_correlation.csv'))
else:
    logger.warning("Skipping model behavior analysis: 'vote' or 'model' column missing.")

if score_columns_found and 'model' in df.columns:
    model_avg_scores = df.groupby('model')[score_columns_found].mean()
    logger.info(f"\nAverage scores by model across dimensions:\n{model_avg_scores.to_string()}")
    model_avg_scores.to_csv(os.path.join(OUTPUT_DIR, 'eda_model_average_scores.csv'))
else:
    logger.warning("Skipping model scoring pattern analysis: score columns or 'model' column missing.")

if score_columns_found and 'persona' in df.columns:
    persona_avg_scores = df.groupby('persona')[score_columns_found].mean()
    logger.info(f"\nAverage scores by persona across dimensions:\n{persona_avg_scores.to_string()}")
    persona_avg_scores.to_csv(os.path.join(OUTPUT_DIR, 'eda_persona_average_scores.csv'))
else:
     logger.warning("Skipping persona scoring pattern analysis: score columns or 'persona' column missing.")

if 'persona' in df.columns and 'vote' in df.columns:
    persona_vote_crosstab = pd.crosstab(df['persona'], df['vote'])
    logger.info(f"\nPersona-vote relationship (crosstab):\n{persona_vote_crosstab.to_string()}")
    persona_vote_crosstab.to_csv(os.path.join(OUTPUT_DIR, 'eda_persona_vote_crosstab.csv'))
    try:
        if persona_vote_crosstab.shape[0] > 1 and persona_vote_crosstab.shape[1] > 1:
            chi2, p, dof, expected = stats.chi2_contingency(persona_vote_crosstab)
            logger.info(f"Chi-square test for persona-vote relationship: chi2={chi2:.2f}, p={p:.4g}, dof={dof}")
        else:
            logger.warning("Skipping Chi-square test for persona-vote: table too small.")
    except Exception as e:
        logger.error(f"Chi-square test error for persona-vote: {e}", exc_info=True)
else:
    logger.warning("Skipping persona-vote relationship analysis: 'persona' or 'vote' column missing.")

if 'reason' in df.columns:
    df['reason_length_char'] = df['reason'].astype(str).str.len()
    df['reason_word_count'] = df['reason'].astype(str).apply(lambda x: len(WORD_TOKENIZER.tokenize(x)) if pd.notna(x) and x.strip() else 0)

    if 'model' in df.columns and 'persona' in df.columns:
        reason_length_stats_model_persona = df.groupby(['model', 'persona'])['reason_length_char'].mean().unstack()
        logger.info(f"\nAverage reasoning character length by model-persona combination:\n{reason_length_stats_model_persona.to_string()}")
        reason_length_stats_model_persona.to_csv(os.path.join(OUTPUT_DIR, 'eda_reason_char_length_by_model_persona.csv'))

    if 'persona' in df.columns:
        reason_word_count_by_persona = df.groupby('persona')['reason_word_count'].agg(['mean', 'median', 'std'])
        logger.info(f"\nReasoning word count stats by persona:\n{reason_word_count_by_persona.to_string()}")
        reason_word_count_by_persona.to_csv(os.path.join(OUTPUT_DIR, 'eda_reason_word_count_by_persona.csv'))
else:
    logger.warning("Skipping reasoning text analysis: 'reason' column missing.")

# Results Summary
logger.info("\n" + "=" * 70)
logger.info("Exploratory Data Analysis Summary")
logger.info("=" * 70)

if 'overall_agreement_rate' in locals():
    logger.info(f"1. Overall LLM-Reality Agreement Rate (for comparable cases): {overall_agreement_rate:.2f}%")

num_plots = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.png')])
num_csv = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')])
logger.info(f"Generated {num_plots} visualization charts and {num_csv} CSV files in {OUTPUT_DIR}/ directory.")

logger.info(f"EDA Script Finished. All outputs in: {OUTPUT_DIR}/")
logger.info(f"Full console output logged to: {LOG_FILE}")