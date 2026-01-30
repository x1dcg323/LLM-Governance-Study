"""
LLM-DAO Governance Simulation Stage 2 Analysis
=========================================================
This script performs multidimensional exploratory analysis on a preprocessed DAO governance
simulation dataset, focusing on voting patterns, score dimensions, model performance,
and persona behavior.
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
import re
from wordcloud import WordCloud # type: ignore
from collections import Counter
from itertools import combinations
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, matthews_corrcoef
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import WordPunctTokenizer
import warnings
import logging # Using standard logging module
import traceback

warnings.filterwarnings('ignore')

WORD_TOKENIZER = WordPunctTokenizer()

# --- 0. Setup and Configuration ---
SCRIPT_NAME = "stage2_multidimensional_analysis"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results' # Main output directory
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')
SCORE_MIN = 1
SCORE_MAX = 5
LLM_VOTE_FOR = 'For' 
LLM_VOTE_AGAINST = 'Against'
LLM_VOTE_ABSTAIN = 'Abstain'
REAL_OUTCOME_POSITIVE_LABEL_S2 = 'Passed' # Consistent with preprocessing script
REAL_OUTCOME_NEGATIVE_LABEL_S2 = 'Failed'  # Consistent with preprocessing script
VALID_REAL_OUTCOMES = [REAL_OUTCOME_POSITIVE_LABEL_S2, REAL_OUTCOME_NEGATIVE_LABEL_S2] #

# Remove previous log handlers if the script might be re-imported or executed
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s', # Added funcName and lineno
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Pandas display options for non-truncated output to log
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000) # Increased width for wider tables
pd.set_option('display.max_colwidth', None)


# Matplotlib style
sns.set(style="whitegrid")
plt.style.use('seaborn-v0_8-pastel')

logger.info(f"--- Stage 2: Multidimensional Exploratory Analysis Script Started ---")
logger.info(f"Analysis results will be saved to: {OUTPUT_DIR}/")
logger.info(f"Console output is being logged to: {LOG_FILE}")

# --- NLTK Resource Downloads ---
nltk_data_needed = ['vader_lexicon', 'punkt', 'stopwords']
# For NLTK < 3.7, resource names might be different (e.g., 'corpora/vader_lexicon')
# For NLTK >= 3.7, it's usually just the resource name.
# Using a robust way to check based on common NLTK directory structures.
def check_and_download_nltk(resource_name, resource_type='tokenizers'):
    try:
        if resource_type == 'sentiment':
             nltk.data.find(f'sentiment/{resource_name}.zip') # vader_lexicon specific
        elif resource_type == 'corpora':
             nltk.data.find(f'corpora/{resource_name}.zip') # or just resource_name for some
             nltk.data.find(f'corpora/{resource_name}')
        else: # tokenizers
             nltk.data.find(f'tokenizers/{resource_name}')
        logger.info(f"NLTK resource '{resource_name}' found.")
    except LookupError:
        logger.info(f"NLTK resource '{resource_name}' not found. Downloading...")
        try:
            nltk.download(resource_name, quiet=False) # Set quiet=False to see download progress
            logger.info(f"NLTK resource '{resource_name}' downloaded successfully.")
        except Exception as e:
            logger.error(f"Error downloading NLTK resource '{resource_name}': {e}. Some text analyses might fail.", exc_info=True)

check_and_download_nltk('vader_lexicon', 'sentiment')
check_and_download_nltk('punkt', 'tokenizers')
check_and_download_nltk('stopwords', 'corpora')


# --- 1. Data Loading ---
PROCESSED_DATA_PATH = 'dataset/analysis_dataset_processed.parquet' # Use the preprocessed dataset
logger.info(f"Loading preprocessed data from: {PROCESSED_DATA_PATH}")
try:
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    logger.info(f"Successfully loaded preprocessed dataset. Shape: {df.shape}")
    logger.info(f"Input data file used: {PROCESSED_DATA_PATH}")
    logger.info(f"Columns in loaded dataset: {df.columns.tolist()}")
except FileNotFoundError:
    logger.error(f"FATAL: Preprocessed data file '{PROCESSED_DATA_PATH}' not found. Please run the main preprocessing script first.")
    sys.exit(1)
except Exception as e:
    logger.error(f"FATAL: Error loading preprocessed data: {e}", exc_info=True)
    sys.exit(1)

# --- Ensure correct data types for categorical columns after loading Parquet ---
categorical_cols_s2 = ['vote', 'persona', 'model', 'real_outcome', 'state', 'new_category']
logger.info(f"Ensuring correct dtypes for categorical columns: {categorical_cols_s2}")
for col in categorical_cols_s2:
    if col in df.columns:
        try:
            # If column contains NaN, astype('category') might fail if NaNs are not in categories.
            # Handle this by first filling NaNs if they represent a specific category or converting to string.
            if df[col].isnull().any():
                logger.warning(f"Column '{col}' contains NaNs. Converting to string before category for robustness.")
                df[col] = df[col].astype(str).astype('category') # Convert to string then category
            else:
                df[col] = df[col].astype('category')
        except Exception as e:
            logger.warning(f"Could not convert column '{col}' to category dtype: {e}. It will be treated as object.")
    else:
        logger.warning(f"Categorical column '{col}' not found in the loaded dataset.")

# Ensure date columns are datetime
if 'td_current_date' in df.columns:
    if not pd.api.types.is_datetime64_any_dtype(df['td_current_date']):
        df['td_current_date'] = pd.to_datetime(df['td_current_date'], errors='coerce')
        logger.info("Converted 'td_current_date' to datetime objects.")
    if df['td_current_date'].isnull().any():
        logger.warning(f"'td_current_date' contains {df['td_current_date'].isnull().sum()} NaT values after conversion.")

# Define score columns (these should be present and imputed from preprocessed data)
# Exclude avg_score if it's already present or will be handled separately
score_columns = [col for col in df.columns if col.startswith('score_') and col not in ['avg_score', 'score_std', 'score_range']]
if not score_columns:
    logger.warning("No primary 'score_*' columns (excluding derived) found in the dataset.")
else:
    logger.info(f"Using primary score columns: {score_columns}")

# Ensure 'avg_score' exists, recalculate if not (though it should be in preprocessed data)
if 'avg_score' not in df.columns and score_columns:
    logger.warning("'avg_score' not found in processed data, recalculating from primary score columns.")
    df['avg_score'] = df[score_columns].mean(axis=1)
elif 'avg_score' in df.columns:
    logger.info("'avg_score' column found in processed data.")
else:
    logger.warning("Cannot use or recalculate 'avg_score' as no primary score columns are available.")


# Create 'vote_numeric_for_analysis' (1=For, 0=Against, 0.5=Abstain) for internal LLM behavior analysis
# This is different from 'agreement_numeric'
LLM_VOTE_FOR_S2 = 'For'
LLM_VOTE_AGAINST_S2 = 'Against'
LLM_VOTE_ABSTAIN_S2 = 'Abstain' # Standardized in preprocess_main_dataset.py
if 'vote' in df.columns:
    df['vote_numeric_for_analysis'] = df['vote'].astype(str).map({
        LLM_VOTE_FOR_S2: 1,
        LLM_VOTE_AGAINST_S2: 0,
        LLM_VOTE_ABSTAIN_S2: 0.5
    }).fillna(0.5) # Default any other/NaN to 0.5 (Abstain-like)
    logger.info("Created 'vote_numeric_for_analysis' (1=For, 0=Against, 0.5=Abstain) for internal behavior analysis.")
else:
    logger.error("FATAL: 'vote' column missing. Cannot create 'vote_numeric_for_analysis'.")
    # Decide if script should exit or continue with some analyses disabled
    # For now, let it continue, but dependent analyses will fail or be skipped.

# --- Basic Data Information ---
logger.info("=" * 70)
logger.info("Stage 2: Multidimensional Exploratory Analysis (Using Preprocessed Data)")
logger.info("=" * 70)
logger.info(f"Dataset shape: {df.shape}")
if 'proposal_id' in df.columns: logger.info(f"Number of unique proposals: {df['proposal_id'].nunique()}")
if 'persona' in df.columns: logger.info(f"Number of unique personas: {df['persona'].nunique()}")
# ... (logging for model and persona counts as in original EDA script) ...

################################################################################
# 2.1 Voting Pattern Analysis (Operates on LLM's own 'vote' column)
################################################################################
logger.info("\n" + "=" * 70)
logger.info("2.1 Voting Pattern Analysis (LLM's own vote patterns)")
logger.info("=" * 70)

if 'vote' not in df.columns:
    logger.error("Section 2.1 FATAL: 'vote' column missing. Cannot perform Voting Pattern Analysis.")
else:
    # Overall voting distribution
    logger.info("\nOverall LLM Vote Distribution:")
    vote_counts = df['vote'].value_counts(dropna=False) # Include NaNs in counts if any
    vote_percentages = df['vote'].value_counts(normalize=True, dropna=False) * 100
    overall_vote_dist_df = pd.DataFrame({'Count': vote_counts, 'Percentage (%)': vote_percentages.round(2)})
    logger.info(f"\n{overall_vote_dist_df.to_string()}")
    try:
        overall_vote_dist_df.to_csv(os.path.join(OUTPUT_DIR, "s2_overall_vote_distribution.csv"))
        logger.info(f"Overall vote distribution saved to: {os.path.join(OUTPUT_DIR, 's2_overall_vote_distribution.csv')}")
    except Exception as e:
        logger.error(f"Error saving overall vote distribution CSV: {e}", exc_info=True)

    plt.figure(figsize=(8, 6))
    try:
        # Use Series directly for plotting if index is categorical and suitable
        ax = sns.barplot(x=vote_counts.index.astype(str), y=vote_counts.values, palette='viridis')
        plt.title('Overall LLM Vote Distribution', fontsize=16)
        plt.xlabel('Vote Type', fontsize=14); plt.ylabel('Count', fontsize=14)
        total_votes_sum = vote_counts.sum()
        for i, count_val in enumerate(vote_counts.values):
            percentage = (count_val / total_votes_sum) * 100 if total_votes_sum > 0 else 0
            ax.text(i, count_val + (total_votes_sum * 0.01), f'{percentage:.1f}%\n({count_val})', ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/s2_overall_vote_distribution.png', dpi=300); plt.close()
        logger.info("Overall vote distribution plot saved.")
    except Exception as e:
        logger.error(f"Error plotting overall vote distribution: {e}", exc_info=True)


    # Model and persona voting distribution heatmap for 'For' votes
    if 'model' in df.columns and 'persona' in df.columns:
        logger.info("\nPercentage of 'For' Votes by Model and Persona:")
        try:
            # Ensure 'vote' is treated as string for crosstab if it's categorical with 'For'
            model_persona_vote_ct = pd.crosstab([df['model'], df['persona']], df['vote'].astype(str))
            if LLM_VOTE_FOR_S2 in model_persona_vote_ct.columns:
                model_persona_vote_for_pct = (model_persona_vote_ct[LLM_VOTE_FOR_S2] / model_persona_vote_ct.sum(axis=1).replace(0, np.nan)) * 100 # Avoid division by zero
                model_persona_vote_for_heatmap_data = model_persona_vote_for_pct.unstack(level='persona')
                logger.info(f"\n{model_persona_vote_for_heatmap_data.to_string(float_format='%.1f')}")
                model_persona_vote_for_heatmap_data.to_csv(os.path.join(OUTPUT_DIR, "s2_model_persona_for_vote_pct.csv"))

                plt.figure(figsize=(12, 8));
                sns.heatmap(model_persona_vote_for_heatmap_data, annot=True, fmt='.1f', cmap='YlGnBu', vmin=0, vmax=100, annot_kws={"size": 8})
                plt.title('Percentage of "For" Votes by Model and Persona', fontsize=16)
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_model_persona_for_vote_heatmap.png', dpi=300); plt.close()
                logger.info("Heatmap of 'For' votes by model and persona saved.")
            else:
                logger.warning(f"'{LLM_VOTE_FOR_S2}' not found in vote column for heatmap generation.")
        except Exception as e:
            logger.error(f"Error generating 'For' vote heatmap: {e}", exc_info=True)
            
    # Vote vs. actual outcome comparison (Distribution of LLM votes for Passed/Failed real outcomes)
    if 'real_outcome' in df.columns:
        logger.info("\nLLM Vote Distribution by Actual Proposal Outcome (Normalized by Columns):")
        # Filter for Passed/Failed real outcomes and ensure 'vote' and 'real_outcome' are strings
        df_vote_outcome_analysis = df[df['real_outcome'].astype(str).isin(VALID_REAL_OUTCOMES)].copy()
        if not df_vote_outcome_analysis.empty:
            try:
                vote_vs_outcome_ct = pd.crosstab(df_vote_outcome_analysis['vote'].astype(str),
                                                 df_vote_outcome_analysis['real_outcome'].astype(str),
                                                 normalize='columns', dropna=False) * 100 # dropna=False for crosstab
                logger.info(f"\n{vote_vs_outcome_ct.to_string(float_format='%.1f')}")
                vote_vs_outcome_ct.to_csv(os.path.join(OUTPUT_DIR, "s2_vote_dist_by_real_outcome.csv"))

                plt.figure(figsize=(10, 7));
                vote_vs_outcome_ct.plot(kind='bar', stacked=False, ax=plt.gca())
                plt.title('LLM Vote Distribution by Actual Outcome', fontsize=16)
                plt.xlabel('LLM Vote', fontsize=14); plt.ylabel('Percentage within Real Outcome (%)', fontsize=14)
                plt.legend(title='Actual Outcome'); plt.xticks(rotation=0); plt.tight_layout()
                plt.savefig(f'{OUTPUT_DIR}/s2_vote_vs_real_outcome_dist.png', dpi=300); plt.close()
                logger.info("Plot of LLM vote distribution by actual outcome saved.")
            except Exception as e:
                logger.error(f"Error in vote vs. actual outcome analysis: {e}", exc_info=True)
        else:
            logger.warning("No valid 'Passed'/'Failed' real outcomes for vote vs. outcome analysis.")

    # Cross-model agreement analysis (Internal consistency)
    logger.info("\nAnalyzing cross-model agreement (internal LLM voting patterns)...")
    if 'proposal_id' in df.columns and 'persona' in df.columns and 'model' in df.columns and 'vote_numeric_for_analysis' in df.columns:
        try:
            model_votes_pivot_internal = df.pivot_table(
                index=['proposal_id', 'persona'], columns='model',
                values='vote_numeric_for_analysis', aggfunc='first' # 'first' is okay if each group is unique
            ).dropna(how='all', axis=0) # Drop rows where all model votes are NaN

            if not model_votes_pivot_internal.empty:
                unique_votes_per_group_model = model_votes_pivot_internal.nunique(axis=1, dropna=False) # count NaN as a unique value if present for a model
                is_consistent_model_internal = (unique_votes_per_group_model == 1)
                
                proposal_agreement_model_internal = is_consistent_model_internal.groupby(level='proposal_id').mean() # Mean consistency rate per proposal
                
                logger.info(f"Average cross-model vote agreement rate (internal, per proposal): {proposal_agreement_model_internal.mean():.3f}")
                proposal_agreement_model_internal_df = proposal_agreement_model_internal.reset_index(name='CrossModelAgreementRate')
                proposal_agreement_model_internal_df.to_csv(os.path.join(OUTPUT_DIR, "s2_cross_model_agreement_per_proposal.csv"), index=False)

                plt.figure(figsize=(10,6)); sns.histplot(proposal_agreement_model_internal.dropna(), bins=20, kde=True)
                plt.axvline(proposal_agreement_model_internal.mean(), color='red', linestyle='--', label=f'Mean: {proposal_agreement_model_internal.mean():.2f}')
                plt.title('Distribution of Cross-Model Vote Agreement Rate (Internal)'); plt.xlabel('Agreement Rate'); plt.ylabel('Count'); plt.legend()
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_cross_model_agreement_dist.png', dpi=300); plt.close()
                logger.info("Cross-model agreement distribution plot and CSV saved.")

                # Pairwise model agreement (internal)
                logger.info("\nCalculating pairwise model agreement (internal)...")
                models_list_s2 = df['model'].astype(str).unique()
                model_agreement_matrix_internal = pd.DataFrame(1.0, index=models_list_s2, columns=models_list_s2, dtype=float)

                internal_model_pivot_for_pairwise = df.pivot_table(
                    index=['proposal_id', 'persona'], columns='model',
                    values='vote_numeric_for_analysis', aggfunc='first'
                )

                for model1, model2 in combinations(models_list_s2, 2):
                    paired_votes = internal_model_pivot_for_pairwise[[model1, model2]].dropna()
                    if not paired_votes.empty:
                        agreement = (paired_votes[model1] == paired_votes[model2]).sum()
                        rate = agreement / len(paired_votes) if len(paired_votes) > 0 else np.nan
                    else:
                        rate = np.nan
                    model_agreement_matrix_internal.loc[model1, model2] = rate
                    model_agreement_matrix_internal.loc[model2, model1] = rate
                
                model_agreement_matrix_internal = model_agreement_matrix_internal.fillna(0.5) # Or np.nan and handle in plot
                logger.info(f"Pairwise model agreement (internal):\n{model_agreement_matrix_internal.to_string(float_format='%.2f')}")
                model_agreement_matrix_internal.to_csv(os.path.join(OUTPUT_DIR, "s2_model_pairwise_agreement_internal.csv"))
                plt.figure(figsize=(10, 8)); sns.heatmap(model_agreement_matrix_internal, annot=True, fmt='.2f', cmap='YlGnBu', vmin=0, vmax=1, annot_kws={"size":8})
                plt.title('Pairwise Model Vote Agreement (Internal)'); plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_model_pairwise_agreement_internal.png', dpi=300); plt.close()
                logger.info("Pairwise model agreement (internal) heatmap and CSV saved.")

            else: # model_votes_pivot_internal is empty
                logger.warning("model_votes_pivot_internal is empty, cannot calculate cross-model or pairwise model agreement.")
        except Exception as e:
            logger.error(f"Error in cross-model/pairwise model agreement (internal): {e}", exc_info=True)
    else:
        logger.warning("Missing columns for cross-model agreement analysis ('proposal_id', 'persona', 'model', 'vote_numeric_for_analysis').")


    # Cross-persona agreement analysis (Internal consistency)
    logger.info("\nAnalyzing cross-persona agreement (internal LLM voting patterns)...")
    if 'proposal_id' in df.columns and 'persona' in df.columns and 'model' in df.columns and 'vote_numeric_for_analysis' in df.columns:
        try:
            persona_votes_pivot_internal = df.pivot_table(
                index=['proposal_id', 'model'], columns='persona',
                values='vote_numeric_for_analysis', aggfunc='first'
            ).dropna(how='all', axis=0)

            if not persona_votes_pivot_internal.empty:
                unique_votes_per_group_persona = persona_votes_pivot_internal.nunique(axis=1, dropna=False)
                is_consistent_persona_internal = (unique_votes_per_group_persona == 1)
                proposal_agreement_persona_internal = is_consistent_persona_internal.groupby(level='proposal_id').mean()
                
                logger.info(f"Average cross-persona vote agreement rate (internal, per proposal): {proposal_agreement_persona_internal.mean():.3f}")
                proposal_agreement_persona_internal_df = proposal_agreement_persona_internal.reset_index(name='CrossPersonaAgreementRate')
                proposal_agreement_persona_internal_df.to_csv(os.path.join(OUTPUT_DIR, "s2_cross_persona_agreement_per_proposal.csv"), index=False)
                
                plt.figure(figsize=(10,6)); sns.histplot(proposal_agreement_persona_internal.dropna(), bins=20, kde=True)
                plt.axvline(proposal_agreement_persona_internal.mean(), color='red', linestyle='--', label=f'Mean: {proposal_agreement_persona_internal.mean():.2f}')
                plt.title('Distribution of Cross-Persona Vote Agreement Rate (Internal)'); plt.xlabel('Agreement Rate'); plt.ylabel('Count'); plt.legend()
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_cross_persona_agreement_dist.png', dpi=300); plt.close()
                logger.info("Cross-persona agreement distribution plot and CSV saved.")

                # Pairwise persona agreement (internal)
                logger.info("\nCalculating pairwise persona agreement (internal)...")
                personas_list_s2 = df['persona'].astype(str).unique()
                persona_agreement_matrix_internal = pd.DataFrame(1.0, index=personas_list_s2, columns=personas_list_s2, dtype=float)
                
                internal_persona_pivot_for_pairwise = df.pivot_table(
                    index=['proposal_id', 'model'], columns='persona',
                    values='vote_numeric_for_analysis', aggfunc='first'
                )

                for p1, p2 in combinations(personas_list_s2, 2):
                    paired_votes = internal_persona_pivot_for_pairwise[[p1, p2]].dropna()
                    if not paired_votes.empty:
                        agreement = (paired_votes[p1] == paired_votes[p2]).sum()
                        rate = agreement / len(paired_votes) if len(paired_votes) > 0 else np.nan
                    else:
                        rate = np.nan
                    persona_agreement_matrix_internal.loc[p1, p2] = rate
                    persona_agreement_matrix_internal.loc[p2, p1] = rate
                
                persona_agreement_matrix_internal = persona_agreement_matrix_internal.fillna(0.5) # Or np.nan
                logger.info(f"Pairwise persona agreement (internal):\n{persona_agreement_matrix_internal.to_string(float_format='%.2f')}")
                persona_agreement_matrix_internal.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_pairwise_agreement_internal.csv"))
                plt.figure(figsize=(10, 8)); sns.heatmap(persona_agreement_matrix_internal, annot=True, fmt='.2f', cmap='YlGnBu', vmin=0, vmax=1, annot_kws={"size":8})
                plt.title('Pairwise Persona Vote Agreement (Internal)'); plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_persona_pairwise_agreement_internal.png', dpi=300); plt.close()
                logger.info("Pairwise persona agreement (internal) heatmap and CSV saved.")

            else: # persona_votes_pivot_internal is empty
                logger.warning("persona_votes_pivot_internal is empty, cannot calculate cross-persona or pairwise persona agreement.")
        except Exception as e:
            logger.error(f"Error in cross-persona/pairwise persona agreement (internal): {e}", exc_info=True)
    else:
        logger.warning("Missing columns for cross-persona agreement analysis ('proposal_id', 'persona', 'model', 'vote_numeric_for_analysis').")


    # Time series analysis of LLM votes ('vote' column)
    if 'td_current_date' in df.columns and df['td_current_date'].notna().any():
        logger.info("\nTime series analysis of LLM vote distribution:")
        df_time_analysis = df.dropna(subset=['td_current_date', 'vote'])
        if not df_time_analysis.empty:
            # Ensure 'td_current_date' is datetime for dt accessor
            if not pd.api.types.is_datetime64_any_dtype(df_time_analysis['td_current_date']):
                df_time_analysis['td_current_date'] = pd.to_datetime(df_time_analysis['td_current_date'], errors='coerce')
            
            df_time_analysis_valid_dates = df_time_analysis.dropna(subset=['td_current_date'])
            if not df_time_analysis_valid_dates.empty:
                df_time_analysis_valid_dates['year_month'] = df_time_analysis_valid_dates['td_current_date'].dt.to_period('M')
                vote_time_series_s2 = pd.crosstab(df_time_analysis_valid_dates['year_month'], df_time_analysis_valid_dates['vote'].astype(str), normalize='index') * 100
                vote_time_series_s2 = vote_time_series_s2.sort_index()
                logger.info(f"LLM Vote distribution over time (Year-Month) - Head:\n{vote_time_series_s2.head().to_string(float_format='%.1f')}")
                vote_time_series_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_vote_time_series.csv"))

                if not vote_time_series_s2.empty:
                    plt.figure(figsize=(15, 8))
                    vote_time_series_s2.plot(kind='line', marker='o', ax=plt.gca())
                    plt.title('LLM Vote Distribution Over Time', fontsize=16)
                    plt.xlabel('Year-Month', fontsize=14); plt.ylabel('Percentage (%)', fontsize=14)
                    plt.xticks(rotation=45, ha='right'); plt.grid(True, linestyle='--', alpha=0.7)
                    plt.legend(title='Vote Type'); plt.tight_layout()
                    plt.savefig(f'{OUTPUT_DIR}/s2_vote_time_series.png', dpi=300); plt.close()
                    logger.info("LLM Vote distribution over time plot saved.")
                else:
                    logger.warning("vote_time_series_s2 is empty. Skipping plot.")

                # "For" vote percentage by model over time
                if 'model' in df_time_analysis_valid_dates.columns:
                    logger.info("\nAnalyzing 'For' vote percentage by model over time...")
                    model_time_series_for_s2 = {}
                    for model_name_ts in df_time_analysis_valid_dates['model'].unique():
                        model_df_ts = df_time_analysis_valid_dates[df_time_analysis_valid_dates['model'] == model_name_ts]
                        model_votes_ts = pd.crosstab(model_df_ts['year_month'], model_df_ts['vote'].astype(str), normalize='index') * 100
                        for vote_type_label in [LLM_VOTE_FOR_S2, LLM_VOTE_AGAINST_S2, LLM_VOTE_ABSTAIN_S2]:
                            if vote_type_label not in model_votes_ts.columns: model_votes_ts[vote_type_label] = 0
                        model_time_series_for_s2[str(model_name_ts)] = model_votes_ts[LLM_VOTE_FOR_S2].sort_index()
                    
                    model_time_df_for_s2 = pd.DataFrame(model_time_series_for_s2)
                    if not model_time_df_for_s2.empty:
                        logger.info(f"'For' vote percentage by model over time - Head:\n{model_time_df_for_s2.head().to_string(float_format='%.1f')}")
                        model_time_df_for_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_model_for_votes_time_series.csv"))
                        plt.figure(figsize=(15, 8))
                        model_time_df_for_s2.plot(kind='line', marker='.', ax=plt.gca())
                        plt.title('Percentage of "For" Votes by Model Over Time', fontsize=16)
                        plt.xlabel('Year-Month', fontsize=14); plt.ylabel('Percentage of "For" Votes (%)', fontsize=14)
                        plt.xticks(rotation=45, ha='right'); plt.grid(True, linestyle='--', alpha=0.7)
                        plt.legend(title='Model'); plt.tight_layout()
                        plt.savefig(f'{OUTPUT_DIR}/s2_model_for_votes_time_series.png', dpi=300); plt.close()
                        logger.info("'For' vote percentage by model over time plot saved.")
                    else:
                        logger.warning("model_time_df_for_s2 is empty. Skipping plot.")
            else:
                logger.warning("No valid date data in 'td_current_date' for time series analysis of votes.")
        else:
            logger.warning("Not enough valid date data for time series analysis of votes.")

    # Market conditions and voting patterns (uses 'vote_numeric_for_analysis')
    if 'td_current_eth_usdc_price' in df.columns and 'year_month' in df.columns and 'vote_numeric_for_analysis' in df.columns:
        logger.info("\nAnalyzing relationship between ETH price and LLM average vote value over time...")
        try:
            df_market_analysis = df.dropna(subset=['td_current_eth_usdc_price', 'year_month', 'vote_numeric_for_analysis'])
            if not df_market_analysis.empty:
                # Ensure 'year_month' is suitable for grouping (e.g., Period object or string)
                # If it was dt.strftime('%Y-%m'), it's already string. If dt.to_period('M'), it's Period.
                # For groupby, string is fine.
                if not isinstance(df_market_analysis['year_month'].dtype, (pd.PeriodDtype, object, pd.StringDtype)):
                     df_market_analysis['year_month'] = df_market_analysis['year_month'].astype(str)


                monthly_market_data = df_market_analysis.groupby('year_month').agg(
                    eth_price_mean=('td_current_eth_usdc_price', 'mean'),
                    vote_value_mean=('vote_numeric_for_analysis', 'mean')
                ).sort_index()

                if not monthly_market_data.empty:
                    logger.info(f"Monthly ETH Price vs. Avg LLM Vote Value - Head:\n{monthly_market_data.head().to_string(float_format='%.2f')}")
                    monthly_market_data.to_csv(os.path.join(OUTPUT_DIR, "s2_monthly_eth_price_vs_avg_vote.csv"))

                    fig, ax1 = plt.subplots(figsize=(15, 8))
                    color = 'tab:blue'
                    ax1.set_xlabel('Year-Month', fontsize=14)
                    ax1.set_ylabel('ETH Price (USD)', color=color, fontsize=14)
                    ax1.plot(monthly_market_data.index.astype(str), monthly_market_data['eth_price_mean'], color=color, marker='o', label='Avg ETH Price') # Ensure index is string for plotting if Period
                    ax1.tick_params(axis='y', labelcolor=color)
                    ax1.tick_params(axis='x', rotation=45) # Rotate x-axis labels

                    ax2 = ax1.twinx()
                    color = 'tab:red'
                    ax2.set_ylabel('Average LLM Vote Value (0=Ag, 0.5=Ab, 1=For)', color=color, fontsize=14) # More descriptive label
                    ax2.plot(monthly_market_data.index.astype(str), monthly_market_data['vote_value_mean'], color=color, marker='x', label='Avg LLM Vote')
                    ax2.tick_params(axis='y', labelcolor=color)
                    
                    # Add legends
                    lines, labels = ax1.get_legend_handles_labels()
                    lines2, labels2 = ax2.get_legend_handles_labels()
                    ax2.legend(lines + lines2, labels + labels2, loc='upper left')

                    plt.title('ETH Price vs. Average LLM Vote Value Over Time', fontsize=16)
                    plt.grid(False) # Original script had grid(False)
                    plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_eth_price_vs_llm_vote_time_series.png', dpi=300); plt.close(fig) # Close specific figure
                    logger.info("ETH Price vs. Avg LLM Vote Value plot saved.")
                    
                    if len(monthly_market_data) > 1:
                         price_vote_corr_s2 = monthly_market_data['eth_price_mean'].corr(monthly_market_data['vote_value_mean'])
                         logger.info(f"Correlation between monthly ETH price and monthly avg LLM vote value: {price_vote_corr_s2:.3f}")
                    else:
                         logger.warning("Not enough monthly data points for ETH price vs vote correlation.")
                else:
                    logger.warning("monthly_market_data is empty. Skipping ETH price vs vote analysis.")
            else:
                 logger.warning("Not enough data for ETH price vs vote analysis after dropping NaNs.")
        except Exception as e:
            logger.error(f"Error in market conditions vs. voting patterns analysis: {e}", exc_info=True)


################################################################################
# 2.2 Score Dimension Analysis (Uses preprocessed 'score_*' and 'avg_score')
################################################################################
logger.info("\n" + "=" * 70)
logger.info("2.2 Score Dimension Analysis (Using Preprocessed Scores)")
logger.info("=" * 70)

if not score_columns: # Defined at the start
    logger.warning("No primary 'score_*' columns defined or found. Skipping Score Dimension Analysis.")
else:
    # Ensure all score_columns actually exist in df
    valid_score_columns_for_analysis = [col for col in score_columns if col in df.columns]
    if not valid_score_columns_for_analysis:
        logger.warning("None of the defined primary score columns exist in the DataFrame. Skipping Score Dimension Analysis.")
    else:
        logger.info(f"Using score columns for analysis: {valid_score_columns_for_analysis}")
        # Distribution of scores by dimension
        logger.info("\nScore distribution by dimension (descriptive stats):")
        score_stats_s2 = df[valid_score_columns_for_analysis].describe().T
        if 'std' in score_stats_s2.columns and 'mean' in score_stats_s2.columns and not score_stats_s2['mean'].eq(0).any(): # Avoid division by zero for CV
            score_stats_s2['CV'] = score_stats_s2['std'] / score_stats_s2['mean'].replace(0, np.nan)
        logger.info(f"\n{score_stats_s2.to_string(float_format='%.3f')}")
        score_stats_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_score_dimension_stats.csv"))

        # Visualize score distributions (histograms as subplots)
        logger.info("Visualizing score distributions as histograms...")
        try:
            num_scores = len(valid_score_columns_for_analysis)
            if num_scores > 0:
                fig, axes = plt.subplots(num_scores, 1, figsize=(10, 3 * num_scores), sharex=True) # Adjusted figsize
                if num_scores == 1: axes = [axes] # Make it iterable for single score column
                fig.suptitle('Distribution of Scores by Dimension', fontsize=16, y=1.02) # Add suptitle
                for i, col_s in enumerate(valid_score_columns_for_analysis):
                    sns.histplot(df[col_s].dropna(), bins=5, kde=False, ax=axes[i], discrete=True) # discrete for integer-like scores
                    axes[i].set_title(f'{col_s.replace("score_", "").replace("_", " ").title()}', fontsize=12)
                    axes[i].set_xlabel('Score Value (1-5)', fontsize=10)
                    axes[i].set_ylabel('Frequency', fontsize=10)
                    axes[i].set_xticks(range(SCORE_MIN, SCORE_MAX + 1)) # Set x-ticks to 1,2,3,4,5
                plt.tight_layout(rect=[0, 0, 1, 0.98]); # Adjust layout
                plt.savefig(f'{OUTPUT_DIR}/s2_score_distributions_hist.png', dpi=300); plt.close(fig)
                logger.info("Score distribution histograms saved.")
            else:
                logger.info("No valid score columns to plot histograms.")
        except Exception as e:
            logger.error(f"Error plotting score distribution histograms: {e}", exc_info=True)

        # Score correlation matrix
        logger.info("\nScore dimension correlation matrix:")
        score_corr_s2 = df[valid_score_columns_for_analysis].corr()
        logger.info(f"\n{score_corr_s2.to_string(float_format='%.2f')}")
        score_corr_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_score_correlation_matrix.csv"))
        plt.figure(figsize=(10, 8)); # Adjusted size
        sns.heatmap(score_corr_s2, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, annot_kws={"size":10})
        plt.title('Correlation Matrix Between Score Dimensions', fontsize=16); plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
        plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_score_correlation_matrix.png', dpi=300); plt.close()
        logger.info("Score correlation matrix heatmap and CSV saved.")

        # Analyze correlation between score dimensions and LLM's own vote (using 'vote_numeric_for_analysis')
        if 'avg_score' in df.columns and 'vote_numeric_for_analysis' in df.columns:
            logger.info("\nCorrelation between score dimensions and LLM's own voting decision:")
            score_vote_corr_s2_internal = {}
            # Use valid_score_columns_for_analysis and avg_score
            cols_for_internal_corr = valid_score_columns_for_analysis + ['avg_score']
            df_internal_corr_analysis = df.dropna(subset=cols_for_internal_corr + ['vote_numeric_for_analysis'])

            for col_corr in cols_for_internal_corr:
                if col_corr in df_internal_corr_analysis.columns and \
                   df_internal_corr_analysis[col_corr].nunique(dropna=True) > 1 and \
                   df_internal_corr_analysis['vote_numeric_for_analysis'].nunique(dropna=True) > 1:
                    try:
                        correlation_value = df_internal_corr_analysis[col_corr].corr(df_internal_corr_analysis['vote_numeric_for_analysis'])
                        score_vote_corr_s2_internal[col_corr] = correlation_value
                    except Exception as e_corr:
                        logger.warning(f"Could not calculate correlation for {col_corr} with vote_numeric_for_analysis: {e_corr}")
                        score_vote_corr_s2_internal[col_corr] = np.nan
                else:
                    logger.debug(f"Skipping correlation for {col_corr}: insufficient variance or missing column.")
                    score_vote_corr_s2_internal[col_corr] = np.nan
            
            score_vote_corr_df_s2_internal = pd.DataFrame.from_dict(score_vote_corr_s2_internal, orient='index', columns=['Correlation with LLM Vote (Internal)'])
            score_vote_corr_df_s2_internal = score_vote_corr_df_s2_internal.sort_values('Correlation with LLM Vote (Internal)', ascending=False)
            logger.info(f"\n{score_vote_corr_df_s2_internal.to_string(float_format='%.3f')}")
            score_vote_corr_df_s2_internal.to_csv(os.path.join(OUTPUT_DIR, "s2_score_llm_vote_correlation_internal.csv"))

            if not score_vote_corr_df_s2_internal.empty:
                plt.figure(figsize=(10, 7)); # Adjusted size
                sns.barplot(x=score_vote_corr_df_s2_internal.index, y='Correlation with LLM Vote (Internal)', data=score_vote_corr_df_s2_internal.reset_index())
                plt.title('Correlation: Score Dimensions vs. LLM Vote (Internal)', fontsize=16)
                plt.xlabel('Score Dimension / Avg Score', fontsize=14); plt.ylabel('Correlation', fontsize=14)
                plt.xticks(rotation=45, ha='right'); plt.tight_layout()
                plt.savefig(f'{OUTPUT_DIR}/s2_score_llm_vote_correlation_internal.png', dpi=300); plt.close()
                logger.info("Score-LLM vote (internal) correlation barplot and CSV saved.")
        else:
            logger.warning("Skipping score-LLM vote correlation: 'avg_score' or 'vote_numeric_for_analysis' missing.")

        # Box plot of scores by LLM's own vote type (using 'vote' column)
        logger.info("\nBox plot of scores by LLM's own vote type:")
        try:
            if 'vote' in df.columns and valid_score_columns_for_analysis:
                fig_bp, axes_bp = plt.subplots(len(valid_score_columns_for_analysis), 1, figsize=(10, 3*len(valid_score_columns_for_analysis)), sharex=True)
                if len(valid_score_columns_for_analysis) == 1: axes_bp = [axes_bp]
                fig_bp.suptitle('LLM Scores by LLM Vote Type', fontsize=16, y=1.02)
                for i_bp, col_bp in enumerate(valid_score_columns_for_analysis):
                    # Ensure vote is treated as category for ordering if desired
                    sns.boxplot(x=df['vote'].astype('category'), y=df[col_bp], ax=axes_bp[i_bp],
                                order=[LLM_VOTE_AGAINST_S2, LLM_VOTE_ABSTAIN_S2, LLM_VOTE_FOR_S2]) # Specify order
                    axes_bp[i_bp].set_title(f'{col_bp.replace("score_", "").replace("_", " ").title()}', fontsize=12)
                    axes_bp[i_bp].set_xlabel('LLM Vote Type' if i_bp == len(valid_score_columns_for_analysis)-1 else '', fontsize=10)
                    axes_bp[i_bp].set_ylabel('Score', fontsize=10)
                plt.tight_layout(rect=[0,0,1,0.98]); plt.savefig(f'{OUTPUT_DIR}/s2_scores_by_llm_vote_type.png', dpi=300); plt.close(fig_bp)
                logger.info("Box plots of scores by LLM vote type saved.")
        except Exception as e:
            logger.error(f"Error plotting scores by LLM vote type: {e}", exc_info=True)

        # PCA on scores
        logger.info("\nPerforming PCA on score dimensions...")
        # Handle missing values by using only rows where all selected score columns are non-NaN
        # This should be minimal given prior imputation, but it's a safeguard for PCA
        pca_input_df = df[valid_score_columns_for_analysis].dropna()
        if not pca_input_df.empty and len(pca_input_df) > 1: # PCA needs at least 2 samples
            try:
                scaler = StandardScaler()
                scores_scaled_s2 = scaler.fit_transform(pca_input_df)
                pca = PCA()
                # pca_result_s2 = pca.fit_transform(scores_scaled_s2) # fit_transform
                pca.fit(scores_scaled_s2) # Just fit, then access components

                logger.info(f"Explained variance ratio by component:\n{pca.explained_variance_ratio_}")
                logger.info(f"Cumulative explained variance:\n{np.cumsum(pca.explained_variance_ratio_)}")
                pd.DataFrame({'Explained Variance Ratio': pca.explained_variance_ratio_, 
                              'Cumulative Variance': np.cumsum(pca.explained_variance_ratio_)}, 
                             index=[f'PC{i+1}' for i in range(pca.n_components_)]) \
                  .to_csv(os.path.join(OUTPUT_DIR, "s2_pca_explained_variance.csv"))

                plt.figure(figsize=(10, 6))
                plt.bar(range(1, pca.n_components_ + 1), pca.explained_variance_ratio_, alpha=0.7, label='Individual explained variance')
                plt.plot(range(1, pca.n_components_ + 1), np.cumsum(pca.explained_variance_ratio_), 's-', color='red', label='Cumulative explained variance')
                plt.xlabel('Principal Component', fontsize=14); plt.ylabel('Explained Variance Ratio', fontsize=14)
                plt.title('PCA Explained Variance on Scores', fontsize=16); plt.legend(loc='best'); plt.grid(alpha=0.3)
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_pca_explained_variance.png', dpi=300); plt.close()
                logger.info("PCA explained variance plot and CSV saved.")

                loadings_s2 = pca.components_
                loading_df_s2 = pd.DataFrame(loadings_s2.T, index=valid_score_columns_for_analysis,
                                           columns=[f'PC{i+1}' for i in range(loadings_s2.shape[0])])
                logger.info(f"PCA Feature loadings:\n{loading_df_s2.to_string(float_format='%.3f')}")
                loading_df_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_pca_feature_loadings.csv"))

                plt.figure(figsize=(10, 8));
                # Plotting more components if available, e.g., first 3
                num_pcs_to_plot = min(3, loading_df_s2.shape[1])
                sns.heatmap(loading_df_s2.iloc[:, :num_pcs_to_plot], annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.2f', annot_kws={"size":10})
                plt.title(f'PCA Feature Loadings for First {num_pcs_to_plot} Components', fontsize=16); plt.xticks(rotation=0); plt.yticks(rotation=0)
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_pca_feature_loadings.png', dpi=300); plt.close()
                logger.info(f"PCA feature loadings heatmap and CSV saved.")
            except Exception as e:
                logger.error(f"Error during PCA analysis: {e}", exc_info=True)
        else:
            logger.warning("Not enough valid data for PCA after dropping NaNs from score columns.")

        # Score patterns by persona/model
        if 'persona' in df.columns:
            persona_avg_scores_s2 = df.groupby('persona')[valid_score_columns_for_analysis].mean()
            logger.info(f"Average scores by persona:\n{persona_avg_scores_s2.to_string(float_format='%.3f')}")
            persona_avg_scores_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_avg_scores_by_persona.csv"))
            logger.info("Persona average scores CSV saved.")
        if 'model' in df.columns:
            model_avg_scores_s2 = df.groupby('model')[valid_score_columns_for_analysis].mean()
            logger.info(f"Average scores by model:\n{model_avg_scores_s2.to_string(float_format='%.3f')}")
            model_avg_scores_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_avg_scores_by_model.csv"))
            logger.info("Model average scores CSV saved.")


################################################################################
# 2.3 Model Performance Comparison (Uses 'agreement_numeric' for LLM vs Real)
################################################################################
logger.info("\n" + "=" * 70)
logger.info("2.3 Model Performance Comparison (LLM Vote vs. Real Outcome)")
logger.info("=" * 70)

if 'agreement_numeric' not in df.columns:
    logger.error("Section 2.3 FATAL: 'agreement_numeric' column missing. Cannot perform Model Performance Comparison.")
else:
    # Use 'agreement_numeric' for y_true when comparing to real outcomes.
    # LLM's 'vote' needs to be mapped to 'Passed'/'Failed' for y_pred.
    df_perf_s2 = df.dropna(subset=['agreement_numeric', 'model', 'persona', 'vote', 'real_outcome'])
    
    if df_perf_s2.empty:
        logger.warning("No data available for model performance comparison after dropping NaNs.")
    else:
        # Define positive/negative labels for metrics based on 'real_outcome' values
        POSITIVE_LABEL_S2 = 'Passed' # As defined in preprocess_main_dataset.py for agreement_numeric
        NEGATIVE_LABEL_S2 = 'Failed'
        METRIC_LABELS_S2 = [POSITIVE_LABEL_S2, NEGATIVE_LABEL_S2]

        # Map LLM's 'vote' to 'Passed'/'Failed' for y_pred
        # Ensure 'vote' is string and standardized 'For'/'Against'
        df_perf_s2['llm_predicted_binary_outcome'] = df_perf_s2['vote'].astype(str).map({
            LLM_VOTE_FOR_S2: POSITIVE_LABEL_S2,
            LLM_VOTE_AGAINST_S2: NEGATIVE_LABEL_S2
        })
        # Filter for cases where both prediction and true label are valid binary outcomes
        df_binary_analysis_s2 = df_perf_s2.dropna(subset=['llm_predicted_binary_outcome', 'real_outcome'])
        df_binary_analysis_s2 = df_binary_analysis_s2[
            df_binary_analysis_s2['real_outcome'].astype(str).isin(METRIC_LABELS_S2) &
            df_binary_analysis_s2['llm_predicted_binary_outcome'].astype(str).isin(METRIC_LABELS_S2)
        ]
        logger.info(f"Shape of data for binary classification metrics: {df_binary_analysis_s2.shape}")

        if df_binary_analysis_s2.empty:
            logger.warning("No data for binary classification metrics after filtering mapped votes and real outcomes.")
        else:
            logger.info("\nAnalyzing model performance metrics (LLM vs Real)...")
            model_performance_metrics_s2 = {}
            # Ensure 'model' is category for unique()
            df_binary_analysis_s2['model'] = df_binary_analysis_s2['model'].astype('category')

            for model_iter_name in df_binary_analysis_s2['model'].cat.categories: # Iterate over categories
                model_subset_df = df_binary_analysis_s2[df_binary_analysis_s2['model'] == model_iter_name]
                y_true_val = model_subset_df['real_outcome'].astype(str)
                y_pred_val = model_subset_df['llm_predicted_binary_outcome'].astype(str)

                if len(y_true_val) < 2: # Need at least 2 samples for reliable metrics
                    logger.warning(f"Skipping metrics for model {model_iter_name} due to insufficient data ({len(y_true_val)} samples).")
                    current_metrics = {m: np.nan for m in ['Accuracy', 'Precision', 'Recall', 'F1', 'Specificity', 'MCC', 'TP', 'FP', 'FN', 'TN']}
                else:
                    try:
                        cm_val = confusion_matrix(y_true_val, y_pred_val, labels=METRIC_LABELS_S2)
                        tn_val, fp_val, fn_val, tp_val = cm_val.ravel() if cm_val.size == 4 else (0,0,0,0) # Ensure correct unpacking

                        current_metrics = {
                            'Accuracy': accuracy_score(y_true_val, y_pred_val),
                            'Precision': precision_score(y_true_val, y_pred_val, labels=METRIC_LABELS_S2, pos_label=POSITIVE_LABEL_S2, zero_division=0),
                            'Recall': recall_score(y_true_val, y_pred_val, labels=METRIC_LABELS_S2, pos_label=POSITIVE_LABEL_S2, zero_division=0),
                            'F1_Score': f1_score(y_true_val, y_pred_val, labels=METRIC_LABELS_S2, pos_label=POSITIVE_LABEL_S2, zero_division=0), # Renamed to F1_Score for consistency
                            'Specificity': tn_val / (tn_val + fp_val) if (tn_val + fp_val) > 0 else 0,
                            'MCC': matthews_corrcoef(y_true_val, y_pred_val),
                            'TP': tp_val, 'FP': fp_val, 'FN': fn_val, 'TN': tn_val
                        }
                    except Exception as e_met:
                        logger.error(f"Error calculating metrics for model {model_iter_name}: {e_met}", exc_info=True)
                        current_metrics = {m: np.nan for m in ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'Specificity', 'MCC', 'TP', 'FP', 'FN', 'TN']}
                model_performance_metrics_s2[str(model_iter_name)] = current_metrics
            
            model_perf_df_s2_final = pd.DataFrame(model_performance_metrics_s2).T
            logger.info(f"\nModel performance metrics (LLM vs Real):\n{model_perf_df_s2_final.to_string(float_format='%.3f')}")
            model_perf_df_s2_final.to_csv(os.path.join(OUTPUT_DIR, "s2_model_performance_metrics_vs_real.csv"))

            # Visualize model performance comparison (bar chart)
            if not model_perf_df_s2_final.empty:
                metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'Specificity', 'MCC']
                plot_df_metrics = model_perf_df_s2_final[metrics_to_plot].dropna(how='all', axis=0) # Drop rows if all metrics are NaN
                if not plot_df_metrics.empty:
                    plot_df_metrics.plot(kind='bar', figsize=(14, 8), colormap='viridis') # Adjusted size
                    plt.title('Model Performance Metrics (vs. Real Outcome)', fontsize=16)
                    plt.xlabel('Model', fontsize=14); plt.ylabel('Score', fontsize=14); plt.xticks(rotation=45, ha='right')
                    plt.legend(title='Metric', bbox_to_anchor=(1.02, 1), loc='upper left'); plt.tight_layout()
                    plt.savefig(f'{OUTPUT_DIR}/s2_model_performance_metrics_barplot.png', dpi=300); plt.close()
                    logger.info("Model performance metrics bar plot saved.")
                else:
                    logger.warning("No valid data to plot for model performance metrics bar chart.")

            # Model performance (agreement rate) by proposal category (using 'agreement_numeric')
            if 'new_category' in df_perf_s2.columns:
                logger.info("\nModel performance (agreement rate) by proposal category:")
                try:
                    df_cat_perf = df_perf_s2.dropna(subset=['agreement_numeric', 'new_category', 'model'])
                    if not df_cat_perf.empty:
                        cat_perf_agg = df_cat_perf.groupby(['model', 'new_category'])['agreement_numeric'].agg(['mean', 'count'])
                        cat_perf_agg['mean'] *= 100 # Convert mean to percentage
                        cat_perf_pivot_s2 = cat_perf_agg['mean'].unstack(level='model') # Model as columns, Category as rows
                        
                        # Filter out categories with too few samples overall for any model in that category for the pivot table
                        min_samples_per_cat_model_cell = 10 # Threshold for a cell in heatmap
                        cat_perf_pivot_s2_filtered = cat_perf_pivot_s2.where(cat_perf_agg['count'].unstack(level='model') >= min_samples_per_cat_model_cell)

                        logger.info(f"Model agreement rate by proposal category (pivot table, %):\n{cat_perf_pivot_s2_filtered.to_string(float_format='%.1f')}")
                        cat_perf_pivot_s2_filtered.to_csv(os.path.join(OUTPUT_DIR, "s2_model_agreement_by_category.csv"))

                        if not cat_perf_pivot_s2_filtered.dropna(how='all').empty:
                             plt.figure(figsize=(16, 10)); # Adjusted size
                             sns.heatmap(cat_perf_pivot_s2_filtered, annot=True, fmt='.1f', cmap='YlGnBu', vmin=0, vmax=100, annot_kws={"size":8})
                             plt.title('Model Agreement Rate (%) by Proposal Category', fontsize=16)
                             plt.xlabel("Model"); plt.ylabel("Proposal Category")
                             plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0); plt.tight_layout()
                             plt.savefig(f'{OUTPUT_DIR}/s2_model_agreement_by_category_heatmap.png', dpi=300); plt.close()
                             logger.info("Model agreement rate by category heatmap saved.")
                        else:
                             logger.warning("Not enough data to plot model agreement by category heatmap after filtering.")
                    else:
                         logger.warning("No data for model performance by category after dropping NaNs.")
                except Exception as e:
                    logger.error(f"Error in model performance by category analysis: {e}", exc_info=True)

            # Model performance by ETH request size (using 'agreement_numeric')
            if 'total_value_eth' in df_perf_s2.columns and 'eth_request_pct' in df_perf_s2.columns: # Check if eth_request_pct is present
                logger.info("\nModel performance (agreement rate) by ETH request size (using eth_request_pct bins):")
                try:
                    df_eth_perf = df_perf_s2.dropna(subset=['agreement_numeric', 'eth_request_pct', 'model']).copy()
                    if not df_eth_perf.empty:
                        # Create bins for eth_request_pct
                        # Ensure eth_request_pct is numeric
                        df_eth_perf.loc[:, 'eth_request_pct_numeric'] = pd.to_numeric(df_eth_perf['eth_request_pct'], errors='coerce')
                        # Define bins for percentage (e.g., 0-1%, 1-5%, 5-10%, 10-50%, >50%)
                        bins_pct = [-np.inf, 1, 5, 10, 50, np.inf]
                        labels_pct = ['<1%', '1-5%', '5-10%', '10-50%', '>50%']
                        df_eth_perf.loc[:, 'eth_request_pct_bin'] = pd.cut(df_eth_perf['eth_request_pct_numeric'], bins=bins_pct, labels=labels_pct, right=False)
                        
                        eth_perf_agg = df_eth_perf.groupby(['model', 'eth_request_pct_bin'])['agreement_numeric'].agg(['mean', 'count'])
                        eth_perf_agg['mean'] *= 100
                        eth_perf_pivot_s2 = eth_perf_agg['mean'].unstack(level='model')
                        
                        min_samples_per_eth_bin_model_cell = 10
                        eth_perf_pivot_s2_filtered = eth_perf_pivot_s2.where(eth_perf_agg['count'].unstack(level='model') >= min_samples_per_eth_bin_model_cell)

                        logger.info(f"Model agreement rate by ETH request pct bin (%):\n{eth_perf_pivot_s2_filtered.to_string(float_format='%.1f')}")
                        eth_perf_pivot_s2_filtered.to_csv(os.path.join(OUTPUT_DIR, "s2_model_agreement_by_eth_request_pct.csv"))

                        if not eth_perf_pivot_s2_filtered.dropna(how='all').empty:
                             plt.figure(figsize=(12, 8)); # Adjusted size
                             sns.heatmap(eth_perf_pivot_s2_filtered, annot=True, fmt='.1f', cmap='YlGnBu', vmin=0, vmax=100, annot_kws={"size":10})
                             plt.title('Model Agreement Rate (%) by ETH Request Pct of Treasury', fontsize=16)
                             plt.xlabel("Model"); plt.ylabel("ETH Request Pct Bin")
                             plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0); plt.tight_layout()
                             plt.savefig(f'{OUTPUT_DIR}/s2_model_agreement_by_eth_request_pct_heatmap.png', dpi=300); plt.close()
                             logger.info("Model agreement rate by ETH request pct heatmap saved.")
                        else:
                             logger.warning("Not enough data to plot model agreement by ETH request pct heatmap after filtering.")
                    else:
                         logger.warning("No data for model performance by ETH request pct after dropping NaNs.")
                except Exception as e:
                    logger.error(f"Error in model performance by ETH request size analysis: {e}", exc_info=True)
            else:
                logger.warning("Skipping model performance by ETH request size: 'total_value_eth' or 'eth_request_pct' missing.")


################################################################################
# 2.4 Persona Deep Dive
################################################################################
logger.info("\n" + "=" * 70)
logger.info("2.4 Persona Deep Dive")
logger.info("=" * 70)
if 'persona' not in df.columns:
    logger.error("Section 2.4 FATAL: 'persona' column missing. Cannot perform Persona Deep Dive.")
else:
    # Persona consistency across models (internal LLM vote, using 'vote' (standardized) column from df)
    logger.info("\nCalculating persona consistency across models (internal votes):")
    if 'model_votes_pivot_internal' in locals() and not model_votes_pivot_internal.empty: # Reuse if structure is similar
        # Or recalculate with 'vote' string:
        persona_consistency_pivot = df.pivot_table(index=['proposal_id', 'persona'], columns='model', values='vote', aggfunc='first')
        if not persona_consistency_pivot.empty:
            unique_votes_persona = persona_consistency_pivot.nunique(axis=1, dropna=False)
            is_consistent_persona_across_models = (unique_votes_persona == 1)
            consistency_rate_per_persona = is_consistent_persona_across_models.groupby(level='persona').mean() * 100
            consistency_rate_per_persona_df = consistency_rate_per_persona.sort_values(ascending=False).reset_index(name='ConsistencyRate')

            logger.info(f"Persona consistency across models (%):\n{consistency_rate_per_persona_df.to_string(float_format='%.2f')}")
            consistency_rate_per_persona_df.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_consistency_across_models.csv"), index=False)
            
            plt.figure(figsize=(10, 7))
            sns.barplot(data=consistency_rate_per_persona_df, y='persona', x='ConsistencyRate', orient='h', palette='viridis')
            plt.title('Persona Consistency Across Models', fontsize=16)
            plt.xlabel('Consistency Rate (%)', fontsize=14)
            plt.ylabel('Persona', fontsize=14)
            plt.tight_layout()
            plt.savefig(f'{OUTPUT_DIR}/s2_persona_consistency_across_models.png', dpi=300); plt.close()
            logger.info("Persona consistency plot saved.")
        else:
            logger.warning("Could not create pivot table for persona consistency analysis.")
    else:
        logger.warning("Skipping persona consistency as model_votes_pivot_internal was not available.")


    # Predictability of personas (score-LLM_vote correlation, using score_columns and 'vote_numeric_for_analysis')
    logger.info("\nAnalyzing predictability of personas (from scores to LLM vote):")
    if score_columns and 'vote_numeric_for_analysis' in df.columns:
        persona_predictability_s2 = {}
        df_predictability_analysis = df.dropna(subset=score_columns + ['vote_numeric_for_analysis', 'persona'])
        for persona_name_pred in df_predictability_analysis['persona'].unique():
            persona_df_pred = df_predictability_analysis[df_predictability_analysis['persona'] == persona_name_pred]
            if len(persona_df_pred) < 2: continue # Need at least 2 for correlation
            
            corrs = []
            for col_pred in score_columns: # Use original list of score columns
                if persona_df_pred[col_pred].nunique() > 1 and persona_df_pred['vote_numeric_for_analysis'].nunique() > 1:
                    corrs.append(abs(persona_df_pred[col_pred].corr(persona_df_pred['vote_numeric_for_analysis'])))
            persona_predictability_s2[str(persona_name_pred)] = np.mean(corrs) if corrs else np.nan
        
        persona_predictability_df_s2 = pd.Series(persona_predictability_s2, name="Predictability").sort_values(ascending=False).reset_index().rename(columns={'index': 'persona'})
        logger.info(f"Persona predictability (avg abs score-vote correlation):\n{persona_predictability_df_s2.to_string(float_format='%.3f')}")
        persona_predictability_df_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_predictability.csv"), index=False)
        
        plt.figure(figsize=(10, 7))
        sns.barplot(data=persona_predictability_df_s2, y='persona', x='Predictability', orient='h', palette='mako')
        plt.title('Persona Predictability (Score-Vote Correlation)', fontsize=16)
        plt.xlabel('Average Absolute Correlation', fontsize=14)
        plt.ylabel('Persona', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/s2_persona_predictability.png', dpi=300); plt.close()
        logger.info("Persona predictability plot saved.")
    else:
        logger.warning("Skipping persona predictability: score columns or 'vote_numeric_for_analysis' missing.")


    # Persona voting extremity (based on 'vote' column)
    logger.info("\nAnalyzing persona voting extremity...")
    if 'persona' in df.columns and 'vote' in df.columns:
        try:
            persona_extremity_s2 = {}
            # Ensure 'vote' column is string for comparison
            df_vote_str_extremity = df['vote'].astype(str)
            for persona_name_ext in df['persona'].unique():
                persona_df_ext = df[df['persona'] == persona_name_ext]
                if not persona_df_ext.empty:
                    for_pct = (persona_df_ext[df_vote_str_extremity == LLM_VOTE_FOR_S2].shape[0] / len(persona_df_ext)) if len(persona_df_ext) > 0 else 0
                    extremity = abs(for_pct - 0.5) # Deviation from 0.5 (balanced)
                    persona_extremity_s2[str(persona_name_ext)] = extremity
                else:
                    persona_extremity_s2[str(persona_name_ext)] = np.nan

            persona_extremity_df_s2 = pd.Series(persona_extremity_s2).sort_values() # Sort for consistent plotting
            logger.info(f"Persona voting extremity (deviation from 0.5):\n{persona_extremity_df_s2.to_string(float_format='%.3f')}")
            persona_extremity_df_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_voting_extremity.csv"))

            if not persona_extremity_df_s2.empty:
                plt.figure(figsize=(10, 7));
                persona_extremity_df_s2.plot(kind='barh', colormap='coolwarm_r') # Use a diverging colormap
                plt.title('Persona Voting Extremity (Deviation from 50% Balanced Voting)', fontsize=16)
                plt.xlabel('Extremity (0 = Balanced, 0.5 = Always For/Against)', fontsize=14)
                plt.ylabel('Persona', fontsize=14); plt.grid(True, linestyle='--', alpha=0.7, axis='x')
                plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/s2_persona_extremity.png', dpi=300); plt.close()
                logger.info("Persona voting extremity plot and CSV saved.")
        except Exception as e:
            logger.error(f"Error in persona voting extremity analysis: {e}", exc_info=True)
    else:
        logger.warning("Skipping persona voting extremity: 'persona' or 'vote' column missing.")


    # Text analysis of persona reasoning (sentiment, word count, word freq, n-grams, wordclouds)
    if 'reason' in df.columns:
        logger.info("\nText analysis of persona reasoning:")
        df['reason_fillna_s2'] = df['reason'].fillna('').astype(str)

        # Sentiment analysis
        logger.info("  Calculating sentiment...")
        try:
            sia = SentimentIntensityAnalyzer() # Ensure it's initialized
            df['sentiment_compound_s2'] = df['reason_fillna_s2'].apply(lambda x: sia.polarity_scores(x)['compound'] if x.strip() else np.nan)
            persona_sentiment_s2_agg = df.dropna(subset=['sentiment_compound_s2']).groupby('persona')['sentiment_compound_s2'].mean().sort_values()
            logger.info(f"Average reasoning sentiment by persona:\n{persona_sentiment_s2_agg.to_string(float_format='%.3f')}")
            persona_sentiment_s2_agg.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_reason_sentiment.csv"))
            
            plt.figure(figsize=(10, 7))
            persona_sentiment_s2_agg.plot(kind='barh', colormap='PiYG')
            plt.title('Average Reasoning Sentiment by Persona', fontsize=16)
            plt.xlabel('Average Compound Sentiment Score', fontsize=14)
            plt.ylabel('Persona', fontsize=14)
            plt.grid(True, linestyle='--', alpha=0.7, axis='x')
            plt.tight_layout()
            plt.savefig(f'{OUTPUT_DIR}/s2_persona_reason_sentiment.png', dpi=300); plt.close()
            logger.info("Persona reasoning sentiment plot saved.")
        except Exception as e:
            logger.error(f"Error in sentiment analysis: {e}", exc_info=True)

        # Word count
        logger.info("  Calculating word count...")
        if 'reason_fillna_s2' in df.columns:
            df['word_count_reason_s2'] = df['reason_fillna_s2'].apply(lambda x: len(WORD_TOKENIZER.tokenize(x)) if x.strip() else 0)
            persona_word_count_s2_agg = df.dropna(subset=['word_count_reason_s2']).groupby('persona')['word_count_reason_s2'].agg(['mean', 'median', 'std']).sort_values(by='mean')
            logger.info(f"Reasoning word count stats by persona:\n{persona_word_count_s2_agg.to_string(float_format='%.1f')}")
            persona_word_count_s2_agg.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_reason_word_count.csv"))

            plt.figure(figsize=(12, 8))
            persona_word_count_s2_agg['mean'].plot(kind='barh', color='skyblue', xerr=persona_word_count_s2_agg['std'])
            plt.title('Average Reasoning Word Count by Persona', fontsize=16)
            plt.xlabel('Average Word Count', fontsize=14)
            plt.ylabel('Persona', fontsize=14)
            plt.grid(True, linestyle='--', alpha=0.7, axis='x')
            plt.tight_layout()
            plt.savefig(f'{OUTPUT_DIR}/s2_persona_reason_word_count.png', dpi=300); plt.close()
            logger.info("Persona reasoning word count plot saved.")
        else:
            logger.warning("Skipping word count as 'reason_fillna_s2' was not created.")

        logger.warning("Word frequency, N-gram, and WordCloud analyses are placeholders and have been removed.")

    # Patterns in agreement with real outcomes by persona (uses 'agreement_numeric')
    if 'agreement_numeric' in df.columns:
        df_persona_agree_s2 = df.dropna(subset=['agreement_numeric', 'persona'])
        if not df_persona_agree_s2.empty:
            logger.info("\nAnalyzing patterns in agreement with real outcomes by persona...")
            # Agreement by proposal category
            if 'new_category' in df_persona_agree_s2.columns:
                logger.info("  Persona agreement rate by proposal category:")
                try:
                    # Ensure 'new_category' and 'persona' are suitable for groupby (e.g., category or string)
                    df_persona_agree_s2['new_category'] = df_persona_agree_s2['new_category'].astype('category')
                    df_persona_agree_s2['persona'] = df_persona_agree_s2['persona'].astype('category')

                    persona_cat_agreement_s2 = df_persona_agree_s2.groupby(['persona', 'new_category'], observed=False)['agreement_numeric'].agg(['mean', 'count'])
                    persona_cat_agreement_s2['mean'] *= 100
                    persona_cat_pivot_s2 = persona_cat_agreement_s2['mean'].unstack(level='persona') # Persona as columns
                    
                    # Filter out categories/personas with too few samples for the heatmap
                    min_samples_cell_pca = 5 # Define a threshold for cell counts
                    persona_cat_pivot_s2_filtered = persona_cat_pivot_s2.where(persona_cat_agreement_s2['count'].unstack(level='persona') >= min_samples_cell_pca)

                    logger.info(f"Persona agreement rate by proposal category (pivot table, %):\n{persona_cat_pivot_s2_filtered.to_string(float_format='%.1f')}")
                    persona_cat_pivot_s2_filtered.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_agreement_by_category.csv"))

                    if not persona_cat_pivot_s2_filtered.dropna(how='all').empty:
                        plt.figure(figsize=(14, 10)); # Adjusted size
                        sns.heatmap(persona_cat_pivot_s2_filtered, annot=True, fmt='.1f', cmap='viridis', vmin=0, vmax=100, annot_kws={"size":8})
                        plt.title('Persona Agreement Rate (%) by Proposal Category', fontsize=16)
                        plt.xlabel("Persona"); plt.ylabel("Proposal Category")
                        plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0); plt.tight_layout()
                        plt.savefig(f'{OUTPUT_DIR}/s2_persona_agreement_by_category_heatmap.png', dpi=300); plt.close()
                        logger.info("Persona agreement by category heatmap saved.")
                    else:
                        logger.warning("Not enough data to plot persona agreement by category heatmap after filtering for min samples.")
                except Exception as e:
                    logger.error(f"Error in persona agreement by category analysis: {e}", exc_info=True)
            else:
                logger.warning("Skipping persona agreement by category: 'new_category' column missing.")

            # Agreement by ETH value (using 'eth_request_pct_bin' created from 'eth_request_pct')
            if 'eth_request_pct' in df_persona_agree_s2.columns:
                logger.info("  Persona agreement rate by ETH request size (using eth_request_pct bins):")
                try:
                    df_persona_agree_s2_eth = df_persona_agree_s2.dropna(subset=['eth_request_pct']).copy()
                    if not df_persona_agree_s2_eth.empty:
                        # Ensure eth_request_pct is numeric before qcut or cut
                        df_persona_agree_s2_eth.loc[:, 'eth_request_pct_numeric_pa'] = pd.to_numeric(df_persona_agree_s2_eth['eth_request_pct'], errors='coerce')
                        df_persona_agree_s2_eth.dropna(subset=['eth_request_pct_numeric_pa'], inplace=True)

                        if not df_persona_agree_s2_eth.empty:
                            bins_pct_pa = [-np.inf, 1, 5, 10, 50, np.inf] # Same bins as before
                            labels_pct_pa = ['<1%', '1-5%', '5-10%', '10-50%', '>50%']
                            # Use a temporary column for binning to avoid SettingWithCopyWarning if df_persona_agree_s2_eth is a slice
                            df_persona_agree_s2_eth.loc[:, 'eth_request_pct_bin'] = pd.cut(df_persona_agree_s2_eth['eth_request_pct_numeric_pa'], bins=bins_pct_pa, labels=labels_pct_pa, right=False)
                            
                            persona_eth_agreement_s2 = df_persona_agree_s2_eth.groupby(['persona', 'eth_request_pct_bin'])['agreement_numeric'].agg(['mean', 'count'])
                            persona_eth_agreement_s2['mean'] *= 100
                            persona_eth_pivot_s2 = persona_eth_agreement_s2['mean'].unstack(level='persona')
                            
                            min_samples_cell_pea = 5
                            persona_eth_pivot_s2_filtered = persona_eth_pivot_s2.where(persona_eth_agreement_s2['count'].unstack(level='persona') >= min_samples_cell_pea)

                            logger.info(f"Persona agreement rate by ETH request pct bin (%):\n{persona_eth_pivot_s2_filtered.to_string(float_format='%.1f')}")
                            persona_eth_pivot_s2_filtered.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_agreement_by_eth_request_pct.csv"))

                            if not persona_eth_pivot_s2_filtered.dropna(how='all').empty:
                                plt.figure(figsize=(12, 8));
                                sns.heatmap(persona_eth_pivot_s2_filtered, annot=True, fmt='.1f', cmap='viridis', vmin=0, vmax=100, annot_kws={"size":10})
                                plt.title('Persona Agreement Rate (%) by ETH Request Pct of Treasury', fontsize=16)
                                plt.xlabel("Persona"); plt.ylabel("ETH Request Pct Bin")
                                plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0); plt.tight_layout()
                                plt.savefig(f'{OUTPUT_DIR}/s2_persona_agreement_by_eth_request_pct_heatmap.png', dpi=300); plt.close()
                                logger.info("Persona agreement rate by ETH request pct heatmap saved.")
                            else:
                                logger.warning("Not enough data to plot persona agreement by ETH request pct heatmap after filtering.")
                        else:
                            logger.warning("No valid numeric 'eth_request_pct_numeric_pa' data for binning.")
                    else:
                        logger.warning("No data for persona agreement by ETH request pct after dropping NaNs.")
                except Exception as e:
                    logger.error(f"Error in persona agreement by ETH request size analysis: {e}", exc_info=True)
            else:
                logger.warning("Skipping persona agreement by ETH value: 'eth_request_pct' column missing.")


            # Agreement over time (using 'td_current_date' to create 'year_quarter')
            if 'td_current_date' in df_persona_agree_s2.columns and df_persona_agree_s2['td_current_date'].notna().any():
                logger.info("  Persona agreement rate over time:")
                try:
                    df_persona_time_s2 = df_persona_agree_s2.dropna(subset=['td_current_date']).copy()
                    if not df_persona_time_s2.empty:
                        # Ensure 'td_current_date' is datetime
                        if not pd.api.types.is_datetime64_any_dtype(df_persona_time_s2['td_current_date']):
                            df_persona_time_s2.loc[:, 'td_current_date'] = pd.to_datetime(df_persona_time_s2['td_current_date'], errors='coerce')
                        df_persona_time_s2.dropna(subset=['td_current_date'], inplace=True)

                        if not df_persona_time_s2.empty:
                            # Use a temporary column for year_quarter to avoid SettingWithCopyWarning
                            df_persona_time_s2.loc[:, 'year_quarter'] = pd.PeriodIndex(df_persona_time_s2['td_current_date'], freq='Q').astype(str)
                            persona_time_agreement_s2 = df_persona_time_s2.groupby(['persona', 'year_quarter'])['agreement_numeric'].mean() * 100
                            persona_time_pivot_s2 = persona_time_agreement_s2.unstack(level='persona') # Persona as columns for plotting lines
                            
                            logger.info(f"Persona agreement rate over time (Year-Quarter) - Head:\n{persona_time_pivot_s2.head().to_string(float_format='%.1f')}")
                            persona_time_pivot_s2.to_csv(os.path.join(OUTPUT_DIR, "s2_persona_agreement_over_time.csv"))

                            if not persona_time_pivot_s2.empty:
                                plt.figure(figsize=(15, 8))
                                for persona_col_time in persona_time_pivot_s2.columns:
                                    plt.plot(persona_time_pivot_s2.index, persona_time_pivot_s2[persona_col_time], marker='o', linestyle='-', label=str(persona_col_time))
                                plt.title('Persona Agreement Rate Over Time (Quarterly)', fontsize=16)
                                plt.xlabel('Year-Quarter', fontsize=14); plt.ylabel('Agreement Rate (%)', fontsize=14)
                                plt.xticks(rotation=45, ha='right'); plt.grid(True, linestyle='--', alpha=0.7)
                                plt.legend(title='Persona', bbox_to_anchor=(1.02, 1), loc='upper left'); plt.tight_layout()
                                plt.savefig(f'{OUTPUT_DIR}/s2_persona_agreement_over_time.png', dpi=300); plt.close()
                                logger.info("Persona agreement rate over time plot saved.")
                            else:
                                logger.warning("persona_time_pivot_s2 is empty. Skipping plot.")
                        else:
                            logger.warning("No valid date data in 'td_current_date' for persona agreement over time analysis.")
                    else:
                        logger.warning("No data for persona agreement over time after dropping NaNs from td_current_date.")
                except Exception as e:
                    logger.error(f"Error in persona agreement over time analysis: {e}", exc_info=True)
            else:
                logger.warning("Skipping persona agreement over time: 'td_current_date' column missing or all NaT.")

        else: # df_persona_agree_s2 is empty
            logger.warning("Not enough data for persona agreement pattern analysis after dropping NaNs from 'agreement_numeric'.")

# --- Summary ---
logger.info("\n" + "=" * 70)
logger.info("Stage 2 Analysis Summary")
logger.info("=" * 70)
logger.info(f"This summary provides key findings based on the analyses performed.")
if 'overall_vote_dist_df' in locals() and LLM_VOTE_FOR_S2 in overall_vote_dist_df.index:
    logger.info(f"- Overall 'For' vote percentage (LLM internal): {overall_vote_dist_df.loc[LLM_VOTE_FOR_S2, 'Percentage (%)']:.1f}%")
if 'proposal_agreement_model_internal' in locals() and not proposal_agreement_model_internal.empty:
    logger.info(f"- Average Cross-model vote agreement rate (internal): {proposal_agreement_model_internal.mean():.3f}")
if 'model_perf_df_s2_final' in locals() and not model_perf_df_s2_final.empty:
    logger.info(f"- Average model accuracy vs. real outcomes: {model_perf_df_s2_final['Accuracy'].mean():.3f}")
if 'consistency_rate_per_persona_df' in locals() and not consistency_rate_per_persona_df.empty:
    logger.info(f"- Average persona consistency rate across models: {consistency_rate_per_persona_df['ConsistencyRate'].mean():.2f}%")


num_plots_s2_final = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.png')])
num_csv_s2_final = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')])
logger.info(f"Generated {num_plots_s2_final} visualization charts and {num_csv_s2_final} CSV/TXT files in {OUTPUT_DIR}/ directory.")

logger.info(f"--- Stage 2: Multidimensional Exploratory Analysis Script Finished ---")