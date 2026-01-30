"""
LLM-DAO Governance Simulation Stage 3.2 Preparation & Data Extraction 
================================================================================
Calculates proposal-level agreement and variance metrics from preprocessed data,
selects representative cases for qualitative analysis,
defines a function to extract detailed data, AND extracts data for selected cases.
"""

import pandas as pd
import numpy as np
# import matplotlib.pyplot as plt # Not strictly needed for this script's core logic
# import seaborn as sns           # Not strictly needed for this script's core logic
import json
import os
import datetime
import sys
import warnings
import logging # Using standard logging module
import traceback

warnings.filterwarnings('ignore')

# --- 0. Basic Configuration and Logging Setup ---
SCRIPT_NAME = "stage3_2_case_prep_extraction"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results' # Main output directory

# Define the output directory directly under the base directory
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')

# Standard logging setup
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

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_colwidth', None)

logger.info(f"--- Stage 3.2: Case Analysis Preparation & Data Extraction Script Started ---")
logger.info(f"Analysis results will be saved to: {OUTPUT_DIR}/")
logger.info(f"Console output is being logged to: {LOG_FILE}")


# --- Configuration ---
PROCESSED_DATA_PATH = "dataset/analysis_dataset_processed.parquet"
POSITIVE_LABEL = 'Passed' 
NEGATIVE_LABEL = 'Failed'
# LABELS = [POSITIVE_LABEL, NEGATIVE_LABEL] # Not directly used in this script's core logic after preproc

# Case Selection Thresholds
AGREEMENT_HIGH_THR = 0.90
AGREEMENT_LOW_THR = 0.10
CONTROVERSY_LOW_FOR_RATE = 0.40
CONTROVERSY_HIGH_FOR_RATE = 0.60
# CONTROVERSY_STD_DEV_THR = 0.45 # This was commented out in original
N_CASES_PER_CATEGORY = 5

# --- 1. Load Preprocessed Data ---
logger.info(f"Loading preprocessed data from: {PROCESSED_DATA_PATH}")
try:
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    logger.info(f"Successfully loaded preprocessed dataset. Shape: {df.shape}")
    logger.info(f"Input data file used: {PROCESSED_DATA_PATH}")
except FileNotFoundError:
    logger.error(f"FATAL: Preprocessed data file '{PROCESSED_DATA_PATH}' not found.")
    sys.exit(1)
except Exception as e:
    logger.error(f"FATAL: Error loading preprocessed data: {e}", exc_info=True)
    sys.exit(1)

# --- 2. Basic Data Checks and Type Conversions ---
# Ensure key columns for grouping and analysis exist
required_cols = ['proposal_id', 'vote', 'persona', 'model', 'task_id', 'real_outcome', 'agreement_numeric'] + \
                [col for col in df.columns if col.startswith('score_')]
missing_cols = [col for col in required_cols if col not in df.columns and col != 'avg_score' and col != 'eth_request_pct'] # avg_score/eth_req_pct are derived
if missing_cols:
    logger.error(f"FATAL: Essential columns missing from preprocessed data: {missing_cols}. Cannot proceed.")
    sys.exit(1)

# Convert categorical columns if they were read as objects from Parquet
logger.info("Ensuring correct dtypes for key categorical columns...")
for col in ['vote', 'persona', 'model', 'real_outcome', 'new_category']:
    if col in df.columns:
        if df[col].isnull().any() and df[col].dtype != 'category':
             logger.info(f"Column '{col}' contains NaNs and is not category. Converting to string then category.")
             df[col] = df[col].astype(str).astype('category')
        elif df[col].dtype != 'category':
             df[col] = df[col].astype('category')
logger.info("Categorical column dtypes checked/set.")

# The 'agreement_numeric' column from preprocessed data already reflects:
# - LLM 'Abstain' votes result in NaN for 'agreement_numeric'.
# - Real_outcomes other than 'Passed'/'Failed' also result in NaN for 'agreement_numeric'.
# Therefore, explicit filtering of votes is no longer necessary.

# --- 3. Calculate Proposal-Level Metrics ---
logger.info("\nCalculating proposal-level metrics using preprocessed 'agreement_numeric'...")

# Create 'vote_numeric_binary_for_agg' for avg_for_rate and vote_std_dev
# This should only consider 'For' (1) and 'Against' (0) votes from LLM
df_for_proposal_agg = df[df['vote'].astype(str) != 'Abstain'].copy()
if 'vote' in df_for_proposal_agg.columns:
    df_for_proposal_agg['vote_numeric_binary_for_agg'] = df_for_proposal_agg['vote'].astype(str).map({'For': 1, 'Against': 0})
else:
    logger.error("FATAL: 'vote' column missing, cannot calculate 'vote_numeric_binary_for_agg'.")
    df_for_proposal_agg['vote_numeric_binary_for_agg'] = np.nan # Add as NaN to prevent immediate crash


# Define aggregation dictionary
agg_dict = {
    'agreement_rate': ('agreement_numeric', 'mean'),
    'run_count': ('task_id', 'count'),
    'real_outcome_display': ('real_outcome', 'first')
}
# Add optional metadata if they exist
optional_meta_cols = ['new_category', 'total_value_eth', 'desc_length', 'eth_request_pct']

for col_meta in optional_meta_cols:
    if col_meta in df.columns: # Check if the column exists in the loaded df
        agg_dict[col_meta] = (col_meta, 'first')
        logger.info(f"Added '{col_meta}' to proposal summary aggregation (using 'first').")
    else:
        logger.warning(f"Metadata column '{col_meta}' not found in DataFrame. It will not be in proposal_summary.")

# Perform primary aggregation on the full df
if 'proposal_id' in df.columns:
    proposal_summary = df.groupby('proposal_id').agg(**agg_dict).reset_index()

    # Calculate and merge vote_std_dev and avg_for_rate from df_for_proposal_agg
    if 'vote_numeric_binary_for_agg' in df_for_proposal_agg.columns and 'proposal_id' in df_for_proposal_agg.columns:
        proposal_vote_tendency = df_for_proposal_agg.groupby('proposal_id').agg(
            vote_std_dev=('vote_numeric_binary_for_agg', 'std'),
            avg_for_rate=('vote_numeric_binary_for_agg', 'mean'),
            valid_vote_runs=('vote_numeric_binary_for_agg', 'count')
        ).reset_index()
        
        proposal_summary = pd.merge(proposal_summary, proposal_vote_tendency, on='proposal_id', how='left')
        proposal_summary['vote_std_dev'] = proposal_summary['vote_std_dev'].fillna(0)
        logger.info("Calculated and merged 'vote_std_dev', 'avg_for_rate', and 'valid_vote_runs' at proposal level.")
    else:
        logger.warning("Could not calculate/merge 'vote_std_dev' and 'avg_for_rate' due to missing columns.")
        proposal_summary['vote_std_dev'] = np.nan
        proposal_summary['avg_for_rate'] = np.nan
        proposal_summary['valid_vote_runs'] = 0

    logger.info(f"Calculated summary metrics for {len(proposal_summary)} unique proposals.")
    logger.info(f"Columns in proposal_summary: {proposal_summary.columns.tolist()}") # Log columns to verify
    logger.info(f"Proposal summary preview (first 5 rows):\n{proposal_summary.head().to_string()}")
    proposal_summary_filename = os.path.join(OUTPUT_DIR, 's3_2_proposal_summary_metrics.csv')
    try:
        proposal_summary.to_csv(proposal_summary_filename, index=False, encoding='utf-8-sig')
        logger.info(f"Proposal summary metrics saved to: {proposal_summary_filename}")
    except Exception as e:
        logger.error(f"Error saving proposal summary metrics: {e}", exc_info=True)
else:
    logger.error("FATAL: 'proposal_id' column missing from main DataFrame. Cannot create proposal_summary.")
    proposal_summary = pd.DataFrame() # Create empty df to avoid later errors if script continues


# --- 4. Select Representative Cases ---
logger.info("\nSelecting representative cases based on proposal-level metrics...")
selected_cases = {}
def select_cases(df_summary, conditions, sort_by_col='run_count', n_select=N_CASES_PER_CATEGORY):
    try:
        # This basic check attempts to identify columns used in the filter conditions
        relevant_cols_for_condition = []
        if isinstance(conditions, pd.Series): # Simple boolean Series
            pass
        elif isinstance(conditions, tuple): # For combined conditions
            for cond_part in conditions:
                if isinstance(cond_part, pd.Series):
                    if cond_part.name and cond_part.name in df_summary.columns:
                        relevant_cols_for_condition.append(cond_part.name)
        
        filtered_df = df_summary.loc[conditions]
        if sort_by_col not in filtered_df.columns:
            logger.warning(f"Sort column '{sort_by_col}' not in filtered_df for case selection. Defaulting to no sort.")
            return filtered_df.head(n_select)['proposal_id'].tolist() if 'proposal_id' in filtered_df.columns else []

        return filtered_df.sort_values(by=sort_by_col, ascending=False).head(n_select)['proposal_id'].tolist()
    except KeyError as ke:
        logger.warning(f"KeyError during case selection (column likely missing or condition invalid): {ke}. Skipping this category.")
        return []
    except Exception as exc:
        logger.error(f"Generic error during case selection: {exc}", exc_info=True)
        return []

if 'agreement_rate' in proposal_summary.columns and 'real_outcome_display' in proposal_summary.columns:
    proposal_summary['real_outcome_display_str'] = proposal_summary['real_outcome_display'].astype(str) # Ensure string for comparison

    selected_cases['High Concordance - Passed'] = select_cases(proposal_summary,
        (proposal_summary['agreement_rate'] >= AGREEMENT_HIGH_THR) & (proposal_summary['real_outcome_display_str'] == POSITIVE_LABEL))
    selected_cases['High Concordance - Failed'] = select_cases(proposal_summary,
        (proposal_summary['agreement_rate'] >= AGREEMENT_HIGH_THR) & (proposal_summary['real_outcome_display_str'] == NEGATIVE_LABEL))
    selected_cases['High Discordance - FP Dominant (Pred Pass, Real Fail)'] = select_cases(proposal_summary,
        (proposal_summary['agreement_rate'] <= AGREEMENT_LOW_THR) & (proposal_summary['real_outcome_display_str'] == NEGATIVE_LABEL))
    selected_cases['High Discordance - FN Dominant (Pred Fail, Real Pass)'] = select_cases(proposal_summary,
        (proposal_summary['agreement_rate'] <= AGREEMENT_LOW_THR) & (proposal_summary['real_outcome_display_str'] == POSITIVE_LABEL))
else:
    logger.warning("Skipping High Concordance/Discordance case selection: 'agreement_rate' or 'real_outcome_display' missing.")

if 'avg_for_rate' in proposal_summary.columns:
    selected_cases['High Controversy (Vote Rate Near 50%)'] = select_cases(proposal_summary,
        (proposal_summary['avg_for_rate'] >= CONTROVERSY_LOW_FOR_RATE) & (proposal_summary['avg_for_rate'] <= CONTROVERSY_HIGH_FOR_RATE))
else:
    logger.warning("Skipping High Controversy (Rate) case selection: 'avg_for_rate' missing.")


logger.info("\nSelected Case Proposal IDs:")
selected_cases_filtered = {k: v for k, v in selected_cases.items() if v} # Filter out empty categories
all_selected_ids = []
for category, ids in selected_cases_filtered.items():
    logger.info(f"- {category}: {ids}")
    all_selected_ids.extend(ids)
unique_selected_ids = sorted(list(set(all_selected_ids))) # Ensure unique and sort
logger.info(f"\nTotal unique proposals selected for detailed extraction: {len(unique_selected_ids)}")

selected_cases_filename = os.path.join(OUTPUT_DIR, 's3_2_selected_case_proposal_ids.json')
try:
    with open(selected_cases_filename, 'w', encoding='utf-8') as f_json:
        json.dump(selected_cases_filtered, f_json, indent=4)
    logger.info(f"Selected case IDs saved to: {selected_cases_filename}")
except Exception as e:
    logger.error(f"Error saving selected case IDs: {e}", exc_info=True)


# --- 5. Data Extraction Function Definition ---
logger.info("\nDefining data extraction function `get_proposal_details`...")
# Score columns are dynamically identified from the input data_df for robustness.
def get_proposal_details(proposal_ids, data_df):
    if not proposal_ids or data_df is None or data_df.empty:
        logger.warning("get_proposal_details: Empty proposal list or DataFrame provided.")
        return None
    results = {}
    if 'proposal_id' not in data_df.columns:
        logger.error("get_proposal_details: 'proposal_id' column missing in DataFrame.")
        return None
    
    data_df['proposal_id'] = data_df['proposal_id'].astype(str)
    proposal_id_list_str = [str(pid) for pid in proposal_ids]

    score_columns = [col for col in data_df.columns if col.startswith('score_') and col not in ['avg_score', 'score_std', 'score_range']]

    metadata_cols = [
        'proposal_id', 'proposer', 'proposer_ens', 'state', 'real_outcome', 'desc_length',
        'new_category', 'for_votes', 'against_votes', 'abstain_votes', 'total_votes',
        'quorum_votes', 'unique_voters_count', 'total_supply', 'start_block', 'end_block',
        'canceled', 'vetoed', 'executed', 'tx_count', 'unique_targets', 'unique_signatures',
        'has_eth_transfer', 'total_value_eth', 'avg_auction_price_eth', 'td_current_date',
        'td_current_total_usdc_value', 'td_change90d_total_usdc_value_change_pct',
        'td_change1y_total_usdc_value_change_pct',
    ]
    metadata_cols = [col for col in metadata_cols if col in data_df.columns]
    
    # Extract unique metadata per proposal
    proposal_metadata_df = data_df[data_df['proposal_id'].isin(proposal_id_list_str)][metadata_cols].drop_duplicates(subset=['proposal_id']).set_index('proposal_id')

    # Extract all simulation runs for the selected proposals
    selected_runs_df = data_df[data_df['proposal_id'].isin(proposal_id_list_str)].copy()
    run_detail_cols = ['task_id', 'model', 'persona', 'temperature', 'vote', 'reason'] + score_columns # Add temperature
    # Include avg_score if it exists
    if 'avg_score' in data_df.columns: run_detail_cols.append('avg_score')
    run_detail_cols = [col for col in run_detail_cols if col in selected_runs_df.columns]
    
    if 'proposal_id' not in run_detail_cols: run_detail_cols.insert(0, 'proposal_id')
    selected_runs_df = selected_runs_df[run_detail_cols]

    for proposal_id_str in proposal_id_list_str:
        meta_data_dict = None
        if proposal_id_str in proposal_metadata_df.index:
            meta_series = proposal_metadata_df.loc[proposal_id_str]
            meta_data_dict = {}
            for idx, val in meta_series.items():
                if pd.isna(val): meta_data_dict[idx] = None
                elif isinstance(val, pd.Timestamp): meta_data_dict[idx] = val.isoformat()
                elif isinstance(val, (np.integer, np.int64, np.int32)): meta_data_dict[idx] = int(val) # Handle numpy integers
                elif isinstance(val, (np.floating, np.float64, np.float32)): meta_data_dict[idx] = float(val) # Handle numpy floats
                elif hasattr(val, 'name') and isinstance(val.dtype, pd.CategoricalDtype): meta_data_dict[idx] = str(val) # Handle pandas CategoricalDtype
                else: meta_data_dict[idx] = val
        else:
            logger.warning(f"get_proposal_details: Metadata not found for proposal_id {proposal_id_str}")

        runs_list = []
        proposal_runs_subset_df = selected_runs_df[selected_runs_df['proposal_id'] == proposal_id_str]
        if not proposal_runs_subset_df.empty:
            # Drop 'proposal_id' from runs before converting to dict if it was added for selection
            cols_for_runs_dict = [col for col in run_detail_cols if col != 'proposal_id']
            for record in proposal_runs_subset_df[cols_for_runs_dict].to_dict('records'):
                for score_c in score_columns:
                    if score_c in record and pd.isna(record[score_c]):
                        record[score_c] = None
                if 'avg_score' in record and pd.isna(record['avg_score']):
                    record['avg_score'] = None
                runs_list.append(record)
        
        results[proposal_id_str] = {'metadata': meta_data_dict, 'runs': runs_list}
        
    logger.info(f"Extraction function defined. Ready to extract details for {len(proposal_ids)} proposals.")
    return results

# --- 6. Extract and Save Details for All Selected Cases ---
logger.info("\n" + "=" * 70)
logger.info("Extracting and Saving Details for Selected Cases")
logger.info("=" * 70)

if unique_selected_ids:
    logger.info(f"Extracting details for {len(unique_selected_ids)} unique selected proposals...")
    # Pass the main DataFrame 'df' which contains all columns including 'reason' and preprocessed scores
    all_case_details = get_proposal_details(unique_selected_ids, df)

    if all_case_details is not None:
        extracted_details_filename = os.path.join(OUTPUT_DIR, 's3_2_selected_case_details.json')
        try:
            with open(extracted_details_filename, 'w', encoding='utf-8') as f_json_out:
                json.dump(all_case_details, f_json_out, indent=2, default=str) # default=str for any remaining non-serializable
            logger.info(f"Successfully extracted and saved details for {len(all_case_details)} proposals to {extracted_details_filename}")
        except Exception as e:
            logger.error(f"Error saving extracted case details: {e}", exc_info=True)
    else:
        logger.warning("No details extracted, get_proposal_details returned None.")
else:
    logger.info("No cases were selected based on the criteria. Skipping detail extraction.")


# --- End of Script ---
logger.info("\n" + "=" * 70)
logger.info("Stage 3.2 Preparation & Extraction Complete")
logger.info("=" * 70)
logger.info("Proposal summary metrics calculated and saved.")
logger.info("Representative case IDs selected and saved.")
logger.info("Detailed data for selected cases (if any) extracted and saved to 's3_2_selected_case_details.json'.")
logger.info(f"\nNext Step: Analyze the contents of 's3_2_selected_case_details.json' to perform qualitative analysis.")
logger.info(f"Full console output logged to: {LOG_FILE}")