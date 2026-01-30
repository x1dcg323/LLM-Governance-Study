
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
import logging
import os
import traceback # For detailed error logging
import json # For JSONL processing

# --- 0. Configuration and Logging Setup ---
# Setup output directory for logs
LOG_DIR = 'dao_analysis_results/data_preprocessing_logs'
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"preprocess_main_dataset_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log")

# Remove any existing handlers to avoid duplicate logging
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

# Configure logging to output to both file and console
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- File Paths ---
# Input files
RAW_DATA_PARQUET_PATH = 'dataset/analysis_dataset_full_new.parquet'
RAW_DATA_JSONL_PATH = 'dataset/analysis_dataset_full_new.jsonl'

# Output files
OUTPUT_DATA_DIR = 'results/processed_data'
PROCESSED_DATA_PARQUET_PATH = os.path.join(OUTPUT_DATA_DIR, 'analysis_dataset_processed.parquet')
PROCESSED_DATA_JSONL_PATH = os.path.join(OUTPUT_DATA_DIR, 'analysis_dataset_processed.jsonl')

# --- Constants and Configuration ---
# Column for uniqueness check. Set to None to skip.
UNIQUE_ID_COLUMN = 'task_id'

# Expected score range
SCORE_MIN = 1
SCORE_MAX = 5

# Standard labels for outcomes and votes
REAL_OUTCOME_POSITIVE_LABEL = 'Passed'
REAL_OUTCOME_NEGATIVE_LABEL = 'Failed'
VALID_REAL_OUTCOMES = [REAL_OUTCOME_POSITIVE_LABEL, REAL_OUTCOME_NEGATIVE_LABEL]

LLM_VOTE_FOR = 'For'
LLM_VOTE_AGAINST = 'Against'
LLM_VOTE_ABSTAIN = 'Abstain'

# --- 1. Data Loading Function ---
def load_data(parquet_path=None, jsonl_path=None):
    """
    Loads data preferentially from a Parquet file, falling back to a JSONL file.
    """
    df_loaded = None
    source_path = "Unknown"

    if parquet_path and os.path.exists(parquet_path):
        try:
            logger.info(f"Attempting to load data from Parquet file: {parquet_path}")
            df_loaded = pd.read_parquet(parquet_path)
            source_path = parquet_path
            logger.info(f"Successfully loaded data from Parquet. Shape: {df_loaded.shape}")
        except Exception as e:
            logger.warning(f"Failed to load Parquet: {e}. Attempting JSONL fallback if provided.")
            df_loaded = None

    if df_loaded is None and jsonl_path and os.path.exists(jsonl_path):
        try:
            logger.info(f"Attempting to load data from JSONL file: {jsonl_path}")
            data = []
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as json_e:
                        logger.warning(f"Skipping invalid JSON on line {i+1} in {jsonl_path}: {json_e}")
                        continue
            
            if data:
                df_loaded = pd.DataFrame(data)
                source_path = jsonl_path
                logger.info(f"Successfully loaded data from JSONL. Shape: {df_loaded.shape}")
            else:
                logger.warning(f"JSONL file {jsonl_path} is empty or contains only invalid lines.")
                df_loaded = None
        except Exception as e:
            logger.error(f"An error occurred during JSONL loading: {e}", exc_info=True)
            df_loaded = None

    if df_loaded is None:
        logger.error("Error: Failed to load data from any provided source.")
        return None, None
    
    logger.info(f"Data loaded from: {source_path}")
    logger.info(f"Original columns: {df_loaded.columns.tolist()}")
    return df_loaded, source_path

# --- 2. Main Preprocessing Logic ---
def preprocess_main_dataset(df_input):
    """
    Applies a series of preprocessing steps to the raw dataset.
    """
    if df_input is None or df_input.empty:
        logger.error("Input DataFrame is empty. Halting preprocessing.")
        return None
    
    df = df_input.copy()

    # --- 2.1 Uniqueness Check ---
    logger.info("Step 2.1: Checking for uniqueness of the key ID column...")
    if UNIQUE_ID_COLUMN and UNIQUE_ID_COLUMN in df.columns:
        if df[UNIQUE_ID_COLUMN].isnull().any():
            logger.warning(f"Warning: Key ID column '{UNIQUE_ID_COLUMN}' contains {df[UNIQUE_ID_COLUMN].isnull().sum()} null values.")
        if df[UNIQUE_ID_COLUMN].duplicated().any():
            duplicate_ids = df[df[UNIQUE_ID_COLUMN].duplicated(keep=False)][UNIQUE_ID_COLUMN].unique()
            logger.warning(f"Warning: Found {len(duplicate_ids)} duplicate values in '{UNIQUE_ID_COLUMN}'. Example duplicates: {list(duplicate_ids)[:5]}")
        else:
            logger.info(f"Uniqueness check passed for '{UNIQUE_ID_COLUMN}' (no duplicates found).")
    elif UNIQUE_ID_COLUMN:
        logger.warning(f"Key ID column '{UNIQUE_ID_COLUMN}' not found in DataFrame. Skipping uniqueness check.")

    # --- 2.2 Standardize Categorical String Fields ---
    logger.info("Step 2.2: Standardizing categorical string fields...")
    for col in ['vote', 'real_outcome']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
            logger.info(f"Column '{col}' standardized (strip and title case).")
        else:
            logger.warning(f"Standardization target column '{col}' not found in DataFrame.")
    
    # Special normalization for 'vote' column to handle variations of 'Abstain'
    if 'vote' in df.columns:
        # Use regex to robustly match 'abs' or 'abstain', ignoring case and surrounding whitespace
        df['vote'] = df['vote'].str.replace(r'^\s*abs(tain)?\s*$', LLM_VOTE_ABSTAIN, regex=True, case=False)
        logger.info(f"Variations of 'Abstain' in 'vote' column unified to '{LLM_VOTE_ABSTAIN}'.")

    # --- 2.3 Process Score Columns ---
    logger.info("Step 2.3: Processing score columns...")
    actual_score_cols = [col_name for col_name in df.columns if col_name.startswith('score_')]

    if not actual_score_cols:
        logger.warning("No columns starting with 'score_' found. Skipping score processing.")
    else:
        logger.info(f"Dynamically identified score columns: {actual_score_cols}")
        for col in actual_score_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            out_of_range_mask = (df[col] < SCORE_MIN) | (df[col] > SCORE_MAX)
            if out_of_range_mask.any():
                out_of_range_values = df.loc[out_of_range_mask, col].unique()
                logger.warning(f"Warning: Found {out_of_range_mask.sum()} out-of-range values in '{col}'. Examples: {list(out_of_range_values)[:5]}. Clipping to range [{SCORE_MIN}, {SCORE_MAX}].")
                df[col] = df[col].clip(lower=SCORE_MIN, upper=SCORE_MAX)
            else:
                logger.info(f"Values in '{col}' are within the expected range [{SCORE_MIN}, {SCORE_MAX}] or are NaN.")

        # Impute missing scores with the median
        missing_scores_before = df[actual_score_cols].isnull().sum()
        if missing_scores_before.sum() > 0:
            logger.info(f"Missing score counts before imputation:\n{missing_scores_before[missing_scores_before > 0].to_string()}")
            imputer = SimpleImputer(strategy='median')
            df[actual_score_cols] = imputer.fit_transform(df[actual_score_cols])
            logger.info("Successfully imputed missing score values using the median.")
        else:
            logger.info("No missing values found in score columns. No imputation needed.")

    # --- 2.4 Global Missing Value Analysis ---
    logger.info("Step 2.4: Conducting global missing value analysis...")
    missing_summary = df.isnull().sum()
    missing_percentage = (missing_summary / len(df)) * 100
    missing_df = pd.DataFrame({'Missing Count': missing_summary, 'Missing Percentage (%)': missing_percentage.round(2)})
    significant_missing = missing_df[missing_df['Missing Count'] > 0].sort_values(by='Missing Count', ascending=False)
    
    if not significant_missing.empty:
        logger.info(f"Columns with missing values (descending order):\n{significant_missing.to_string()}")
    else:
        logger.info("No missing values found in the dataset (post score imputation).")

    # --- 2.5 Calculate Standardized 'agreement_numeric' ---
    logger.info("Step 2.5: Calculating standardized 'agreement_numeric' column...")
    def calculate_agreement(row):
        llm_vote = row.get('vote')
        real_outcome = row.get('real_outcome')

        if pd.isna(llm_vote) or pd.isna(real_outcome) or llm_vote == LLM_VOTE_ABSTAIN or real_outcome not in VALID_REAL_OUTCOMES:
            return np.nan
        
        llm_decision_passed = (llm_vote == LLM_VOTE_FOR)
        real_decision_passed = (real_outcome == REAL_OUTCOME_POSITIVE_LABEL)
        
        return 1 if llm_decision_passed == real_decision_passed else 0

    if 'vote' in df.columns and 'real_outcome' in df.columns:
        df['agreement_numeric'] = df.apply(calculate_agreement, axis=1)
        valid_comparisons = df['agreement_numeric'].notna().sum()
        total_rows = len(df)
        if valid_comparisons > 0:
            agreement_rate = df['agreement_numeric'].mean() * 100
            logger.info(f"'agreement_numeric' calculated. Valid comparisons: {valid_comparisons}/{total_rows}. Overall agreement rate: {agreement_rate:.2f}%.")
        else:
            logger.warning("No valid rows found to calculate 'agreement_numeric'.")
    else:
        logger.error("Error: Missing 'vote' or 'real_outcome' columns. Cannot calculate 'agreement_numeric'.")
        df['agreement_numeric'] = np.nan

    # --- 2.6 Calculate Other Derived Features ---
    logger.info("Step 2.6: Calculating other derived features...")
    # (a) avg_score
    if actual_score_cols:
        df['avg_score'] = df[actual_score_cols].mean(axis=1)
        logger.info("Calculated 'avg_score' column.")
    else:
        logger.info("No score columns found, skipping 'avg_score' calculation.")

    # (b) eth_request_pct
    if 'total_value_eth' in df.columns and 'td_current_eth_balance' in df.columns:
        # Ensure columns are numeric, coercing errors
        eth_balance = pd.to_numeric(df['td_current_eth_balance'], errors='coerce')
        eth_request = pd.to_numeric(df['total_value_eth'], errors='coerce')
        
        # Calculate percentage where denominator is valid (not null and > 0)
        valid_denom_mask = (eth_balance.notna()) & (eth_balance > 1e-9)
        df['eth_request_pct'] = np.nan
        df.loc[valid_denom_mask, 'eth_request_pct'] = (eth_request.loc[valid_denom_mask] / eth_balance.loc[valid_denom_mask]) * 100
        logger.info("Calculated 'eth_request_pct' column.")
    else:
        logger.warning("Missing 'total_value_eth' or 'td_current_eth_balance'. Cannot calculate 'eth_request_pct'.")

    # --- 2.7 Final Column Cleanup ---
    logger.info("Step 2.7: Dropping intermediate columns...")
    cols_to_drop = ['scores']  # The original dictionary-like column
    existing_cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    if existing_cols_to_drop:
        df = df.drop(columns=existing_cols_to_drop)
        logger.info(f"Dropped intermediate columns: {existing_cols_to_drop}")
    
    return df

# --- Main Execution Block ---
if __name__ == "__main__":
    logger.info("--- Data Preprocessing Script Started ---")

    df_raw, loaded_file = load_data(parquet_path=RAW_DATA_PARQUET_PATH, jsonl_path=RAW_DATA_JSONL_PATH)

    if df_raw is not None and not df_raw.empty:
        df_processed = preprocess_main_dataset(df_raw)

        if df_processed is not None and not df_processed.empty:
            logger.info("--- Saving Processed Datasets ---")
            os.makedirs(OUTPUT_DATA_DIR, exist_ok=True) # Ensure output directory exists

            try:
                # Save to Parquet
                logger.info(f"Saving to Parquet: {PROCESSED_DATA_PARQUET_PATH}")
                df_processed.to_parquet(PROCESSED_DATA_PARQUET_PATH, index=False)
                logger.info(f"Successfully saved processed data (Parquet). Final shape: {df_processed.shape}")
                logger.info(f"Parquet file path: {os.path.abspath(PROCESSED_DATA_PARQUET_PATH)}")
            except Exception as e:
                logger.error(f"FATAL: Error saving processed data to Parquet: {e}", exc_info=True)

            try:
                # Save to JSONL using chunk-based approach to avoid memory issues
                logger.info(f"Saving to JSONL: {PROCESSED_DATA_JSONL_PATH}")
                chunk_size = 1000  # Process 1000 rows at a time
                total_rows = len(df_processed)
                
                with open(PROCESSED_DATA_JSONL_PATH, 'w', encoding='utf-8') as f:
                    for i in range(0, total_rows, chunk_size):
                        chunk = df_processed.iloc[i:i+chunk_size]
                        # Convert chunk to JSONL format directly, preserving original precision
                        chunk_jsonl = chunk.to_json(
                            orient='records',
                            lines=True,
                            date_format='iso',
                            force_ascii=False
                        )
                        # Write the chunk directly to file
                        f.write(chunk_jsonl)
                        
                        # Log progress
                        processed_rows = min(i + chunk_size, total_rows)
                        logger.info(f"Progress: {processed_rows}/{total_rows} rows written to JSONL")
                
                logger.info(f"Successfully saved processed data (JSONL) using chunk-based approach.")
                logger.info(f"JSONL file path: {os.path.abspath(PROCESSED_DATA_JSONL_PATH)}")
            except Exception as e:
                logger.error(f"FATAL: Error saving processed data to JSONL: {e}", exc_info=True)
        else:
            logger.error("Data preprocessing failed. No processed DataFrame was generated.")
    else:
        logger.info("No data was loaded. Preprocessing script did not execute main logic.")

    logger.info("--- Data Preprocessing Script Finished ---")