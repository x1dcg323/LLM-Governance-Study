import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os
import datetime
import sys
import logging
import traceback

# --- 0. Configuration and Logging Setup ---
SCRIPT_NAME = "analyse_divergence_drivers"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configure logging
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

# --- File Paths ---
# Input files
COMMITTEE_DECISIONS_PATH = 'results/analyse_committee_decision_20250721_163131/committee_decision_analysis.csv' # <-- IMPORTANT: Update this path to your actual file
ALL_FEATURES_PATH = 'dataset/analysis_dataset_processed.parquet'

# Output files
REGRESSION_SUMMARY_PATH = os.path.join(OUTPUT_DIR, 'divergence_regression_summary.txt')
REGRESSION_RESULTS_CSV_PATH = os.path.join(OUTPUT_DIR, 'divergence_regression_results.csv')

def main():
    logger.info(f"--- {SCRIPT_NAME} Script Started ---")
    logger.info(f"Results will be saved to: {OUTPUT_DIR}")

    # --- 1. Load and Merge Data ---
    logger.info("\n--- STEP 1: Loading and Merging Data ---")
    try:
        logger.info(f"Loading committee decisions from: {COMMITTEE_DECISIONS_PATH}")
        df_committee = pd.read_csv(COMMITTEE_DECISIONS_PATH)
        
        logger.info(f"Loading feature data from: {ALL_FEATURES_PATH}")
        df_features = pd.read_parquet(ALL_FEATURES_PATH)
        
        # We only need the unique proposal features, not all 21k+ rows
        df_proposal_features = df_features.drop_duplicates(subset='proposal_id').copy()
        df_committee['proposal_id'] = df_committee['proposal_id'].astype(str)
        df_proposal_features['proposal_id'] = df_proposal_features['proposal_id'].astype(str)
        # Merge the datasets
        df_analysis = pd.merge(df_committee, df_proposal_features, on='proposal_id', how='left')
        
        # Filter for valid rows for regression
        # We need a valid divergence flag and no missing data in our features
        target_variable = 'rational_dominant_committee_divergence_flag' # <-- Define the target variable

        if target_variable not in df_analysis.columns:
            logger.error(f"FATAL: Target variable '{target_variable}' not found in the merged data.")
            sys.exit(1)
            
        df_analysis = df_analysis.dropna(subset=[target_variable])
        logger.info(f"Data merged successfully. Shape for analysis: {df_analysis.shape}")

    except FileNotFoundError as e:
        logger.error(f"FATAL: A required data file was not found. Please check paths. Error: {e}", exc_info=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"FATAL: An error occurred during data loading and merging: {e}", exc_info=True)
        sys.exit(1)

    # --- 2. Define Variables for the Model ---
    logger.info("\n--- STEP 2: Defining Model Variables ---")
    y = df_analysis[target_variable]
    
    numerical_features = [
        'desc_length', 'total_value_eth', 'eth_request_pct',
        'avg_auction_price_eth', 'td_current_total_usdc_value', 'td_current_eth_usdc_price',
        'td_change90d_total_usdc_value_change_pct', 'td_change1y_total_usdc_value_change_pct'
    ]
    categorical_features = ['new_category']
    
    # Check if all feature columns exist
    missing_features = [f for f in numerical_features + categorical_features if f not in df_analysis.columns]
    if missing_features:
        logger.error(f"FATAL: The following feature columns are missing from the merged dataset: {missing_features}")
        sys.exit(1)
        
    X = df_analysis[numerical_features + categorical_features]
    logger.info(f"Predicting '{target_variable}' using {len(numerical_features)} numerical and {len(categorical_features)} categorical features.")
    logger.info(f"Number of proposals for regression: {len(y)}")

    # --- 3. Preprocessing Pipeline ---
    # (This part is for creating the design matrix for statsmodels)
    logger.info("\n--- STEP 3: Preprocessing Features ---")
    # Define transformers for different column types
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', drop='first')
    
    # Create the preprocessor object
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )
    
    # Fit and transform the data
    X_processed = preprocessor.fit_transform(X)
    logger.info("Features have been standardized and one-hot encoded.")

    # --- 4. Fit Logistic Regression Model ---
    logger.info("\n--- STEP 4: Fitting Logistic Regression with statsmodels ---")
    # Add a constant (intercept) to the processed features for statsmodels
    X_sm = sm.add_constant(X_processed, has_constant='add')
    
    try:
        logit_model = sm.Logit(y, X_sm)
        result = logit_model.fit()
        
        # --- 5. Report and Save Results ---
        logger.info("\n--- Logistic Regression Results for Predicting Divergence ---")
        logger.info(f"\n{result.summary()}")
        
        # Save the full summary to a text file
        with open(REGRESSION_SUMMARY_PATH, 'w', encoding='utf-8') as f:
            f.write(str(result.summary()))
        logger.info(f"Full regression summary saved to: {REGRESSION_SUMMARY_PATH}")

        # Extract key results and save to a more readable CSV
        # Get feature names after one-hot encoding
        cat_encoder = preprocessor.named_transformers_['cat']
        encoded_cat_features = cat_encoder.get_feature_names_out(categorical_features)
        all_feature_names = ['Intercept'] + numerical_features + list(encoded_cat_features)
        
        if len(all_feature_names) == len(result.params):
            results_df = pd.DataFrame({
                'Feature': all_feature_names,
                'Coefficient': result.params.values,
                'Std_Err': result.bse.values,
                'z_value': result.tvalues.values,
                'P_Value': result.pvalues.values,
                'Conf_Int_Lower': result.conf_int()[0].values,
                'Conf_Int_Upper': result.conf_int()[1].values,
                'Odds_Ratio': np.exp(result.params.values)
            })
            results_df.to_csv(REGRESSION_RESULTS_CSV_PATH, index=False)
            logger.info(f"Detailed regression results saved to CSV: {REGRESSION_RESULTS_CSV_PATH}")
        else:
            logger.warning("Feature name mapping mismatch. Could not save detailed results to CSV.")

    except Exception as e:
        logger.error(f"An error occurred during model fitting or results processing: {e}", exc_info=True)

    logger.info(f"\n--- {SCRIPT_NAME} Script Finished ---")

if __name__ == "__main__":
    main()