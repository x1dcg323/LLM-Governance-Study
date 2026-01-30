import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import logit # ols is not used in this revised script for H4-H6
import numpy as np
import os
import logging
from sklearn.impute import SimpleImputer # Still needed for env_features if they have NaNs
import re 
import datetime # Added for timestamp
import sys # Added for original_stdout if needed

# --- 0. Setup basic configuration and logging ---
SCRIPT_NAME = "stage4_1_hypothesis_H4_H5_H6"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results' # Main output directory
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')
original_stdout = sys.stdout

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

logger.info(f"--- {SCRIPT_NAME} Script Started ---")
logger.info(f"Analysis results will be saved to: {OUTPUT_DIR}/")
logger.info(f"Console output is being logged to: {LOG_FILE}")

# --- 1. Load data ---
PROCESSED_DATA_PATH = 'dataset/analysis_dataset_processed.parquet' # UPDATED DATA SOURCE
logger.info(f"Loading preprocessed data from: {PROCESSED_DATA_PATH}")
try:
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    logger.info(f"Successfully loaded preprocessed dataset. Shape: {df.shape}")
    logger.info(f"Input data file used: {PROCESSED_DATA_PATH}")
    logger.info(f"Columns in loaded dataset: {df.columns.tolist()}")

    # Ensure categorical types are set (Parquet might not always preserve them perfectly)
    cols_to_category_h46 = ['model', 'persona', 'vote', 'new_category', 'real_outcome']
    for col_cat_h46 in cols_to_category_h46:
        if col_cat_h46 in df.columns:
            if df[col_cat_h46].isnull().any() and df[col_cat_h46].dtype != 'category':
                 df[col_cat_h46] = df[col_cat_h46].astype(str).astype('category')
            elif df[col_cat_h46].dtype != 'category':
                 df[col_cat_h46] = df[col_cat_h46].astype('category')
            logger.info(f"Column '{col_cat_h46}' ensured as category type.")
        else:
            logger.warning(f"Categorical column '{col_cat_h46}' for H4-H6 not found.")

    # Ensure score columns and avg_score are numeric (should be from preprocessing)
    score_cols_h46 = [col for col in df.columns if col.startswith('score_') and col != 'avg_score']
    if not score_cols_h46:
        logger.warning("No primary 'score_*' columns found in the preprocessed data.")
    for col_sc in score_cols_h46:
        if col_sc in df.columns: df[col_sc] = pd.to_numeric(df[col_sc], errors='coerce')
    
    if 'avg_score' in df.columns:
        df['avg_score'] = pd.to_numeric(df['avg_score'], errors='coerce')
        logger.info("'avg_score' column ensured as numeric.")
    else:
        if score_cols_h46: # Recalculate if missing but primary scores exist
            logger.warning("'avg_score' column missing, recalculating from primary scores.")
            df['avg_score'] = df[score_cols_h46].mean(axis=1)
        else:
            logger.warning("'avg_score' column missing and no primary scores to calculate it from.")
            df['avg_score'] = np.nan # Create as NaN to avoid errors if referenced

    # Ensure agreement_numeric exists
    if 'agreement_numeric' not in df.columns:
        logger.error("FATAL: 'agreement_numeric' column missing from preprocessed data. Cannot proceed with H5/H6.")
        # For H4, it's not directly needed, but H5/H6 are.
        # sys.exit(1) # Consider exiting
    else:
        df['agreement_numeric'] = pd.to_numeric(df['agreement_numeric'], errors='coerce') # Should be 0, 1, or NaN
        logger.info("'agreement_numeric' column found and ensured numeric/NaN.")


except FileNotFoundError:
    logger.error(f"FATAL: Data file '{PROCESSED_DATA_PATH}' not found.")
    sys.exit(1)
except Exception as e:
    logger.error(f"FATAL: Error during data loading or initial preparation: {e}", exc_info=True)
    sys.exit(1)

# Define significance level
ALPHA_H46 = 0.05

# ==================================================
# H4: Impact of Scores on Voting Decisions (Logistic Regression)
# ==================================================
logger.info("\n" + "=" * 70)
logger.info("H4: Impact of Scores on LLM's Own Vote (Logistic Regression)")
logger.info("=" * 70)

if 'vote' not in df.columns:
    logger.error("Skipping H4: 'vote' column missing.")
else:
    # --- Data Preparation for H4 ---
    # Filter out 'Abstain' votes (vote column is already standardized from preprocess_main_dataset.py)
    df_h4 = df[df['vote'].astype(str) != 'Abstain'].copy()
    # Encode LLM's own vote as 1 (For) / 0 (Against)
    df_h4['vote_numeric_h4_target'] = df_h4['vote'].astype(str).apply(lambda x: 1 if x == 'For' else 0)
    logger.info(f"Data prepared for H4 (LLM vote as target). Shape after filtering 'Abstain': {df_h4.shape}")
    logger.info("Created 'vote_numeric_h4_target' (1=For, 0=Against).")

    # --- Model 1: avg_score predicting LLM vote ---
    if 'avg_score' in df_h4.columns:
        logger.info("\n--- H4 - Model 1: avg_score predicting vote_numeric_h4_target ---")
        df_h4_model1 = df_h4.dropna(subset=['vote_numeric_h4_target', 'avg_score']) # Drop NaNs for this model
        if not df_h4_model1.empty and df_h4_model1['vote_numeric_h4_target'].nunique() > 1 and df_h4_model1['avg_score'].nunique() > 1:
            try:
                formula_h4_avg = 'vote_numeric_h4_target ~ avg_score'
                model_h4_avg_fit = logit(formula_h4_avg, data=df_h4_model1).fit(disp=0) # disp=0 to suppress convergence messages
                logger.info(f"Logistic Regression Results (avg_score -> LLM Vote):\n{model_h4_avg_fit.summary().as_text()}")
                model_h4_avg_fit.summary().tables[1].as_csv() # Get coefficient table
                with open(os.path.join(OUTPUT_DIR, "h4_logit_avg_score_coeffs.csv"), "w", encoding='utf-8') as f_h4a:
                    f_h4a.write(model_h4_avg_fit.summary().tables[1].as_csv())
                logger.info("H4 (avg_score) model coefficients saved to CSV.")
                
                p_val_avg_score_h4 = model_h4_avg_fit.pvalues.get('avg_score', 1)
                logger.info(f"Conclusion (avg_score): avg_score is a " + \
                            f"{'statistically significant' if p_val_avg_score_h4 < ALPHA_H46 else 'not a statistically significant'} " + \
                            f"predictor of LLM's own vote (p={p_val_avg_score_h4:.4g}). Pseudo R-sq: {model_h4_avg_fit.prsquared:.4f}")
            except Exception as e_h4a:
                logger.error(f"Error during H4 (avg_score) logistic regression: {e_h4a}", exc_info=True)
        else:
            logger.warning("Not enough data or variance for H4 (avg_score) model after dropping NaNs.")
    else:
        logger.warning("Skipping H4 (avg_score) model: 'avg_score' column missing.")

    # --- Model 2: All individual scores predicting LLM vote ---
    if score_cols_h46: # Use the list of primary score columns found earlier
        logger.info("\n--- H4 - Model 2: All individual scores predicting vote_numeric_h4_target ---")
        # Ensure all score columns for formula exist and are numeric in df_h4
        valid_score_cols_for_formula = [sc for sc in score_cols_h46 if sc in df_h4.columns and pd.api.types.is_numeric_dtype(df_h4[sc])]
        if not valid_score_cols_for_formula:
            logger.warning("No valid numeric score columns found for H4 (all scores) model.")
        else:
            df_h4_model2 = df_h4.dropna(subset=['vote_numeric_h4_target'] + valid_score_cols_for_formula)
            if not df_h4_model2.empty and df_h4_model2['vote_numeric_h4_target'].nunique() > 1 and \
               all(df_h4_model2[sc_form].nunique() > 1 for sc_form in valid_score_cols_for_formula):
                try:
                    score_cols_formula_str = ' + '.join(valid_score_cols_for_formula)
                    formula_h4_all_scores = f'vote_numeric_h4_target ~ {score_cols_formula_str}'
                    logger.info(f"H4 (All Scores) Model Formula: {formula_h4_all_scores}")
                    model_h4_all_fit = logit(formula_h4_all_scores, data=df_h4_model2).fit(disp=0)
                    logger.info(f"Logistic Regression Results (All Scores -> LLM Vote):\n{model_h4_all_fit.summary().as_text()}")
                    with open(os.path.join(OUTPUT_DIR, "h4_logit_all_scores_coeffs.csv"), "w", encoding='utf-8') as f_h4all:
                        f_h4all.write(model_h4_all_fit.summary().tables[1].as_csv())
                    logger.info("H4 (All Scores) model coefficients saved to CSV.")
                    logger.info(f"Conclusion (All Scores): See P>|z| values in summary. Pseudo R-sq: {model_h4_all_fit.prsquared:.4f}")
                except Exception as e_h4all:
                    logger.error(f"Error during H4 (All Scores) logistic regression: {e_h4all}", exc_info=True)
            else:
                logger.warning("Not enough data or variance for H4 (All Scores) model after dropping NaNs.")
    else:
        logger.warning("Skipping H4 (All Scores) model: No primary score columns identified.")

# ==================================================
# H5 & H6: Proposal Features & Environmental Factors on Agreement (Multivariate Logistic Regression)
# ==================================================
logger.info("\n" + "=" * 70)
logger.info("H5 & H6: Impact of Proposal Features & Environment on LLM-Reality Agreement")
logger.info("=" * 70)

if 'agreement_numeric' not in df.columns:
    logger.error("Skipping H5 & H6: 'agreement_numeric' column missing.")
else:
    # --- Data Preparation for H5/H6 ---
    # Use rows where agreement_numeric is not NaN.
    # Also, filter out LLM 'Abstain' votes for consistency with how agreement_numeric was defined,
    # though dropna on agreement_numeric should already handle this.
    df_h5h6_analysis = df[df['vote'].astype(str) != 'Abstain'].dropna(subset=['agreement_numeric']).copy()
    logger.info(f"Data prepared for H5/H6 (LLM-Reality Agreement as target). Shape: {df_h5h6_analysis.shape}")

    # Clean column names for R-style formula (Patsy)
    # This is critical if column names have spaces, slashes, etc.
    # The preprocessed data should have clean names, but this is a safeguard.
    original_cols_h5h6 = df_h5h6_analysis.columns.tolist()
    df_h5h6_analysis.columns = [re.sub(r'[^A-Za-z0-9_]+', '', col) for col in df_h5h6_analysis.columns]
    cleaned_cols_h5h6 = df_h5h6_analysis.columns.tolist()
    renamed_map_h5h6 = {orig: clean for orig, clean in zip(original_cols_h5h6, cleaned_cols_h5h6) if orig != clean}
    if renamed_map_h5h6:
        logger.info(f"Column names cleaned for H5/H6 formula. Renamed: {renamed_map_h5h6}")
    
    # Define feature sets using potentially cleaned column names
    # Ensure these lists only contain columns that ACTUALLY EXIST in df_h5h6_analysis after cleaning
    def get_cleaned_col_name(original_name, df_cols):
        cleaned = re.sub(r'[^A-Za-z0-9_]+', '', original_name)
        return cleaned if cleaned in df_cols else None

    proposal_features_h5h6 = [
        get_cleaned_col_name('new_category', cleaned_cols_h5h6), # Will be C(new_category)
        get_cleaned_col_name('total_value_eth', cleaned_cols_h5h6),
        get_cleaned_col_name('desc_length', cleaned_cols_h5h6)
    ]
    env_features_h5h6 = [
        get_cleaned_col_name('td_current_eth_usdc_price', cleaned_cols_h5h6),
        get_cleaned_col_name('td_current_total_usdc_value', cleaned_cols_h5h6),
        get_cleaned_col_name('avg_auction_price_eth', cleaned_cols_h5h6),
        get_cleaned_col_name('td_change90d_total_usdc_value_change_pct', cleaned_cols_h5h6),
        get_cleaned_col_name('td_change1y_total_usdc_value_change_pct', cleaned_cols_h5h6)
    ]
    control_vars_h5h6 = [
        get_cleaned_col_name('model', cleaned_cols_h5h6), # Will be C(model)
        get_cleaned_col_name('persona', cleaned_cols_h5h6) # Will be C(persona)
    ]
    
    # Filter out None values from feature lists (if original column didn't exist)
    proposal_features_h5h6 = [f for f in proposal_features_h5h6 if f]
    env_features_h5h6 = [f for f in env_features_h5h6 if f]
    control_vars_h5h6 = [f for f in control_vars_h5h6 if f]

    # Impute NaNs in numerical predictors for H5/H6 model (e.g., from merges or original data)
    numerical_predictors_h5h6 = [f for f in proposal_features_h5h6 + env_features_h5h6 if f != get_cleaned_col_name('new_category', cleaned_cols_h5h6)]
    if numerical_predictors_h5h6:
        missing_predictors_h5h6 = df_h5h6_analysis[numerical_predictors_h5h6].isnull().sum()
        if missing_predictors_h5h6.sum() > 0:
            logger.warning(f"Found NaNs in numerical predictors for H5/H6 model:\n{missing_predictors_h5h6[missing_predictors_h5h6 > 0]}. Imputing with median.")
            predictor_imputer = SimpleImputer(strategy='median')
            df_h5h6_analysis[numerical_predictors_h5h6] = predictor_imputer.fit_transform(df_h5h6_analysis[numerical_predictors_h5h6])
            logger.info("Median imputation applied to numerical predictors for H5/H6.")
    
    # Target variable (already cleaned of NaNs for this subset)
    target_h5h6 = get_cleaned_col_name('agreement_numeric', cleaned_cols_h5h6)
    if not target_h5h6:
        logger.error("FATAL: Cleaned target variable 'agreement_numeric' not found. Cannot proceed with H5/H6.")
        sys.exit(1)

    # Construct formula
    all_predictors_h5h6_formula = []
    for f_prop in proposal_features_h5h6:
        all_predictors_h5h6_formula.append(f"C({f_prop})" if f_prop == get_cleaned_col_name('new_category', cleaned_cols_h5h6) else f_prop)
    all_predictors_h5h6_formula.extend(env_features_h5h6)
    for f_ctrl in control_vars_h5h6:
        all_predictors_h5h6_formula.append(f"C({f_ctrl})")
    
    if not all_predictors_h5h6_formula:
        logger.error("FATAL: No valid predictors found for H5/H6 model after cleaning and checking. Cannot build formula.")
        # sys.exit(1) # Consider exiting if this is fatal
    else:
        formula_str_h5h6 = f'{target_h5h6} ~ {" + ".join(all_predictors_h5h6_formula)}'
        logger.info(f"H5/H6 Multivariate Logistic Regression Formula: {formula_str_h5h6}")

        try:
            # ** FIX START: Define all_predictors_h5h6_actual_colnames **
            # This list should contain the actual column names used in the formula,
            # without the C() wrapper for categorical variables.
            all_predictors_h5h6_actual_colnames = []
            # Proposal features (cleaned names)
            if get_cleaned_col_name('new_category', cleaned_cols_h5h6):
                all_predictors_h5h6_actual_colnames.append(get_cleaned_col_name('new_category', cleaned_cols_h5h6))
            if get_cleaned_col_name('total_value_eth', cleaned_cols_h5h6):
                all_predictors_h5h6_actual_colnames.append(get_cleaned_col_name('total_value_eth', cleaned_cols_h5h6))
            if get_cleaned_col_name('desc_length', cleaned_cols_h5h6):
                all_predictors_h5h6_actual_colnames.append(get_cleaned_col_name('desc_length', cleaned_cols_h5h6))
            
            # Environmental features (cleaned names)
            all_predictors_h5h6_actual_colnames.extend([f for f in env_features_h5h6 if f]) # env_features_h5h6 already contains cleaned names

            # Control variables (cleaned names)
            if get_cleaned_col_name('model', cleaned_cols_h5h6):
                all_predictors_h5h6_actual_colnames.append(get_cleaned_col_name('model', cleaned_cols_h5h6))
            if get_cleaned_col_name('persona', cleaned_cols_h5h6):
                all_predictors_h5h6_actual_colnames.append(get_cleaned_col_name('persona', cleaned_cols_h5h6))
            
            # Remove duplicates just in case
            all_predictors_h5h6_actual_colnames = sorted(list(set(all_predictors_h5h6_actual_colnames)))
            logger.info(f"Actual predictor column names for dropna and variance check: {all_predictors_h5h6_actual_colnames}")
            # ** FIX END **

            # Ensure all these columns actually exist in df_h5h6_analysis before using in dropna
            cols_for_dropna_h5h6 = [target_h5h6] + [col for col in all_predictors_h5h6_actual_colnames if col in df_h5h6_analysis.columns]
            missing_cols_for_dropna = [col for col in ([target_h5h6] + all_predictors_h5h6_actual_colnames) if col not in df_h5h6_analysis.columns]
            if missing_cols_for_dropna:
                logger.warning(f"Columns intended for H5/H6 model are missing from DataFrame: {missing_cols_for_dropna}. Model fitting might fail or be incorrect.")


            df_h5h6_final_analysis = df_h5h6_analysis.dropna(subset=cols_for_dropna_h5h6).copy() # Use .copy()
            logger.info(f"Shape of data for H5/H6 model after dropna on target and predictors: {df_h5h6_final_analysis.shape}")


            if df_h5h6_final_analysis.empty:
                logger.error("No data remaining for H5/H6 model after dropna. Cannot fit model.")
            elif df_h5h6_final_analysis[target_h5h6].nunique() < 2:
                logger.error(f"Target variable '{target_h5h6}' for H5/H6 is not binary (or has only one value) after filtering. Cannot fit logit model. Unique values: {df_h5h6_final_analysis[target_h5h6].unique()}")
            # Check variance for predictors (simplified check)
            elif any(df_h5h6_final_analysis[pred_col].nunique(dropna=False) < (2 if df_h5h6_final_analysis[pred_col].dtype.name == 'category' or f"C({pred_col})" in all_predictors_h5h6_formula else 1) for pred_col in all_predictors_h5h6_actual_colnames if pred_col in df_h5h6_final_analysis.columns):
                logger.error("One or more predictors have insufficient variance after filtering for H5/H6 model. Cannot fit model reliably.")
                for pred_col_check in all_predictors_h5h6_actual_colnames:
                    if pred_col_check in df_h5h6_final_analysis.columns:
                        logger.info(f"  Predictor '{pred_col_check}' unique values: {df_h5h6_final_analysis[pred_col_check].nunique(dropna=False)}")
            else:
                model_h5h6_fit = logit(formula_str_h5h6, data=df_h5h6_final_analysis).fit(maxiter=200, disp=0)
                logger.info(f"H5/H6 Multivariate Logistic Regression Results (Predicting {target_h5h6}):\n{model_h5h6_fit.summary().as_text()}")
                # ... (rest of the H5/H6 code: saving summary, interpreting p-values) ...
                # Ensure p-value interpretation also uses cleaned names if checking model_h5h6_fit.pvalues directly by string key
                # For example:
                # p_val_desc_clean = get_cleaned_col_name('desc_length', cleaned_cols_h5h6)
                # if p_val_desc_clean and p_val_desc_clean in model_h5h6_fit.pvalues:
                #    logger.info(f"  desc_length ({p_val_desc_clean}): p={model_h5h6_fit.pvalues[p_val_desc_clean]:.4g}")

        except Exception as e_h5h6:
            logger.error(f"Error during H5/H6 multivariate logistic regression: {e_h5h6}", exc_info=True)

logger.info("\n" + "=" * 70)
logger.info(f"{SCRIPT_NAME} Complete")
logger.info(f"Log and result files saved in: {OUTPUT_DIR}")
logger.info("=" * 70)