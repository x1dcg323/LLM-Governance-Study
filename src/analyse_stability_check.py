
import pandas as pd
import numpy as np
from scipy import stats
from sentence_transformers import SentenceTransformer, util
import os
import json
import warnings
import logging
import datetime
import sys
import traceback

SCRIPT_NAME = "stability_check_table"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')
original_stdout = sys.stdout
model_st = None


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

FILE_EXP1 = 'dataset/simulation_results_3model_3temp.jsonl'
FILE_EXP2 = 'dataset/simulation_results_grok3_3temp.jsonl'
FILE_RUN1 = 'dataset/simulation_results_run1.jsonl'
FILE_RUN2 = 'dataset/simulation_results_run2.jsonl'
PROPOSAL_FEATURES_FILE = 'dataset/proposal_final_v1_newcategory.json'

EXPECTED_SCORE_BASES = [
    "alignment_ethos_mission", "financial_viability_justification",
    "community_impact_benefit", "innovation_experimentation_value",
    "execution_feasibility_risk"
]
SCORE_MIN_EXPECTED = 1
SCORE_MAX_EXPECTED = 5

def load_jsonl_data(filepath, description="Data"):
    """Load JSONL file into Pandas DataFrame"""
    logger.info(f"Attempting to load {description} from: {filepath}")
    data = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSON line {i+1} in {filepath}: {e}")
                    continue
        if not data:
            logger.warning(f"{description} file '{filepath}' is empty or all lines were invalid.")
            return pd.DataFrame()
        df = pd.DataFrame(data)
        logger.info(f"Successfully loaded {len(df)} records from {filepath}. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error(f"Error: {description} file not found at {filepath}")
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"An error occurred during loading {description} from {filepath}: {e}", exc_info=True)
        return pd.DataFrame()

def preprocess_stability_df(df, df_name=""):
    """Basic preprocessing for stability experiment data: extract scores and ensure key column types."""
    if df is None or df.empty:
        logger.warning(f"DataFrame '{df_name}' is empty or None. Skipping preprocessing.")
        return df, []
    
    logger.info(f"Preprocessing DataFrame: {df_name}. Initial shape: {df.shape}")
    df_processed = df.copy()

    if 'scores' in df_processed.columns and not df_processed['scores'].isnull().all():
        try:
            valid_scores = df_processed['scores'].apply(lambda x: x if isinstance(x, dict) else {})
            scores_df = pd.json_normalize(valid_scores)
            score_cols_found_in_df = []
            for score_base in EXPECTED_SCORE_BASES:
                if score_base in scores_df.columns:
                    df_processed[f'score_{score_base}'] = pd.to_numeric(scores_df[score_base], errors='coerce')
                    score_cols_found_in_df.append(f'score_{score_base}')
                else:
                    df_processed[f'score_{score_base}'] = np.nan
                    logger.debug(f"Score '{score_base}' not found in 'scores' dict for {df_name}, created as NaN column.")
            df_processed.drop(columns=['scores'], inplace=True, errors='ignore')
            logger.info(f"Scores extracted for {df_name}. Found: {score_cols_found_in_df}")
        except Exception as e:
            logger.error(f"Error during score extraction for {df_name}: {e}", exc_info=True)
            score_cols_found_in_df = [col for col in df_processed.columns if col.startswith('score_')]
    else:
        logger.warning(f"'scores' column missing or all null in {df_name}. No scores extracted.")
        score_cols_found_in_df = []

    for col_key in ['proposal_id', 'persona', 'model', 'vote']:
        if col_key in df_processed.columns:
            if df_processed[col_key].dtype == 'object':
                 df_processed[col_key] = df_processed[col_key].astype(str).str.strip().str.title()
                 if col_key == 'vote':
                     df_processed[col_key] = df_processed[col_key].str.replace(r'^\s*Abs(tain)?\s*$', 'Abstain', regex=True, case=False)
            df_processed[col_key] = df_processed[col_key].astype('category')
        else:
            logger.warning(f"Key column '{col_key}' not found in {df_name}.")
            
    if 'temperature' in df_processed.columns:
        df_processed['temperature'] = pd.to_numeric(df_processed['temperature'], errors='coerce')
    
    logger.info(f"Preprocessing for {df_name} complete. Final shape: {df_processed.shape}")
    return df_processed, score_cols_found_in_df


def find_outlier_temp(group):
    """Identifies the temperature whose vote differs from the other two."""
    if len(group) != 3 or 'temperature' not in group.columns or 'vote' not in group.columns:
        return None
    try:
        group['temperature_sort'] = pd.to_numeric(group['temperature'], errors='coerce')
        group = group.dropna(subset=['temperature_sort']).sort_values('temperature_sort')
        if len(group) != 3: return None

        votes = group['vote'].astype(str).tolist()
        temps_present = group['temperature'].tolist()

        if votes[0] != votes[1] and votes[0] != votes[2] and votes[1] == votes[2]: return temps_present[0]
        if votes[1] != votes[0] and votes[1] != votes[2] and votes[0] == votes[2]: return temps_present[1]
        if votes[2] != votes[0] and votes[2] != votes[1] and votes[0] == votes[1]: return temps_present[2]
        return None
    except Exception as e:
        logger.debug(f"Warning during outlier_temp check for group: {e}")
        return None

def run_length_test_corrected(df_experiment, experiment_name,
                              group_cols_consistency, proposal_features_df):
    logger.info(f"Running length test for {experiment_name}...")


    if df_experiment is None or df_experiment.empty:
        logger.warning(f"{experiment_name}: df_experiment empty.")
        return None
    if proposal_features_df.empty or 'proposal_desc_length' not in proposal_features_df.columns:
        logger.warning(f"{experiment_name}: proposal_features_df missing desc length.")
        return None
    if 'is_consistent_vote' not in df_experiment.columns:
        logger.warning(f"{experiment_name}: 'is_consistent_vote' missing.")
        return None
    cols_needed = list(
        dict.fromkeys(['proposal_id'] + group_cols_consistency + ['is_consistent_vote'])
    )
    proposals_in_experiment = df_experiment[cols_needed].drop_duplicates()
    proposals_in_experiment = proposals_in_experiment.loc[
    :, ~proposals_in_experiment.columns.duplicated(keep='first')
]
    mask_incon = ~proposals_in_experiment['is_consistent_vote']
    inconsistent_proposal_ids_in_exp = proposals_in_experiment.loc[mask_incon, 'proposal_id'].unique()
    required_cols_df = ['is_consistent_vote', 'proposal_id']
    if not all(col in df_experiment.columns for col in required_cols_df):
        logger.warning(f"Skipping length test for {experiment_name}: Missing 'is_consistent_vote' or 'proposal_id' in df_experiment.")
        return None
        
    if proposal_features_df.empty or 'proposal_id' not in proposal_features_df.columns or 'proposal_desc_length' not in proposal_features_df.columns:
        logger.warning(f"Skipping length test for {experiment_name}: Proposal features data is missing, incomplete, or 'proposal_desc_length' column is absent.")
        return None

    try:
        df_experiment['proposal_id'] = df_experiment['proposal_id'].astype(str)
        proposal_features_df['proposal_id'] = proposal_features_df['proposal_id'].astype(str)
        lengths_df = pd.merge(
            proposals_in_experiment[['proposal_id']].drop_duplicates(),
            proposal_features_df[['proposal_id', 'proposal_desc_length']],
            on='proposal_id',
            how='left'
        ).dropna(subset=['proposal_desc_length'])

        if lengths_df.empty:
            logger.warning(f"Skipping length test for {experiment_name}: No proposal lengths found after merging with features.")
            return None
            
        consistent_lengths = lengths_df[~lengths_df['proposal_id'].isin(inconsistent_proposal_ids_in_exp)]['proposal_desc_length']
        inconsistent_lengths = lengths_df[lengths_df['proposal_id'].isin(inconsistent_proposal_ids_in_exp)]['proposal_desc_length']

        logger.debug(f"For {experiment_name}: Consistent lengths count: {len(consistent_lengths)}, Inconsistent lengths count: {len(inconsistent_lengths)}")
        if len(consistent_lengths) < 1 or len(inconsistent_lengths) < 1:
            logger.warning(f"Skipping length test for {experiment_name}: Not enough data after separating (Consistent: {len(consistent_lengths)}, Inconsistent: {len(inconsistent_lengths)}).")
            return None

        u_stat, p_value = stats.mannwhitneyu(inconsistent_lengths, consistent_lengths, alternative='two-sided', nan_policy='omit')
        logger.info(f"  Length test for {experiment_name}: U={u_stat:.1f}, p={p_value:.4f}")
        return {'Test': f'{experiment_name} Length (Inconsistent vs Consistent Proposals)', 
                'U-Statistic': u_stat, 'p-value': p_value, 
                'N_Inconsistent': len(inconsistent_lengths), 'N_Consistent': len(consistent_lengths)}
                
    except KeyError as e:
         logger.error(f"KeyError during length test for {experiment_name}: {e}. Columns in df_experiment: {df_experiment.columns.tolist()}; Columns in proposal_features_df: {proposal_features_df.columns.tolist()}", exc_info=True)
         return None
    except ValueError as e:
        logger.warning(f"ValueError during Mann-Whitney U test for {experiment_name} length (check data variance): {e}")
        return None
    except Exception as e_len:
        logger.error(f"Unexpected error in run_length_test_corrected for {experiment_name}: {e_len}", exc_info=True)
        return None


def run_score_test_stability(df_experiment, experiment_name, score_cols_to_test):
    """Compares scores between consistent and inconsistent voting groups for an experiment."""
    logger.info(f"Running score test for {experiment_name}...")
    required_cols_st = ['is_consistent_vote'] + score_cols_to_test
    if df_experiment is None or df_experiment.empty or not all(col in df_experiment.columns for col in required_cols_st):
        logger.warning(f"Skipping score test for {experiment_name}: Missing data or required columns. Needed: {required_cols_st}")
        return []
    
    local_results_st = []
    consistent_runs_df = df_experiment[df_experiment['is_consistent_vote']]
    inconsistent_runs_df = df_experiment[~df_experiment['is_consistent_vote']]

    if consistent_runs_df.empty or inconsistent_runs_df.empty:
        logger.warning(f"Skipping score test for {experiment_name}: Not enough data in consistent ({len(consistent_runs_df)}) or inconsistent ({len(inconsistent_runs_df)}) groups.")
        return []

    for score_name_st in score_cols_to_test:
        if score_name_st not in df_experiment.columns:
            logger.warning(f"Score column '{score_name_st}' not found for {experiment_name} score test.")
            continue
        
        consistent_scores_st = consistent_runs_df[score_name_st].dropna()
        inconsistent_scores_st = inconsistent_runs_df[score_name_st].dropna()

        if len(consistent_scores_st) < 1 or len(inconsistent_scores_st) < 1:
            logger.debug(f"Skipping score test for {experiment_name}, {score_name_st}: Not enough data after dropna.")
            continue

        mean_consistent_st = consistent_scores_st.mean()
        mean_inconsistent_st = inconsistent_scores_st.mean()
        diff_st = mean_inconsistent_st - mean_consistent_st
        try:
            u_stat_st, p_value_st = stats.mannwhitneyu(inconsistent_scores_st, consistent_scores_st, alternative='two-sided', nan_policy='omit')
            significant_st = p_value_st < 0.05
            local_results_st.append({
                'Test Group': experiment_name, 'Score Dimension': score_name_st,
                'Mean (Inconsistent Runs)': mean_inconsistent_st, 'Mean (Consistent Runs)': mean_consistent_st,
                'Difference (Incon - Con)': diff_st, 'U-Statistic': u_stat_st, 'p-value': p_value_st,
                'Significant (p<0.05)': significant_st
            })
            logger.info(f"  Score test for {experiment_name}, {score_name_st}: U={u_stat_st:.1f}, p={p_value_st:.4f} {'(Significant)' if significant_st else ''}")
        except ValueError as e_val_st:
             logger.warning(f"ValueError during Mann-Whitney U test for {experiment_name}, {score_name_st}: {e_val_st}")
        except Exception as e_st:
            logger.error(f"Error during Mann-Whitney U test for {experiment_name}, {score_name_st}: {e_st}", exc_info=True)
    return local_results_st

if __name__ == "__main__":
    logger.info("--- Step 1: Loading All Raw Stability Experiment Data ---")
    df_exp1_raw = load_jsonl_data(FILE_EXP1, "Exp1 Data")
    df_exp2_raw = load_jsonl_data(FILE_EXP2, "Exp2 Data")
    df_run1_raw = load_jsonl_data(FILE_RUN1, "Run1 Data (Exp3)")
    df_run2_raw = load_jsonl_data(FILE_RUN2, "Run2 Data (Exp3)")

    logger.info("\n--- Step 2: Preprocessing Stability DataFrames ---")
    df_exp1, score_cols_exp1 = preprocess_stability_df(df_exp1_raw, "df_exp1")
    df_exp2, score_cols_exp2 = preprocess_stability_df(df_exp2_raw, "df_exp2")
    df_run1, score_cols_run1 = preprocess_stability_df(df_run1_raw, "df_run1")
    df_run2, score_cols_run2 = preprocess_stability_df(df_run2_raw, "df_run2")

    score_cols_for_x4 = []
    if score_cols_exp1 and score_cols_exp2:
        score_cols_for_x4 = list(set(score_cols_exp1) & set(score_cols_exp2))
    elif score_cols_exp1:
        score_cols_for_x4 = score_cols_exp1
    elif score_cols_exp2:
        score_cols_for_x4 = score_cols_exp2
    if not score_cols_for_x4: logger.warning("No common score columns found for Exp1 & Exp2 for Table X.4.")
    else: logger.info(f"Using score columns for Table X.4: {score_cols_for_x4}")

    logger.info("\n--- Step 3: Merging Run1 and Run2 for Exp3 Analysis ---")
    df_exp3_merged = pd.DataFrame()
    if not df_run1.empty and not df_run2.empty:
        merge_cols = ['proposal_id', 'persona', 'model', 'temperature']
        try:
            for col_mg in merge_cols:
                if col_mg in df_run1.columns and col_mg in df_run2.columns:
                    if col_mg != 'temperature':
                        df_run1[col_mg] = df_run1[col_mg].astype(str)
                        df_run2[col_mg] = df_run2[col_mg].astype(str)
                    else:
                        df_run1[col_mg] = pd.to_numeric(df_run1[col_mg], errors='coerce')
                        df_run2[col_mg] = pd.to_numeric(df_run2[col_mg], errors='coerce')
                else: raise KeyError(f"Merge key '{col_mg}' missing in df_run1 or df_run2.")
            
            df_exp3_merged = pd.merge(df_run1, df_run2, on=merge_cols, suffixes=('_run1', '_run2'), how='inner')
            if df_exp3_merged.empty: logger.warning("Merging Run 1 and Run 2 resulted in an empty DataFrame.")
            else: logger.info(f"Successfully merged Run1 and Run2 into df_exp3_merged ({len(df_exp3_merged)} rows).")
        except Exception as e_merge: logger.error(f"Error merging Run1 and Run2: {e_merge}", exc_info=True)
    else: logger.warning("df_run1 or df_run2 is empty. Cannot create df_exp3_merged.")


    logger.info("\n--- Step 4: Calculating Consistency Flags ---")
    if not df_exp1.empty and 'vote' in df_exp1.columns:
        group_cols_e1 = ['proposal_id', 'persona', 'model']
        if all(col in df_exp1.columns for col in group_cols_e1):
            df_exp1['is_consistent_vote'] = df_exp1.groupby(group_cols_e1, observed=False)['vote'].transform('nunique') == 1
            logger.info("Consistency flag 'is_consistent_vote' calculated for Exp 1.")
        else: df_exp1['is_consistent_vote'] = False; logger.warning("Missing grouping cols for Exp1 consistency.")
    elif not df_exp1.empty: df_exp1['is_consistent_vote'] = False


    if not df_exp2.empty and 'vote' in df_exp2.columns:
        group_cols_e2 = ['proposal_id', 'persona']
        if all(col in df_exp2.columns for col in group_cols_e2):
            df_exp2['is_consistent_vote'] = df_exp2.groupby(group_cols_e2, observed=False)['vote'].transform('nunique') == 1
            logger.info("Consistency flag 'is_consistent_vote' calculated for Exp 2.")
        else: df_exp2['is_consistent_vote'] = False; logger.warning("Missing grouping cols for Exp2 consistency.")
    elif not df_exp2.empty: df_exp2['is_consistent_vote'] = False

    if not df_exp3_merged.empty and 'vote_run1' in df_exp3_merged.columns and 'vote_run2' in df_exp3_merged.columns:
        df_exp3_merged['is_consistent_vote'] = (df_exp3_merged['vote_run1'].astype(str) == df_exp3_merged['vote_run2'].astype(str))
        logger.info("Consistency flag 'is_consistent_vote' calculated for Exp 3 (merged runs).")
    elif not df_exp3_merged.empty:
        df_exp3_merged['is_consistent_vote'] = False
        logger.warning("Missing vote_run1 or vote_run2 in df_exp3_merged for consistency calculation.")


    logger.info("\n--- Step 5: Loading and Processing Proposal Features ---")
    proposal_features_df = pd.DataFrame()
    try:
        temp_data_list = []
        with open(PROPOSAL_FEATURES_FILE, 'r', encoding='utf-8') as f_pf:
            raw_pf_data = json.load(f_pf)
            for item_pf in raw_pf_data:
                temp_data_list.append({
                    'proposal_id': str(item_pf.get('proposal_id')),
                    'proposal_desc_length': len(str(item_pf.get('description',''))),
                    'new_category': str(item_pf.get('new_category', 'Unknown'))
                })
        proposal_features_df = pd.DataFrame(temp_data_list)
        proposal_features_df.dropna(subset=['proposal_id'], inplace=True)
        proposal_features_df['proposal_desc_length'] = pd.to_numeric(proposal_features_df['proposal_desc_length'], errors='coerce').astype('Int64')
        logger.info(f"Successfully processed {len(proposal_features_df)} proposals from features file.")
    except Exception as e_pf:
        logger.error(f"Error processing proposal features: {e_pf}", exc_info=True)


    logger.info("\n--- Step 6: Merging Proposal Features into Experiment DataFrames ---")
    if not proposal_features_df.empty and 'proposal_id' in proposal_features_df.columns:
        feature_cols_to_add = [col for col in ['proposal_desc_length', 'new_category'] if col in proposal_features_df.columns]
        if not feature_cols_to_add:
            logger.warning("No feature columns ('proposal_desc_length', 'new_category') found in proposal_features_df to merge.")
        else:
            logger.info(f"Merging features: {feature_cols_to_add} into experiment DataFrames.")
            dfs_to_update = {'df_exp1': df_exp1, 'df_exp2': df_exp2, 'df_exp3_merged': df_exp3_merged}
            for name, df_target in dfs_to_update.items():
                if not df_target.empty and 'proposal_id' in df_target.columns:
                    df_target['proposal_id'] = df_target['proposal_id'].astype(str)
                    original_len = len(df_target)
                    df_updated = pd.merge(df_target, proposal_features_df[['proposal_id'] + feature_cols_to_add], on='proposal_id', how='left')
                    if len(df_updated) != original_len:
                        logger.warning(f"Length changed after merging features for {name}. Original: {original_len}, Merged: {len(df_updated)}. This might indicate duplicate proposal_ids in the main df or issues with merge keys.")
                    dfs_to_update[name] = df_updated
                    logger.info(f"Features merged into {name}. New columns include: {feature_cols_to_add}")
                elif not df_target.empty :
                    logger.warning(f"'proposal_id' column missing in {name}. Cannot merge features.")
            
            df_exp1, df_exp2, df_exp3_merged = dfs_to_update['df_exp1'], dfs_to_update['df_exp2'], dfs_to_update['df_exp3_merged']
    else:
         logger.warning("Skipping feature merge as proposal_features_df is empty or missing 'proposal_id'.")


    logger.info("\n" + "=" * 70); logger.info("--- Generating Stability Check Tables ---"); logger.info("=" * 70)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Table X.1: Voting Inconsistency Rates ---
    logger.info("\n--- Generating Table X.1: Voting Inconsistency Rates ---")
    results_x1_list = []
    if not df_exp1.empty and 'is_consistent_vote' in df_exp1.columns and 'model' in df_exp1.columns:
        for model_name_x1, group_x1_model in df_exp1.groupby('model', observed=False):
            unique_comparison_units_x1 = group_x1_model.drop_duplicates(subset=['proposal_id', 'persona'])
            total_units_x1 = len(unique_comparison_units_x1)
            inconsistent_units_x1 = len(unique_comparison_units_x1[~unique_comparison_units_x1['is_consistent_vote']])
            rate_x1 = (inconsistent_units_x1 / total_units_x1) * 100 if total_units_x1 > 0 else 0
            results_x1_list.append({'Experiment': 'Exp 1 (Cross-Temp, Subset)', 'Model/Comparison': str(model_name_x1), 
                                 'Total Unique Groups': total_units_x1, 'Inconsistent Groups': inconsistent_units_x1, 
                                 'Inconsistency Rate (%)': rate_x1})
    if not df_exp2.empty and 'is_consistent_vote' in df_exp2.columns and 'model' in df_exp2.columns:
        unique_comparison_units_x2 = df_exp2.drop_duplicates(subset=['proposal_id', 'persona'])
        total_units_x2 = len(unique_comparison_units_x2)
        inconsistent_units_x2 = len(unique_comparison_units_x2[~unique_comparison_units_x2['is_consistent_vote']])
        rate_x2 = (inconsistent_units_x2 / total_units_x2) * 100 if total_units_x2 > 0 else 0
        model_name_x2 = df_exp2['model'].cat.categories[0] if not df_exp2.empty and df_exp2['model'].nunique() > 0 else 'Unknown (Exp 2)'
        results_x1_list.append({'Experiment': 'Exp 2 (Cross-Temp, Full Set)', 'Model/Comparison': str(model_name_x2), 
                             'Total Unique Groups': total_units_x2, 'Inconsistent Groups': inconsistent_units_x2, 
                             'Inconsistency Rate (%)': rate_x2})
    if not df_exp3_merged.empty and 'is_consistent_vote' in df_exp3_merged.columns:
        if 'model' in df_exp3_merged.columns:
            if df_exp3_merged['model'].isnull().any() and df_exp3_merged['model'].dtype != 'category':
                df_exp3_merged['model'] = df_exp3_merged['model'].astype(str).astype('category')
                logger.info("Converted 'model' column in df_exp3_merged to category for Table X.1.")
            elif df_exp3_merged['model'].dtype != 'category':
                df_exp3_merged['model'] = df_exp3_merged['model'].astype('category')
                logger.info("Ensured 'model' column in df_exp3_merged is category for Table X.1.")
        else:
            logger.error("FATAL for Table X.1 (Exp3): 'model' column missing in df_exp3_merged.")

        if 'temperature' in df_exp3_merged.columns:
            df_exp3_merged['temperature'] = pd.to_numeric(df_exp3_merged['temperature'], errors='coerce')
            logger.info("Ensured 'temperature' column in df_exp3_merged is numeric for Table X.1 grouping.")
        else:
            logger.error("FATAL for Table X.1 (Exp3): 'temperature' column missing in df_exp3_merged.")

        model_name_exp3 = df_exp3_merged['model'].cat.categories[0] if not df_exp3_merged.empty and 'model' in df_exp3_merged.columns and df_exp3_merged['model'].nunique() > 0 else 'Unknown (Exp 3)'
        
        if 'temperature' in df_exp3_merged.columns:
            for temp, group in df_exp3_merged.groupby('temperature'):
                total_comp = len(group)
                inconsistent_comp = len(group[~group['is_consistent_vote']])
                rate = (inconsistent_comp / total_comp) * 100 if total_comp > 0 else 0
                results_x1_list.append({'Experiment': f'Exp 3 (Run1 vs Run2, T={temp})', 
                                    'Model/Comparison': str(model_name_exp3),
                                    'Total Unique Groups': total_comp, 
                                    'Inconsistent Groups': inconsistent_comp, 
                                    'Inconsistency Rate (%)': rate})
        else:
            logger.warning("Skipping Exp3 by temperature for Table X.1 as 'temperature' column is missing in df_exp3_merged.")

        total_comp_all = len(df_exp3_merged)
        inconsistent_comp_all = len(df_exp3_merged[~df_exp3_merged['is_consistent_vote']])
        rate_all = (inconsistent_comp_all / total_comp_all) * 100 if total_comp_all > 0 else 0
        results_x1_list.append({'Experiment': 'Exp 3 (Run1 vs Run2, Overall)', 
                            'Model/Comparison': str(model_name_exp3), 
                            'Total Unique Groups': total_comp_all, 
                            'Inconsistent Groups': inconsistent_comp_all, 
                            'Inconsistency Rate (%)': rate_all})

    if results_x1_list:
        table_x1_df = pd.DataFrame(results_x1_list)
        logger.info(f"Table X.1 - Voting Inconsistency Rates:\n{table_x1_df.round(2).to_markdown(index=False)}")
        table_x1_df.round(2).to_csv(os.path.join(OUTPUT_DIR, "table_x1_inconsistency_rates.csv"), index=False)
        logger.info(f"Table X.1 saved to CSV.")
    else: logger.warning("Table X.1 could not be generated (no results).")


    # --- Table X.2: Outlier Temperatures ---
    logger.info("\n--- Generating Table X.2: Outlier Temperature Frequencies ---")
    all_outlier_temp_data = []
    if not df_exp1.empty and 'is_consistent_vote' in df_exp1.columns and 'model' in df_exp1.columns:
        df_inconsistent_e1 = df_exp1[~df_exp1['is_consistent_vote']]
        if not df_inconsistent_e1.empty:
            outliers_e1 = df_inconsistent_e1.groupby(['proposal_id', 'persona', 'model'], group_keys=False, observed=False)\
                                         .filter(lambda x: x['temperature'].nunique() == 3)\
                                         .groupby(['proposal_id', 'persona', 'model'], group_keys=True, observed=False)\
                                         .apply(find_outlier_temp, include_groups=False)
            if not outliers_e1.empty and outliers_e1.notna().any():
                all_outlier_temp_data.append(outliers_e1.reset_index().rename(columns={0: 'outlier_temp'}))
    if not df_exp2.empty and 'is_consistent_vote' in df_exp2.columns and 'model' in df_exp2.columns:
        df_inconsistent_e2 = df_exp2[~df_exp2['is_consistent_vote']]
        if not df_inconsistent_e2.empty:
            model_name_e2_outlier = df_exp2['model'].cat.categories[0] if not df_exp2.empty and df_exp2['model'].nunique() > 0 else 'Unknown (Exp 2)'
            outliers_e2 = df_inconsistent_e2.groupby(['proposal_id', 'persona'], group_keys=False, observed=False)\
                                         .filter(lambda x: x['temperature'].nunique() == 3)\
                                         .groupby(['proposal_id', 'persona'], group_keys=True, observed=False)\
                                         .apply(find_outlier_temp, include_groups=False)
            if not outliers_e2.empty and outliers_e2.notna().any():
                outliers_e2_df = outliers_e2.reset_index().rename(columns={0: 'outlier_temp'})
                outliers_e2_df['model'] = model_name_e2_outlier
                all_outlier_temp_data.append(outliers_e2_df)
    
    if all_outlier_temp_data:
        combined_outliers_df = pd.concat(all_outlier_temp_data).dropna(subset=['outlier_temp'])
        if not combined_outliers_df.empty:
            table_x2_data = combined_outliers_df.groupby(['model', 'outlier_temp'], observed=False).size().unstack(fill_value=0)
            logger.info(f"Table X.2 - Outlier Temperature Frequencies:\n{table_x2_data.to_markdown()}")
            table_x2_data.to_csv(os.path.join(OUTPUT_DIR, "table_x2_outlier_temperatures.csv"), index=True)
            logger.info(f"Table X.2 saved to CSV.")
        else: logger.warning("No valid outlier temperatures found to generate Table X.2.")
    else: logger.warning("Skipping Table X.2: No outlier temperature data processed from Exp1 or Exp2.")


    # --- Table X.3: Proposal Length vs. Inconsistency ---
    logger.info("\n--- Generating Table X.3: Proposal Length vs. Voting Inconsistency ---")
    results_x3_list = []
    grouping_cols_for_exp3_len_test = ['proposal_id', 'persona', 'model', 'temperature']
    if not df_exp1.empty and 'proposal_desc_length' in df_exp1.columns and 'is_consistent_vote' in df_exp1.columns:
         for model_name_x3, group_x3_model in df_exp1.groupby('model', observed=False):
             res_x3 = run_length_test_corrected(group_x3_model, f'Exp 1 - {str(model_name_x3)}', ['proposal_id', 'persona', 'model'], proposal_features_df)
             if res_x3: results_x3_list.append(res_x3)
    if not df_exp2.empty and 'proposal_desc_length' in df_exp2.columns and 'is_consistent_vote' in df_exp2.columns:
         model_name_x3_exp2 = df_exp2['model'].cat.categories[0] if not df_exp2.empty and df_exp2['model'].nunique() > 0 else 'Unknown (Exp 2)'
         res_x3 = run_length_test_corrected(df_exp2, f'Exp 2 - {str(model_name_x3_exp2)}', ['proposal_id', 'persona'], proposal_features_df)
         if res_x3: results_x3_list.append(res_x3)
    if not df_exp3_merged.empty and 'proposal_desc_length' in df_exp3_merged.columns and 'is_consistent_vote' in df_exp3_merged.columns:
         model_name_x3_exp3 = df_exp3_merged['model'].cat.categories[0] if not df_exp3_merged.empty and df_exp3_merged['model'].nunique() > 0 else 'Unknown (Exp 3)'
         if all(col in df_exp3_merged.columns for col in grouping_cols_for_exp3_len_test):
             res_x3 = run_length_test_corrected(df_exp3_merged, f'Exp 3 - {str(model_name_x3_exp3)}', grouping_cols_for_exp3_len_test, proposal_features_df)
             if res_x3: results_x3_list.append(res_x3)
         else: logger.warning(f"Skipping length test for Exp 3: Missing some grouping columns from {grouping_cols_for_exp3_len_test}")

    if results_x3_list:
        table_x3_df = pd.DataFrame(results_x3_list)
        logger.info(f"Table X.3 - Proposal Length vs. Inconsistency:\n{table_x3_df.round(4).to_markdown(index=False)}")
        table_x3_df.round(4).to_csv(os.path.join(OUTPUT_DIR, "table_x3_proposal_length_analysis.csv"), index=False)
        logger.info(f"Table X.3 saved to CSV.")
    else: logger.warning("Skipping Table X.3: No results generated (likely due to missing 'proposal_desc_length' or insufficient data).")


    # --- Table X.4: Score Comparison (Consistent vs. Inconsistent Groups) ---
    logger.info("\n--- Generating Table X.4: Score Comparison (Consistent vs. Inconsistent Vote Groups) ---")
    results_x4_list = []
    if not score_cols_for_x4:
        logger.warning("No common score columns for Table X.4 analysis. Skipping.")
    else:
        if not df_exp1.empty and 'is_consistent_vote' in df_exp1.columns and all(sc in df_exp1.columns for sc in score_cols_for_x4):
             for model_name_x4, group_x4_model in df_exp1.groupby('model', observed=False):
                 results_x4_list.extend(run_score_test_stability(group_x4_model, f'Exp 1 - {str(model_name_x4)}', score_cols_for_x4))
        if not df_exp2.empty and 'is_consistent_vote' in df_exp2.columns and all(sc in df_exp2.columns for sc in score_cols_for_x4):
             model_name_x4_exp2 = df_exp2['model'].cat.categories[0] if not df_exp2.empty and df_exp2['model'].nunique() > 0 else 'Unknown (Exp 2)'
             results_x4_list.extend(run_score_test_stability(df_exp2, f'Exp 2 - {str(model_name_x4_exp2)}', score_cols_for_x4))

    if results_x4_list:
        table_x4_df = pd.DataFrame(results_x4_list)
        logger.info(f"Table X.4 - Score Comparison (Consistent vs. Inconsistent):\n{table_x4_df.round(4).to_markdown(index=False)}")
        table_x4_df.round(4).to_csv(os.path.join(OUTPUT_DIR, "table_x4_score_comparison.csv"), index=False)
        logger.info(f"Table X.4 saved to CSV.")
    else: logger.warning("Skipping Table X.4: No results generated.")


    # --- Table X.5: Score Difference (Run1 vs Run2 for Inconsistent Exp3 Cases) ---
    logger.info("\n--- Generating Table X.5: Score Difference (Run1 vs Run2, Inconsistent Exp3 Cases) ---")
    results_x5_list = []
    if not df_exp3_merged.empty and 'is_consistent_vote' in df_exp3_merged.columns:
        score_cols_base_exp3 = []
        if not df_exp3_merged.empty:
            for base_name_exp3 in EXPECTED_SCORE_BASES:
                if f'score_{base_name_exp3}_run1' in df_exp3_merged.columns and f'score_{base_name_exp3}_run2' in df_exp3_merged.columns:
                    score_cols_base_exp3.append(base_name_exp3)
        logger.info(f"Base score columns for Table X.5 (Exp3): {score_cols_base_exp3}")

        if not score_cols_base_exp3:
             logger.warning("Skipping Table X.5: Could not find suffixed score columns (e.g., score_X_run1) in Exp 3 merged data.")
        else:
            df_inconsistent_exp3_runs = df_exp3_merged[~df_exp3_merged['is_consistent_vote']].copy()
            if df_inconsistent_exp3_runs.empty:
                 logger.info("Skipping Table X.5: No inconsistent cases found in Exp 3 for score difference analysis.")
            else:
                for score_base_x5 in score_cols_base_exp3:
                    score_r1_col = f'score_{score_base_x5}_run1'
                    score_r2_col = f'score_{score_base_x5}_run2'
                    
                    valid_pair_scores = df_inconsistent_exp3_runs[[score_r1_col, score_r2_col]].dropna()
                    if len(valid_pair_scores) < 1:
                        w_stat_x5, p_val_x5 = np.nan, np.nan
                    else:
                        diff_x5 = valid_pair_scores[score_r2_col] - valid_pair_scores[score_r1_col]
                        if len(diff_x5) < 1: w_stat_x5, p_val_x5 = np.nan, np.nan
                        elif diff_x5.nunique() == 1 and diff_x5.iloc[0] == 0:
                            w_stat_x5, p_val_x5 = 0.0, 1.0
                            logger.info(f"  Wilcoxon for {score_base_x5}: All differences are zero.")
                        elif len(diff_x5) < 8:
                             w_stat_x5, p_val_x5 = np.nan, np.nan
                             logger.warning(f"  Wilcoxon for {score_base_x5}: Insufficient sample size for reliable test (N={len(diff_x5)}).")
                        else:
                            try: w_stat_x5, p_val_x5 = stats.wilcoxon(diff_x5, zero_method='zsplit')
                            except ValueError as e_wx5: logger.error(f"Error Wilcoxon for {score_base_x5}: {e_wx5}"); w_stat_x5, p_val_x5 = np.nan, np.nan
                    results_x5_list.append({'Score Dimension': score_base_x5, 'W-Statistic': w_stat_x5, 
                                          'p-value': p_val_x5, 
                                          'Significant (p<0.05)': pd.notna(p_val_x5) and p_val_x5 < 0.05})
    if results_x5_list:
        table_x5_df = pd.DataFrame(results_x5_list)
        logger.info(f"Table X.5 - Score Difference (Run1 vs Run2 for Inconsistent Exp3 Cases):\n{table_x5_df.round(4).to_markdown(index=False)}")
        table_x5_df.round(4).to_csv(os.path.join(OUTPUT_DIR, "table_x5_score_difference_wilcoxon.csv"), index=False)
        logger.info(f"Table X.5 saved to CSV.")
    else: logger.warning("Skipping Table X.5: No results generated or Exp 3 data insufficient.")


    # --- Table X.6: Semantic Similarity (Run1 vs Run2 for Inconsistent Exp3 Cases) ---
    logger.info("\n--- Generating Table X.6: Semantic Similarity of Reasons (Run1 vs Run2, Inconsistent Exp3 Cases) ---")
    results_x6_dict = {}
    if not df_exp3_merged.empty and 'is_consistent_vote' in df_exp3_merged.columns:
        if 'reason_run1' not in df_exp3_merged.columns or 'reason_run2' not in df_exp3_merged.columns:
             logger.warning("Skipping Table X.6: Missing 'reason_run1' or 'reason_run2' columns in Exp 3 merged data.")
        else:
            df_inconsistent_exp3_reason = df_exp3_merged[~df_exp3_merged['is_consistent_vote']].copy()
            if df_inconsistent_exp3_reason.empty:
                logger.info("Skipping Table X.6: No inconsistent cases found in Exp 3 for reason similarity.")
            else:
                reasons1_x6 = df_inconsistent_exp3_reason['reason_run1'].fillna("").astype(str).tolist()
                reasons2_x6 = df_inconsistent_exp3_reason['reason_run2'].fillna("").astype(str).tolist()
                if not reasons1_x6 or not reasons2_x6 or len(reasons1_x6) != len(reasons2_x6):
                     logger.warning("Skipping Table X.6: Empty or mismatched reason lists after processing.")
                else:
                    try:
                        logger.info("Loading Sentence Transformer model (all-MiniLM-L6-v2)...")
                        if 'model_st' not in locals() or model_st is None:
                            model_st = SentenceTransformer('all-MiniLM-L6-v2') 
                        logger.info("Encoding reasons for Table X.6 (this may take a while)...")
                        embeddings1_x6 = model_st.encode(reasons1_x6, show_progress_bar=True, convert_to_tensor=True)
                        embeddings2_x6 = model_st.encode(reasons2_x6, show_progress_bar=True, convert_to_tensor=True)
                        logger.info("Calculating cosine similarities for Table X.6...")
                        similarities_x6 = util.pytorch_cos_sim(embeddings1_x6, embeddings2_x6)
                        pairwise_similarities_x6 = np.diag(similarities_x6.cpu().numpy())
                        
                        results_x6_dict = {
                            'Metric': ['Mean Similarity', 'Median Similarity', 'Std Dev Similarity', 'N Pairs'],
                            'Value': [np.mean(pairwise_similarities_x6), 
                                      np.median(pairwise_similarities_x6), 
                                      np.std(pairwise_similarities_x6),
                                      len(pairwise_similarities_x6)]
                        }
                        table_x6_df = pd.DataFrame(results_x6_dict)
                        logger.info(f"Table X.6 - Semantic Similarity of Reasons:\n{table_x6_df.round(4).to_markdown(index=False)}")
                        table_x6_df.round(4).to_csv(os.path.join(OUTPUT_DIR, "table_x6_reason_semantic_similarity.csv"), index=False)
                        logger.info(f"Table X.6 saved to CSV.")
                    except ImportError: logger.error("Error: sentence-transformers library not found. Install it (`pip install sentence-transformers`). Skipping Table X.6.")
                    except Exception as e_st_x6: logger.error(f"Error during Sentence Transformer analysis for Table X.6: {e_st_x6}", exc_info=True)
    else:
        logger.warning("Skipping Table X.6: Exp 3 data (df_exp3_merged) missing or invalid.")

    logger.info("\n--- Stability Check Data Generation Complete ---")
    logger.info(f"All Stability Check tables saved in: {OUTPUT_DIR}")