"""
Collective Decision Analysis for LLM-Based Algorithmic Committees
===================================================================
This script performs a two-stage aggregation of individual LLM evaluator judgments
to simulate the collective decisions of "AI Committees." It first establishes
a consensus for each of the 7 core governance logics (personas) by aggregating
across the 6 LLM models. It then aggregates these 7 logic-based judgments to form
collective decisions for different types of committees (e.g., balanced, weighted).

Finally, it compares these committee decisions with real-world outcomes to
calculate divergence rates and produces a final dataset for subsequent analysis.

This script takes the preprocessed dataset as input.
"""

import pandas as pd
import numpy as np
import os
import datetime
import sys
import logging
import traceback

# --- 0. Configuration and Logging Setup ---
SCRIPT_NAME = "analyse_committee_decision"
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
    handlers=[logging.FileHandler(LOG_FILE, encoding='utf-8'), logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Configure Pandas display options
pd.set_option('display.max_rows', 200)
pd.set_option('display.max_columns', 100)
pd.set_option('display.width', 120)

# --- Constants ---
INPUT_DATA_PATH = 'dataset/analysis_dataset_processed.parquet'
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, 'committee_decision_analysis.csv')
MODEL_AGREEMENT_CSV_PATH = os.path.join(OUTPUT_DIR, 'intra_logic_model_agreement.csv')

# --- Helper Functions ---
def get_collective_decision(vote_sum):
    """Determines collective decision based on a sum of votes (1 for For, -1 for Against)."""
    if vote_sum > 0:
        return 'For'
    elif vote_sum < 0:
        return 'Against'
    else:
        return 'Tie'

def main():
    """Main execution function for the analysis."""
    logger.info(f"--- {SCRIPT_NAME} Script Started ---")
    logger.info(f"Analysis results will be saved to: {OUTPUT_DIR}/")

    # --- STEP 1: Data Loading and Preparation ---
    logger.info("\n--- STEP 1: Data Loading and Preparation ---")
    try:
        df_full = pd.read_parquet(INPUT_DATA_PATH)
        logger.info(f"Successfully loaded data from '{INPUT_DATA_PATH}'. Shape: {df_full.shape}")
    except FileNotFoundError:
        logger.error(f"FATAL: Input file not found at '{INPUT_DATA_PATH}'. Please ensure the preprocessing script has been run.")
        sys.exit(1)

    # Create a working copy and filter for valid votes for aggregation
    df_votes = df_full[df_full['vote'].isin(['For', 'Against'])].copy()
    
    # Create a numeric representation for voting for easy summation
    df_votes['vote_numeric'] = df_votes['vote'].map({'For': 1, 'Against': -1})
    logger.info(f"Filtered for 'For'/'Against' votes. Working dataset shape: {df_votes.shape}")

    # --- STEP 2: (Optional but Recommended) Analyze Intra-Logic Model Agreement ---
    logger.info("\n--- STEP 2: Intra-Logic Model Agreement Analysis ---")
    
    # Count votes within each proposal-persona group
    vote_counts_by_group = df_votes.groupby(['proposal_id', 'persona'])['vote'].value_counts().unstack(fill_value=0)
    
    # Define agreement patterns
    def get_agreement_pattern(row):
        for_count = row.get('For', 0)
        against_count = row.get('Against', 0)
        total_votes = for_count + against_count
        if total_votes == 0: return 'No Votes'
        
        max_votes = max(for_count, against_count)
        
        # Based on a 6-model setup
        if max_votes == 6: return 'Unanimous (6-0)'
        if max_votes == 5: return 'High Agreement (5-1)'
        if max_votes == 4: return 'Majority Agreement (4-2)'
        if max_votes == 3 and total_votes == 6: return 'Split (3-3)'
        return 'Other' # For cases with fewer than 6 models voting

    vote_counts_by_group['agreement_pattern'] = vote_counts_by_group.apply(get_agreement_pattern, axis=1)
    
    agreement_distribution = vote_counts_by_group['agreement_pattern'].value_counts(normalize=True) * 100
    logger.info("Distribution of agreement patterns among models for the same persona-proposal:")
    logger.info(f"\n{agreement_distribution.to_string(float_format='%.2f%%')}")
    agreement_distribution.to_csv(MODEL_AGREEMENT_CSV_PATH)
    logger.info(f"Intra-logic model agreement statistics saved to: {MODEL_AGREEMENT_CSV_PATH}")

    # --- STEP 3: First-Stage Aggregation - Create 7 Logic Consensus Evaluators ---
    logger.info("\n--- STEP 3: Aggregating model votes to form 7 Logic Consensus Evaluators ---")
    
    # Group by proposal and persona, sum the numeric votes
    logic_vote_sum = df_votes.groupby(['proposal_id', 'persona'])['vote_numeric'].sum()
    
    # Apply majority rule to get the consensus vote for each logic
    df_logic_votes = logic_vote_sum.apply(get_collective_decision).unstack(level='persona')
    logger.info(f"Successfully created logic consensus votes. Shape: {df_logic_votes.shape}")

    # --- STEP 4: Second-Stage Aggregation - Build 'AI Committees' ---
    logger.info("\n--- STEP 4: Building 'AI Committees' from Logic Consensus Votes ---")
    
    # 4.1 Balanced Committee
    df_logic_numeric = df_logic_votes.replace({'For': 1, 'Against': -1, 'Tie': 0})
    balanced_committee_sum = df_logic_numeric.sum(axis=1)
    df_committees = pd.DataFrame(index=df_logic_votes.index)
    df_committees['balanced_committee_decision'] = balanced_committee_sum.apply(get_collective_decision)

    # 4.2 (Optional) Weighted Committees
    conservative_weights = {'P1_Fiscal_Conservative': 3, 'P4_Decentralization_Maximalist': 3, 'P7_Rational_AI_Governor': 1.5,
                              'P2_Community_Growth': 0.5, 'P5_Innovator_Experimenter': 0.5, 'P3_Ordinary_Member': 1, 'P6_Chain_of_Thought': 1}
    innovative_weights = {'P5_Innovator_Experimenter': 3, 'P2_Community_Growth': 3,
                            'P1_Fiscal_Conservative': 0.5, 'P4_Decentralization_Maximalist': 0.5, 'P7_Rational_AI_Governor': 1.5, 'P3_Ordinary_Member': 1, 'P6_Chain_of_Thought': 1}
    # After innovative_weights
    rational_weights = {
    'P7_Rational_AI_Governor': 3.0,
    'P6_Chain_of_Thought': 3.0,
    'P1_Fiscal_Conservative': 1.5, # Cautious
    'P4_Decentralization_Maximalist': 1.5, # Cautious
    'P3_Ordinary_Member': 1.0,
    'P2_Community_Growth': 0.5, # Exploratory, lower weight
    'P5_Innovator_Experimenter': 0.5 # Exploratory, lower weight
    }
    df_committees['rational_dominant_committee_decision'] = (df_logic_numeric * pd.Series(rational_weights)).sum(axis=1).apply(get_collective_decision)
    df_committees['conservative_committee_decision'] = (df_logic_numeric * pd.Series(conservative_weights)).sum(axis=1).apply(get_collective_decision)
    df_committees['innovative_committee_decision'] = (df_logic_numeric * pd.Series(innovative_weights)).sum(axis=1).apply(get_collective_decision)
    
    logger.info("Created Balanced, Conservative, and Innovative AI Committees.")
    logger.info("\nDecision distribution for each committee type:")
    for col in df_committees.columns:
        logger.info(f"\n--- {col} ---")
        value_counts_series = df_committees[col].value_counts(normalize=True)
        formatted_string = value_counts_series.to_string(float_format='{:.2%}'.format)
        logger.info(formatted_string)

    # --- STEP 5: Comparison and Divergence Analysis ---
    logger.info("\n--- STEP 5: Comparing Committee Decisions with Real-World Outcomes ---")
    
    # Get unique real outcomes for each proposal
    real_outcomes = df_full.drop_duplicates(subset='proposal_id').set_index('proposal_id')['real_outcome']
    
    # Merge committee decisions with real outcomes
    df_final_analysis = df_committees.join(real_outcomes)
    
    # Map decisions to numeric for comparison (1 for positive, 0 for negative)
    df_final_analysis['real_outcome_numeric'] = df_final_analysis['real_outcome'].map({'Passed': 1, 'Failed': 0})
    
    for committee_col in df_committees.columns:
        numeric_col_name = f"{committee_col.replace('_decision', '')}_numeric"
        divergence_col_name = f"{committee_col.replace('_decision', '')}_divergence_flag"
        
        df_final_analysis[numeric_col_name] = df_final_analysis[committee_col].map({'For': 1, 'Against': 0})
        
        # Calculate divergence flag (1 if decisions differ, 0 if they converge, NaN if not comparable)
        df_final_analysis[divergence_col_name] = np.where(
            (df_final_analysis['real_outcome_numeric'].notna()) & (df_final_analysis[numeric_col_name].notna()),
            (df_final_analysis['real_outcome_numeric'] != df_final_analysis[numeric_col_name]).astype(int),
            np.nan
        )
        
        divergence_rate = df_final_analysis[divergence_col_name].mean() * 100
        logger.info(f"Overall Divergence Rate for '{committee_col}': {divergence_rate:.2f}%")

    # Save the final analysis file
    df_final_analysis.to_csv(OUTPUT_CSV_PATH)
    logger.info(f"Final committee decision analysis saved to: {OUTPUT_CSV_PATH}")
    logger.info(f"File path: {os.path.abspath(OUTPUT_CSV_PATH)}")
    
    logger.info(f"\n--- {SCRIPT_NAME} Script Finished ---")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"An unexpected error occurred in the main execution block of {SCRIPT_NAME}.", exc_info=True)
        sys.exit(1)


