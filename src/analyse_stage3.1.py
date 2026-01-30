"""
LLM-DAO Governance Simulation Stage 3.1 Analysis 
==========================================================
Detailed Comparison Metrics Assessment: Compares LLM votes (excluding Abstain)
with real NounsDAO outcomes using various performance metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, matthews_corrcoef)
import json # Not strictly needed for this script if only reading parquet and saving CSV/PNG
import os
import datetime
import sys
import logging
import traceback

# --- 0. Global Configuration and Logging ---
SCRIPT_NAME = "stage3_1_comparison_metrics"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_colwidth', None)

sns.set(style="whitegrid")
plt.style.use('seaborn-v0_8-pastel')

logger.info(f"--- Stage 3.1: Detailed Comparison Metrics Assessment Script Started ---")
logger.info(f"Analysis results will be saved to: {OUTPUT_DIR}/")
logger.info(f"Console output is being logged to: {LOG_FILE}")

# --- Configuration specific to this script ---
PROCESSED_DATA_PATH = "dataset/analysis_dataset_processed.parquet"
POSITIVE_LABEL = 'Passed'
NEGATIVE_LABEL = 'Failed'
LABELS = [POSITIVE_LABEL, NEGATIVE_LABEL]

df = pd.read_parquet(PROCESSED_DATA_PATH)
logger.info(f"Successfully loaded preprocessed dataset. Shape: {df.shape}")
# --- Performance Metrics Calculation Function ---


def calculate_performance_metrics(y_true, y_pred, group_name="Overall", labels=LABELS):
    """Calculates comprehensive binary classification metrics."""
    metrics = {}
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'Specificity', 'MCC', 'TP', 'FP', 'FN', 'TN']

    if not isinstance(y_true, (list, pd.Series, np.ndarray)) or not isinstance(y_pred, (list, pd.Series, np.ndarray)):
        logger.warning(f"[{group_name}] Invalid input types for y_true or y_pred. Skipping metrics.")
        return {m: np.nan for m in metric_names}
    if len(y_true) == 0 or len(y_pred) == 0:
        logger.warning(f"[{group_name}] Empty y_true (len: {len(y_true)}) or y_pred (len: {len(y_pred)}) for metric calculation. Skipping.")
        return {m: np.nan for m in metric_names}
    if len(y_true) != len(y_pred):
        logger.warning(f"[{group_name}] y_true (len: {len(y_true)}) and y_pred (len: {len(y_pred)}) have different lengths. Skipping metrics.")
        return {m: np.nan for m in metric_names}

    # Ensure labels are present for robust metric calculation
    present_true_labels = set(y_true)
    present_pred_labels = set(y_pred)
    
    # Check if we have at least one of the expected labels for binary classification
    if not (POSITIVE_LABEL in present_true_labels or NEGATIVE_LABEL in present_true_labels):
        logger.warning(f"[{group_name}] Neither '{POSITIVE_LABEL}' nor '{NEGATIVE_LABEL}' present in true labels: {present_true_labels}. Binary metrics might be misleading or NaN.")
        # Depending on sklearn version, some metrics might still compute if only one class is present in y_true but labels arg is used.

    try:
        # Ensure y_true and y_pred are strings for scikit-learn consistency if they are categorical
        y_true_str = pd.Series(y_true).astype(str)
        y_pred_str = pd.Series(y_pred).astype(str)

        cm = confusion_matrix(y_true_str, y_pred_str, labels=labels)
        
        if cm.size == 4:
            # sklearn confusion_matrix with labels=['Passed', 'Failed'] gives:
            #           Predicted Passed  Predicted Failed
            # True Passed      TP               FN
            # True Failed      FP               TN
            tp = cm[0, 0]
            fn = cm[0, 1]
            fp = cm[1, 0]
            tn = cm[1, 1]
        elif len(present_true_labels) == 1 or len(present_pred_labels) == 1:
            logger.warning(f"[{group_name}] Confusion matrix is not 2x2 due to single class in y_true or y_pred. True: {present_true_labels}, Pred: {present_pred_labels}. CM: {cm.tolist()}")
            # This logic handles cases where both true and pred have the same single class.
            # For other single-class cases (e.g., true vs. pred mismatch), it results in NaNs.
            if POSITIVE_LABEL in present_true_labels and POSITIVE_LABEL in present_pred_labels and len(present_true_labels)==1 and len(present_pred_labels)==1:
                tp = len(y_true_str)
                tn, fp, fn = 0,0,0
            elif NEGATIVE_LABEL in present_true_labels and NEGATIVE_LABEL in present_pred_labels and len(present_true_labels)==1 and len(present_pred_labels)==1:
                tn = len(y_true_str)
                tp, fp, fn = 0,0,0
            else: # More complex single class scenarios or unexpected CM shape
                tp, fp, fn, tn = np.nan, np.nan, np.nan, np.nan
        else: # cm.size is not 4 and not a clear single class case
             logger.error(f"[{group_name}] Confusion matrix shape is unexpected: {cm.shape}. CM: {cm.tolist()}")
             tp, fp, fn, tn = np.nan, np.nan, np.nan, np.nan


        metrics['TP'] = tp
        metrics['FP'] = fp
        metrics['FN'] = fn
        metrics['TN'] = tn

        metrics['Accuracy'] = accuracy_score(y_true_str, y_pred_str)
        metrics['Precision'] = precision_score(y_true_str, y_pred_str, labels=labels, pos_label=POSITIVE_LABEL, zero_division=0)
        metrics['Recall'] = recall_score(y_true_str, y_pred_str, labels=labels, pos_label=POSITIVE_LABEL, zero_division=0)
        metrics['F1_Score'] = f1_score(y_true_str, y_pred_str, labels=labels, pos_label=POSITIVE_LABEL, zero_division=0)
        
        # Simplified but logically equivalent specificity calculation
        if pd.isna(tn) or pd.isna(fp):
            metrics['Specificity'] = np.nan
        else:
            metrics['Specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            
        metrics['MCC'] = matthews_corrcoef(y_true_str, y_pred_str)

    except ValueError as ve: # Often happens if y_true/y_pred contains labels not in `labels` or only one class
        logger.warning(f"[{group_name}] ValueError calculating metrics: {ve}. Check label consistency. True labels: {set(y_true)}, Pred labels: {set(y_pred)}. Returning NaNs.")
        metrics = {m: np.nan for m in metric_names}
    except Exception as e:
        logger.error(f"[{group_name}] Error calculating metrics: {e}. Returning NaNs.", exc_info=True)
        metrics = {m: np.nan for m in metric_names}
    return metrics

# --- Main Analysis ---
logger.info("=" * 70)
logger.info("Stage 3.1: Detailed Comparison Metrics Assessment (Using Preprocessed Data)")
logger.info("=" * 70)

# 1. Load Data
logger.info(f"Using preprocessed dataset. Initial shape for Stage 3.1: {df.shape}")


# --- Prepare data for metric calculation ---
# We need 'real_outcome' (as true labels) and LLM's 'vote' (as predicted, to be mapped).
# And we only consider rows where 'agreement_numeric' is NOT NaN.
if 'agreement_numeric' not in df.columns:
    logger.error("FATAL: 'agreement_numeric' column is missing from the preprocessed dataset. Cannot proceed.")
    sys.exit(1)

df_metrics_analysis = df.dropna(subset=['agreement_numeric']).copy() # Use only rows where agreement could be calculated
if df_metrics_analysis.empty:
    logger.error("FATAL: No rows remaining after filtering for valid 'agreement_numeric'. Cannot proceed.")
    sys.exit(1)
logger.info(f"Dataset size for metrics calculation (after dropping NaN agreement_numeric): {df_metrics_analysis.shape}")

# Create the LLM's binary prediction ('Passed'/'Failed') based on its 'vote' column
df_metrics_analysis['llm_predicted_binary_outcome'] = df_metrics_analysis['vote'].astype(str).map({
    'For': POSITIVE_LABEL, # POSITIVE_LABEL is 'Passed'
    'Against': NEGATIVE_LABEL # NEGATIVE_LABEL is 'Failed'
})
# Filter out any rows where mapping failed (e.g., if 'vote' was something other than 'For'/'Against' for these rows, though it shouldn't be)
# or where real_outcome is not one of the expected LABELS (already handled by agreement_numeric's NaN)
df_metrics_analysis = df_metrics_analysis.dropna(subset=['llm_predicted_binary_outcome', 'real_outcome'])
df_metrics_analysis = df_metrics_analysis[df_metrics_analysis['real_outcome'].astype(str).isin(LABELS)]

logger.info(f"Final dataset size for metrics after mapping LLM vote: {df_metrics_analysis.shape}")
if df_metrics_analysis.empty:
    logger.error("FATAL: No data remaining after mapping LLM votes for metrics calculation. Cannot proceed.")
    sys.exit(1)


# 2. Calculate Overall Metrics
logger.info("\nCalculating Overall Performance Metrics...")
y_true_overall = df_metrics_analysis['real_outcome'].astype(str)
y_pred_overall = df_metrics_analysis['llm_predicted_binary_outcome'].astype(str)

overall_metrics = calculate_performance_metrics(y_true_overall, y_pred_overall, group_name="Overall", labels=LABELS)
overall_metrics_df = pd.DataFrame([overall_metrics], index=['Overall'])
logger.info(f"Overall Performance Metrics:\n{overall_metrics_df[['Accuracy', 'Precision', 'Recall', 'F1_Score', 'Specificity', 'MCC']].to_string(float_format='%.3f')}")

# 3. Calculate Metrics per Model
logger.info("\nCalculating Performance Metrics per Model...")
model_metrics = {}
if 'model' not in df_metrics_analysis.columns:
    logger.warning("'model' column not found, cannot calculate per-model metrics.")
else:
    for model_name in df_metrics_analysis['model'].unique():
        model_df = df_metrics_analysis[df_metrics_analysis['model'] == model_name]
        y_true_model = model_df['real_outcome'].astype(str)
        y_pred_model = model_df['llm_predicted_binary_outcome'].astype(str)
        model_metrics[str(model_name)] = calculate_performance_metrics(y_true_model, y_pred_model, group_name=f"Model: {model_name}", labels=LABELS)

model_metrics_df = pd.DataFrame(model_metrics).T.sort_values('F1_Score', ascending=False)
logger.info(f"Performance Metrics per Model:\n{model_metrics_df[['Accuracy', 'Precision', 'Recall', 'F1_Score', 'Specificity', 'MCC']].to_string(float_format='%.3f')}")

# 4. Calculate Metrics per Persona
logger.info("\nCalculating Performance Metrics per Persona...")
persona_metrics = {}
if 'persona' not in df_metrics_analysis.columns:
    logger.warning("'persona' column not found, cannot calculate per-persona metrics.")
else:
    for persona_name in df_metrics_analysis['persona'].unique():
        persona_df = df_metrics_analysis[df_metrics_analysis['persona'] == persona_name]
        y_true_persona = persona_df['real_outcome'].astype(str)
        y_pred_persona = persona_df['llm_predicted_binary_outcome'].astype(str)
        persona_metrics[str(persona_name)] = calculate_performance_metrics(y_true_persona, y_pred_persona, group_name=f"Persona: {persona_name}", labels=LABELS)

persona_metrics_df = pd.DataFrame(persona_metrics).T.sort_values('F1_Score', ascending=False)
logger.info(f"Performance Metrics per Persona:\n{persona_metrics_df[['Accuracy', 'Precision', 'Recall', 'F1_Score', 'Specificity', 'MCC']].to_string(float_format='%.3f')}")

# 5. Save Metrics to CSV
logger.info("\nSaving all calculated performance metrics to CSV...")
dfs_to_concat = []
if not overall_metrics_df.empty: dfs_to_concat.append(overall_metrics_df)
if not model_metrics_df.empty: dfs_to_concat.append(model_metrics_df)
if not persona_metrics_df.empty: dfs_to_concat.append(persona_metrics_df)

if dfs_to_concat:
    all_metrics_df = pd.concat(dfs_to_concat)
    metrics_cols_to_save = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'Specificity', 'MCC', 'TP', 'FP', 'FN', 'TN']
    # Ensure all columns exist, add missing ones with NaN
    for mc in metrics_cols_to_save:
        if mc not in all_metrics_df.columns:
            all_metrics_df[mc] = np.nan
    try:
        all_metrics_df[metrics_cols_to_save].to_csv(os.path.join(OUTPUT_DIR, 's3_1_performance_metrics.csv'))
        logger.info(f"Performance metrics saved to: {os.path.join(OUTPUT_DIR, 's3_1_performance_metrics.csv')}")
    except Exception as e:
        logger.error(f"Error saving metrics to CSV: {e}", exc_info=True)
else:
    logger.warning("No metrics DataFrames to concatenate and save.")

# 6. Visualizations
logger.info("\nGenerating Visualizations...")

# 6.1 Confusion Matrices
def plot_confusion_matrix(y_true, y_pred, title, ax, labels=LABELS):
    if not isinstance(y_true, (list, pd.Series, np.ndarray)) or not isinstance(y_pred, (list, pd.Series, np.ndarray)) or \
       len(y_true) == 0 or len(y_pred) == 0:
        ax.text(0.5, 0.5, "No data", ha='center', va='center', fontsize=10)
        ax.set_title(title, fontsize=12); ax.set_xticks([]); ax.set_yticks([])
        return
    
    # Ensure string type for sklearn functions
    y_true_str = pd.Series(y_true).astype(str)
    y_pred_str = pd.Series(y_pred).astype(str)

    # Check for sufficient unique labels for a meaningful confusion matrix
    if y_true_str.nunique() < 2 or y_pred_str.nunique() < 2 and not (y_true_str.nunique()==1 and y_pred_str.nunique()==1 and y_true_str.unique()[0] == y_pred_str.unique()[0]):
        ax.text(0.5, 0.5, f"Insufficient label\nvariety for CM\nTrue:{y_true_str.nunique()},Pred:{y_pred_str.nunique()}", ha='center', va='center', fontsize=9)
        ax.set_title(title, fontsize=12); ax.set_xticks([]); ax.set_yticks([])
        return

    try:
        cm_values = confusion_matrix(y_true_str, y_pred_str, labels=labels)
        # Normalize by row (true class)
        cm_sum_axis1 = cm_values.sum(axis=1)[:, np.newaxis]
        cm_norm_values = np.divide(cm_values.astype('float'), cm_sum_axis1, out=np.zeros_like(cm_values, dtype=float), where=cm_sum_axis1!=0) * 100

        sns.heatmap(cm_values, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=labels, yticklabels=labels, annot_kws={"size": 10})
        for i_cm in range(cm_values.shape[0]):
            for j_cm in range(cm_values.shape[1]):
                ax.text(j_cm + 0.5, i_cm + 0.75, f'{cm_norm_values[i_cm, j_cm]:.1f}%', 
                           ha='center', va='center', color='red', fontsize=8)
    except Exception as e_cm_plot:
        logger.error(f"Error plotting confusion matrix for '{title}': {e_cm_plot}", exc_info=True)
        ax.text(0.5, 0.5, "Error in CM", ha='center', va='center', fontsize=10)

    ax.set_title(title, fontsize=12)
    ax.set_ylabel('True Outcome', fontsize=10)
    ax.set_xlabel('Predicted Outcome', fontsize=10)
    ax.tick_params(axis='x', rotation=45)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.tick_params(axis='y', rotation=0)


# Overall CM
if not df_metrics_analysis.empty:
    fig_cm_overall, ax_cm_overall = plt.subplots(1, 1, figsize=(6, 5))
    plot_confusion_matrix(y_true_overall, y_pred_overall, 'Overall Confusion Matrix (LLM vs Real)', ax_cm_overall, labels=LABELS)
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 's3_1_confusion_matrix_overall.png'), dpi=300); plt.close(fig_cm_overall)
    logger.info("Overall confusion matrix plot saved.")

# Per-Model CMs
if 'model' in df_metrics_analysis.columns and not model_metrics_df.empty:
    models = df_metrics_analysis['model'].unique().tolist()
    n_models = len(models)
    if n_models > 0:
        n_cols_model = 3
        n_rows_model = (n_models + n_cols_model - 1) // n_cols_model
        fig_cm_model, axes_cm_model = plt.subplots(n_rows_model, n_cols_model, figsize=(n_cols_model * 5, n_rows_model * 4.5), squeeze=False)
        axes_cm_model_flat = axes_cm_model.flatten()

        for i, model_iter in enumerate(models):
            if i >= len(axes_cm_model_flat): break
            model_df_cm = df_metrics_analysis[df_metrics_analysis['model'] == model_iter]
            plot_confusion_matrix(model_df_cm['real_outcome'], model_df_cm['llm_predicted_binary_outcome'],
                                   f'CM - {str(model_iter)}', axes_cm_model_flat[i], labels=LABELS)
        
        for j in range(i + 1, len(axes_cm_model_flat)): axes_cm_model_flat[j].axis('off')
        plt.suptitle('Confusion Matrices per Model (LLM vs Real)', fontsize=16, y=1.02 if n_rows_model > 1 else 1.05)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97 if n_rows_model > 1 else 0.93]);
        plt.savefig(os.path.join(OUTPUT_DIR, 's3_1_confusion_matrices_by_model.png'), dpi=300); plt.close(fig_cm_model)
        logger.info("Per-model confusion matrix plots saved.")

# Per-Persona CMs
if 'persona' in df_metrics_analysis.columns and not persona_metrics_df.empty:
    personas = df_metrics_analysis['persona'].unique().tolist()
    n_personas = len(personas)
    if n_personas > 0:
        n_cols_persona = min(4, n_personas) # Max 4 columns
        n_rows_persona = (n_personas + n_cols_persona - 1) // n_cols_persona
        fig_cm_persona, axes_cm_persona = plt.subplots(n_rows_persona, n_cols_persona, figsize=(n_cols_persona * 5, n_rows_persona * 4.5), squeeze=False)
        axes_cm_persona_flat = axes_cm_persona.flatten()

        for i, persona_iter in enumerate(personas):
            if i >= len(axes_cm_persona_flat): break
            persona_df_cm = df_metrics_analysis[df_metrics_analysis['persona'] == persona_iter]
            plot_confusion_matrix(persona_df_cm['real_outcome'], persona_df_cm['llm_predicted_binary_outcome'],
                                   f'CM - {str(persona_iter)}', axes_cm_persona_flat[i], labels=LABELS)

        for j in range(i + 1, len(axes_cm_persona_flat)): axes_cm_persona_flat[j].axis('off')
        plt.suptitle('Confusion Matrices per Persona (LLM vs Real)', fontsize=16, y=1.02 if n_rows_persona > 1 else 1.05)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97 if n_rows_persona > 1 else 0.93]);
        plt.savefig(os.path.join(OUTPUT_DIR, 's3_1_confusion_matrices_by_persona.png'), dpi=300); plt.close(fig_cm_persona)
        logger.info("Per-persona confusion matrix plots saved.")

# 6.2 Metric Comparison Bar Charts
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'Specificity', 'MCC']

# Per-Model Metrics Comparison
if not model_metrics_df.empty:
    logger.info("Generating per-model performance metrics bar chart...")
    model_metrics_df[metrics_to_plot].plot(kind='bar', figsize=(14, 7))
    plt.title('Model Performance Metrics Comparison (vs. Real Outcome)', fontsize=16)
    plt.ylabel('Score', fontsize=14); plt.xlabel('Model', fontsize=14); plt.xticks(rotation=45, ha='right')
    plt.ylim(min(0, model_metrics_df[metrics_to_plot].min().min() - 0.05) if model_metrics_df[metrics_to_plot].min().min() < 0 else 0, 1.0) # Adjust ylim for MCC
    plt.legend(title='Metric', bbox_to_anchor=(1.02, 1), loc='upper left'); plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 's3_1_metrics_comparison_by_model.png'), dpi=300); plt.close()
    logger.info("Per-model metrics comparison bar chart saved.")

# Per-Persona Metrics Comparison
if not persona_metrics_df.empty:
    logger.info("Generating per-persona performance metrics bar chart...")
    persona_metrics_df[metrics_to_plot].plot(kind='bar', figsize=(14, 7))
    plt.title('Persona Performance Metrics Comparison (vs. Real Outcome)', fontsize=16)
    plt.ylabel('Score', fontsize=14); plt.xlabel('Persona', fontsize=14); plt.xticks(rotation=45, ha='right')
    plt.ylim(min(0, persona_metrics_df[metrics_to_plot].min().min() - 0.05) if persona_metrics_df[metrics_to_plot].min().min() < 0 else 0, 1.0)
    plt.legend(title='Metric', bbox_to_anchor=(1.02, 1), loc='upper left'); plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 's3_1_metrics_comparison_by_persona.png'), dpi=300); plt.close()
    logger.info("Per-persona metrics comparison bar chart saved.")

# --- End of Analysis ---
logger.info("\n" + "=" * 70)
logger.info("Stage 3.1 Detailed Comparison Metrics Assessment Complete")
logger.info("=" * 70)
logger.info(f"Results saved in: {OUTPUT_DIR}")
logger.info(f"Log file saved to: {LOG_FILE}")