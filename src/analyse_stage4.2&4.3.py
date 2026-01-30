import pandas as pd
import numpy as np
import os
import logging
import re
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import sys
import statsmodels.api as sm

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.impute import SimpleImputer
import warnings
import traceback

warnings.filterwarnings('ignore')

# Configuration and logging setup
SCRIPT_NAME = "stage4_2_4_3_predictive_modeling"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'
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

sns.set(style="whitegrid")
plt.style.use('seaborn-v0_8-pastel')

logger.info(f"--- {SCRIPT_NAME} Script Started ---")
logger.info(f"Analysis results will be saved to: {OUTPUT_DIR}/")
logger.info(f"Console output is being logged to: {LOG_FILE}")

# Data loading and preparation
PROCESSED_DATA_PATH = 'dataset/analysis_dataset_processed.parquet'
if not os.path.exists(PROCESSED_DATA_PATH):
    fallback_dataset = os.path.join('results', 'processed_data', os.path.basename(PROCESSED_DATA_PATH))
    if os.path.exists(fallback_dataset):
        PROCESSED_DATA_PATH = fallback_dataset
logger.info(f"Loading preprocessed data from: {PROCESSED_DATA_PATH}")
try:
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    logger.info(f"Successfully loaded preprocessed dataset. Shape: {df.shape}")
    logger.info(f"Input data file used: {PROCESSED_DATA_PATH}")

    # Filter 'Abstain' votes
    df_model = df[df['vote'].astype(str) != 'Abstain'].copy()
    logger.info(f"Shape after filtering 'Abstain' votes: {df_model.shape}")
    if df_model.empty:
        logger.error("FATAL: No data remaining after filtering 'Abstain' votes. Cannot proceed.")
        sys.exit(1)

    # Create target variable: vote_numeric (1=For, 0=Against)
    df_model['vote_numeric'] = df_model['vote'].astype(str).apply(lambda x: 1 if x == 'For' else 0)
    logger.info("Created target variable 'vote_numeric' (1=For, 0=Against).")

    # Define feature columns
    categorical_features_pm = ['model', 'persona', 'new_category']
    numerical_features_pm = [
        'total_value_eth', 'desc_length',
        'td_current_eth_usdc_price', 'td_current_total_usdc_value',
        'avg_auction_price_eth', 'td_change90d_total_usdc_value_change_pct',
        'td_change1y_total_usdc_value_change_pct',
        'eth_request_pct',
        'avg_score'
    ]

    target_pm = 'vote_numeric'

    # Check feature columns existence and data types
    all_features_pm = categorical_features_pm + numerical_features_pm
    missing_cols_pm = [col for col in all_features_pm if col not in df_model.columns]
    if missing_cols_pm:
        logger.error(f"FATAL: Following feature columns are missing from the DataFrame: {missing_cols_pm}")
        sys.exit(1)

    for col in categorical_features_pm:
        if df_model[col].isnull().any():
            logger.warning(f"Categorical feature '{col}' has NaNs. Converting to string then category.")
            df_model[col] = df_model[col].astype(str).astype('category')
        else:
            df_model[col] = df_model[col].astype('category')
    
    for col in numerical_features_pm:
        df_model[col] = pd.to_numeric(df_model[col], errors='coerce')
        if df_model[col].isnull().any():
            logger.warning(f"Numerical feature '{col}' has NaNs after coercion. Imputation in pipeline will handle this.")

    # Separate features and target variable
    X_pm = df_model[all_features_pm]
    y_pm = df_model[target_pm]

    logger.info(f"Features (X) shape: {X_pm.shape}")
    logger.info(f"Target (y) shape: {y_pm.shape}")
    logger.info(f"Numerical features used: {numerical_features_pm}")
    logger.info(f"Categorical features used: {categorical_features_pm}")

except FileNotFoundError:
    logger.error(f"FATAL: Data file '{PROCESSED_DATA_PATH}' not found.")
    sys.exit(1)
except Exception as e:
    logger.error(f"FATAL: Error during data loading or initial preparation: {e}", exc_info=True)
    sys.exit(1)

# Data preprocessing pipeline
numeric_transformer_pm = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_transformer_pm = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
])
preprocessor_pm = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer_pm, numerical_features_pm),
        ('cat', categorical_transformer_pm, categorical_features_pm)
    ],
    remainder='passthrough'
)
logger.info("Created data preprocessing pipeline for predictive models.")

# Logistic Regression Model
logger.info("\n" + "=" * 70)
logger.info("Logistic Regression Model")
logger.info("=" * 70)
lr_pipeline_pm = Pipeline(steps=[
    ('preprocessor', preprocessor_pm),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42, max_iter=200, class_weight='balanced'))
])

try:
    logger.info("Evaluating Logistic Regression performance using 5-fold stratified cross-validation...")
    cv_strat_pm = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores_acc_lr = cross_val_score(lr_pipeline_pm, X_pm, y_pm, cv=cv_strat_pm, scoring='accuracy', n_jobs=-1)
    cv_scores_roc_lr = cross_val_score(lr_pipeline_pm, X_pm, y_pm, cv=cv_strat_pm, scoring='roc_auc', n_jobs=-1)
    logger.info(f"  LR Cross-validation Accuracy: {cv_scores_acc_lr.mean():.4f} +/- {cv_scores_acc_lr.std():.4f}")
    logger.info(f"  LR Cross-validation ROC AUC: {cv_scores_roc_lr.mean():.4f} +/- {cv_scores_roc_lr.std():.4f}")
    
    lr_cv_results_df = pd.DataFrame({
        'Metric': ['Accuracy_mean', 'Accuracy_std', 'ROC_AUC_mean', 'ROC_AUC_std'],
        'Value': [cv_scores_acc_lr.mean(), cv_scores_acc_lr.std(), cv_scores_roc_lr.mean(), cv_scores_roc_lr.std()]
    })
    lr_cv_results_df.to_csv(os.path.join(OUTPUT_DIR, "s4_2_lr_cv_performance.csv"), index=False)
    logger.info(f"LR CV performance metrics saved to CSV.")

    logger.info("Fitting Logistic Regression on the full dataset...")
    lr_pipeline_pm.fit(X_pm, y_pm)

    # Get feature names after preprocessing
    cat_encoder_lr = lr_pipeline_pm.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
    encoded_cat_features_lr = cat_encoder_lr.get_feature_names_out(categorical_features_pm)
    all_feature_names_lr = numerical_features_pm + list(encoded_cat_features_lr)

    # Get coefficients from sklearn model
    coefficients_lr_sklearn = lr_pipeline_pm.named_steps['classifier'].coef_[0]
    intercept_lr_sklearn = lr_pipeline_pm.named_steps['classifier'].intercept_[0]
    
    coeff_df_lr_sklearn = pd.DataFrame({'Feature': all_feature_names_lr, 'Coefficient_sklearn': coefficients_lr_sklearn})
    intercept_df_lr_sklearn = pd.DataFrame({'Feature': ['Intercept_sklearn'], 'Coefficient_sklearn': [intercept_lr_sklearn]})
    coeff_df_lr_sklearn = pd.concat([intercept_df_lr_sklearn, coeff_df_lr_sklearn], ignore_index=True)

    # Re-fit with statsmodels for detailed statistics
    logger.info("\nFitting Logistic Regression with statsmodels for detailed statistics (p-values, CIs)...")
    X_pm_processed = lr_pipeline_pm.named_steps['preprocessor'].transform(X_pm)
    
    if hasattr(X_pm_processed, "toarray"):
        X_pm_processed_dense = X_pm_processed.toarray()
    else:
        X_pm_processed_dense = X_pm_processed
        
    X_sm = sm.add_constant(X_pm_processed_dense, has_constant='add')

    logit_model_sm = sm.Logit(y_pm, X_sm)
    logit_results_sm = logit_model_sm.fit(maxiter=200)

    logger.info("\nStatsmodels Logistic Regression Results Summary:")
    logger.info(f"\n{logit_results_sm.summary()}")

    # Extract coefficients, p-values, CIs, and ORs from statsmodels results
    sm_coeffs = logit_results_sm.params
    sm_p_values = logit_results_sm.pvalues
    sm_conf_int = logit_results_sm.conf_int()
    sm_odds_ratios = np.exp(sm_coeffs)

    feature_names_for_sm_df = ['Intercept'] + all_feature_names_lr 
    
    if len(sm_coeffs) == len(feature_names_for_sm_df):
        results_summary_df_sm = pd.DataFrame({
            'Feature': feature_names_for_sm_df,
            'Coefficient': sm_coeffs.values,
            'Std_Err': logit_results_sm.bse.values,
            'z_value': logit_results_sm.tvalues.values,
            'P_Value': sm_p_values.values,
            'Conf_Int_Lower': sm_conf_int[0].values,
            'Conf_Int_Upper': sm_conf_int[1].values,
            'Odds_Ratio': sm_odds_ratios.values
        })
        results_summary_df_sm = results_summary_df_sm.sort_values(by='Odds_Ratio', ascending=False)
        
        logger.info(f"\nStatsmodels Logistic Regression Coefficients, P-values, CIs, and Odds Ratios (Sorted by Odds Ratio):\n"
                    f"{results_summary_df_sm.to_string(float_format='%.4f')}")
        
        detailed_lr_output_path = os.path.join(OUTPUT_DIR, "s4_3_statsmodels_logistic_regression_detailed.csv")
        results_summary_df_sm.to_csv(detailed_lr_output_path, index=False)
        logger.info(f"Statsmodels LR detailed results saved to: {detailed_lr_output_path}")

        logger.info(f"\nLogistic Regression Odds Ratios (from statsmodels, Top 10 by absolute coefficient):\n"
                    f"{results_summary_df_sm.iloc[results_summary_df_sm['Coefficient'].abs().argsort()[::-1]].head(10)[['Feature', 'Coefficient', 'Odds_Ratio', 'P_Value']].to_string(float_format='%.4f')}")
        logger.info(f"\n(Bottom 10 by absolute coefficient):\n"
                    f"{results_summary_df_sm.iloc[results_summary_df_sm['Coefficient'].abs().argsort()[::-1]].tail(10)[['Feature', 'Coefficient', 'Odds_Ratio', 'P_Value']].to_string(float_format='%.4f')}")
        
        coeff_df_lr_for_logging = results_summary_df_sm[['Feature', 'Coefficient', 'Odds_Ratio', 'P_Value']].copy()
        coeff_df_lr_for_logging.rename(columns={'P_Value':'P>|z|'}, inplace=True)
        
        logger.info("\n--- Logistic Regression Coefficient Interpretation (Examples from statsmodels, with P-values): ---")
        logger.info("Note: Odds Ratios > 1 increase likelihood of 'For' vote, < 1 decrease. Interpretation is ceteris paribus.")
        for _, row in coeff_df_lr_for_logging.sort_values(by='Odds_Ratio', ascending=False).head(5).iterrows():
            if row['Feature'] != 'Intercept':
                 logger.info(f"  Feature '{row['Feature']}': Coeff={row['Coefficient']:.4f}, OR={row['Odds_Ratio']:.2f}, P-val={row['P>|z|']:.4f}. "
                             f"Odds of 'For' vote change by a factor of {row['Odds_Ratio']:.2f}.")
        for _, row in coeff_df_lr_for_logging.sort_values(by='Odds_Ratio', ascending=True).head(5).iterrows():
            if row['Feature'] != 'Intercept':
                 logger.info(f"  Feature '{row['Feature']}': Coeff={row['Coefficient']:.4f}, OR={row['Odds_Ratio']:.2f}, P-val={row['P>|z|']:.4f}. "
                             f"Odds of 'For' vote change by a factor of {row['Odds_Ratio']:.2f}.")

    else:
        logger.error("Mismatch in feature names length between sklearn preprocessor and statsmodels coefficients. Cannot create detailed summary DataFrame.")
        logger.info("\n(Fallback) Sklearn Logistic Regression Coefficients and Odds Ratios (Top 10 by absolute coefficient):\n"
                    f"{coeff_df_lr_sklearn.iloc[coeff_df_lr_sklearn['Coefficient_sklearn'].abs().argsort()[::-1]].head(10).to_string(float_format='%.4f')}")

except Exception as e_lr:
    logger.error(f"Error during Logistic Regression analysis: {e_lr}", exc_info=True)

# Random Forest Model
logger.info("\n" + "=" * 70)
logger.info("Random Forest Model")
logger.info("=" * 70)
rf_pipeline_pm = Pipeline(steps=[
    ('preprocessor', preprocessor_pm),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced'))
])

try:
    logger.info("Evaluating Random Forest performance using 5-fold stratified cross-validation...")
    cv_scores_acc_rf = cross_val_score(rf_pipeline_pm, X_pm, y_pm, cv=cv_strat_pm, scoring='accuracy', n_jobs=-1)
    cv_scores_roc_rf = cross_val_score(rf_pipeline_pm, X_pm, y_pm, cv=cv_strat_pm, scoring='roc_auc', n_jobs=-1)
    logger.info(f"  RF Cross-validation Accuracy: {cv_scores_acc_rf.mean():.4f} +/- {cv_scores_acc_rf.std():.4f}")
    logger.info(f"  RF Cross-validation ROC AUC: {cv_scores_roc_rf.mean():.4f} +/- {cv_scores_roc_rf.std():.4f}")

    rf_cv_results_df = pd.DataFrame({
        'Metric': ['Accuracy_mean', 'Accuracy_std', 'ROC_AUC_mean', 'ROC_AUC_std'],
        'Value': [cv_scores_acc_rf.mean(), cv_scores_acc_rf.std(), cv_scores_roc_rf.mean(), cv_scores_roc_rf.std()]
    })
    rf_cv_results_df.to_csv(os.path.join(OUTPUT_DIR, "s4_2_rf_cv_performance.csv"), index=False)
    logger.info(f"RF CV performance metrics saved to CSV.")

    logger.info("Fitting Random Forest on the full dataset to extract feature importances...")
    rf_pipeline_pm.fit(X_pm, y_pm)

    importances_rf = rf_pipeline_pm.named_steps['classifier'].feature_importances_
    if 'all_feature_names_lr' in locals():
        feature_importance_df_rf = pd.DataFrame({'Feature': all_feature_names_lr, 'Importance': importances_rf})
        feature_importance_df_rf = feature_importance_df_rf.sort_values(by='Importance', ascending=False)
        logger.info(f"\nRandom Forest Feature Importances (Top 20):\n{feature_importance_df_rf.head(20).to_string(float_format='%.4f')}")
        feature_importance_df_rf.to_csv(os.path.join(OUTPUT_DIR, "s4_2_random_forest_feature_importance.csv"), index=False)
        logger.info(f"RF feature importances saved to CSV.")

        # Visualize feature importance
        if not feature_importance_df_rf.empty:
            plt.figure(figsize=(10, 8))
            sns.barplot(x='Importance', y='Feature', data=feature_importance_df_rf.head(20), palette='viridis')
            plt.title('Top 20 Feature Importances (Random Forest for LLM Vote)', fontsize=16)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 's4_2_rf_feature_importance_top20.png'), dpi=300)
            plt.close()
            logger.info(f"RF feature importance plot saved.")
    else:
        logger.warning("Could not retrieve feature names for RF importance; LR part might have failed.")

except Exception as e_rf:
    logger.error(f"Error during Random Forest analysis: {e_rf}", exc_info=True)

logger.info("\n" + "=" * 70)
logger.info(f"{SCRIPT_NAME} Complete")
logger.info(f"Log and result files saved in: {OUTPUT_DIR}")
logger.info("=" * 70)

if 'original_stdout' in locals() and original_stdout is not None:
    current_stdout_pred = sys.stdout
    print(f"\n{SCRIPT_NAME} analysis complete. Results saved in {OUTPUT_DIR}", file=original_stdout)
else:
    print(f"\n{SCRIPT_NAME} analysis complete. Results saved in {OUTPUT_DIR}")