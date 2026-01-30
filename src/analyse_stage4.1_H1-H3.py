import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import numpy as np
import os
import logging
import datetime
import sys

# Configuration and logging setup
SCRIPT_NAME = "stage4_1_hypothesis_H1_H2_H3"
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR = 'dao_analysis_results'
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, f'{SCRIPT_NAME}_{TIMESTAMP}')
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_FILE = os.path.join(OUTPUT_DIR, f'{SCRIPT_NAME}_log.txt')
original_stdout = sys.stdout

# Remove existing handlers from the root logger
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

# Pandas display options
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_colwidth', None)

logger.info(f"--- {SCRIPT_NAME} Script Started ---")
logger.info(f"Analysis results will be saved to: {OUTPUT_DIR}/")
logger.info(f"Console output is being logged to: {LOG_FILE}")

# Data loading
PROCESSED_DATA_PATH = 'dataset/analysis_dataset_processed.parquet'
logger.info(f"Loading preprocessed data from: {PROCESSED_DATA_PATH}")
try:
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    logger.info(f"Successfully loaded preprocessed dataset. Shape: {df.shape}")
    logger.info(f"Input data file used: {PROCESSED_DATA_PATH}")
    logger.info(f"Columns in loaded dataset: {df.columns.tolist()}")

    # Ensure categorical types are properly set
    cols_to_category = ['model', 'persona', 'vote', 'real_outcome']
    for col_cat in cols_to_category:
        if col_cat in df.columns:
            if df[col_cat].isnull().any() and df[col_cat].dtype != 'category':
                 df[col_cat] = df[col_cat].astype(str).astype('category')
            elif df[col_cat].dtype != 'category':
                 df[col_cat] = df[col_cat].astype('category')
            logger.info(f"Column '{col_cat}' ensured as category type.")
        else:
            logger.warning(f"Categorical column '{col_cat}' not found in dataset.")
    
    if 'agreement_numeric' not in df.columns:
        logger.error("FATAL: 'agreement_numeric' column missing from preprocessed data. Cannot proceed with H2/H3.")
    else:
        logger.info("'agreement_numeric' column found.")

except FileNotFoundError:
    logger.error(f"FATAL: Data file '{PROCESSED_DATA_PATH}' not found.")
    sys.exit(1)
except Exception as e:
    logger.error(f"FATAL: Error during data loading: {e}", exc_info=True)
    sys.exit(1)

# Define significance level
ALPHA_H = 0.05

# H1: Vote Distribution Association Tests (Chi-squared)
logger.info("\n" + "=" * 70)
logger.info("H1: Vote Distribution Association Tests (Chi-squared)")
logger.info("=" * 70)

if 'model' in df.columns and 'vote' in df.columns:
    logger.info("\n--- H1a: Model vs. Vote Distribution ---")
    try:
        model_vote_crosstab = pd.crosstab(df['model'], df['vote'])
        logger.info(f"Contingency Table (Model vs. Vote):\n{model_vote_crosstab.to_string()}")
        model_vote_crosstab.to_csv(os.path.join(OUTPUT_DIR, "h1a_model_vote_crosstab.csv"))
        
        chi2_model, p_model, dof_model, expected_model = stats.chi2_contingency(model_vote_crosstab)
        logger.info(f"\nChi-squared Test Results (Model vs. Vote):")
        logger.info(f"  Chi-squared Statistic: {chi2_model:.4f}")
        logger.info(f"  Degrees of Freedom: {dof_model}")
        logger.info(f"  P-value: {p_model:.4g}")
        if p_model < ALPHA_H:
            logger.info(f"  Conclusion: Reject H0 (p < {ALPHA_H}). There is a statistically significant association between LLM model and vote distribution.")
        else:
            logger.info(f"  Conclusion: Fail to reject H0 (p >= {ALPHA_H}). No statistically significant association found between LLM model and vote distribution.")
        
        h1a_results_df = pd.DataFrame({
            'Test': ['Model vs. Vote'], 'Chi2_Statistic': [chi2_model], 'DoF': [dof_model], 'P_Value': [p_model], 'Significant': [p_model < ALPHA_H]
        })
        h1a_results_df.to_csv(os.path.join(OUTPUT_DIR, "h1a_chi2_results.csv"), index=False)
        logger.info(f"H1a Chi-squared results saved to CSV.")

    except Exception as e_h1a:
        logger.error(f"Error during H1a analysis: {e_h1a}", exc_info=True)
else:
    logger.warning("Skipping H1a: 'model' or 'vote' column missing.")

if 'persona' in df.columns and 'vote' in df.columns:
    logger.info("\n--- H1b: Persona vs. Vote Distribution ---")
    try:
        persona_vote_crosstab = pd.crosstab(df['persona'], df['vote'])
        logger.info(f"Contingency Table (Persona vs. Vote):\n{persona_vote_crosstab.to_string()}")
        persona_vote_crosstab.to_csv(os.path.join(OUTPUT_DIR, "h1b_persona_vote_crosstab.csv"))

        chi2_persona, p_persona, dof_persona, expected_persona = stats.chi2_contingency(persona_vote_crosstab)
        logger.info(f"\nChi-squared Test Results (Persona vs. Vote):")
        logger.info(f"  Chi-squared Statistic: {chi2_persona:.4f}")
        logger.info(f"  Degrees of Freedom: {dof_persona}")
        logger.info(f"  P-value: {p_persona:.4g}")
        if p_persona < ALPHA_H:
            logger.info(f"  Conclusion: Reject H0 (p < {ALPHA_H}). There is a statistically significant association between persona and vote distribution.")
        else:
            logger.info(f"  Conclusion: Fail to reject H0 (p >= {ALPHA_H}). No statistically significant association found between persona and vote distribution.")

        h1b_results_df = pd.DataFrame({
            'Test': ['Persona vs. Vote'], 'Chi2_Statistic': [chi2_persona], 'DoF': [dof_persona], 'P_Value': [p_persona], 'Significant': [p_persona < ALPHA_H]
        })
        h1b_results_df.to_csv(os.path.join(OUTPUT_DIR, "h1b_chi2_results.csv"), index=False)
        logger.info(f"H1b Chi-squared results saved to CSV.")

    except Exception as e_h1b:
        logger.error(f"Error during H1b analysis: {e_h1b}", exc_info=True)
else:
    logger.warning("Skipping H1b: 'persona' or 'vote' column missing.")

# H2 & H3: Impact on Agreement Rate (ANOVA)
logger.info("\n" + "=" * 70)
logger.info("H2 & H3: Impact on LLM-Reality Agreement Rate (ANOVA)")
logger.info("=" * 70)

if 'agreement_numeric' not in df.columns:
    logger.error("Skipping H2 & H3 ANOVA analyses: 'agreement_numeric' column is missing.")
else:
    # Data preparation for ANOVA
    df_anova = df.dropna(subset=['agreement_numeric', 'model', 'persona']).copy()
    logger.info(f"Data shape for ANOVA (after dropping NaNs in agreement_numeric, model, persona): {df_anova.shape}")

    if df_anova.empty or df_anova['model'].nunique() < 2 or df_anova['persona'].nunique() < 2:
        logger.warning("Not enough data or groups for ANOVA after filtering. Skipping H2/H3.")
    else:
        # H2a: Model Main Effect on Agreement
        logger.info("\n--- H2a: Model Main Effect on Agreement ---")
        try:
            model_groups_h2 = [group_data['agreement_numeric'].values for name, group_data in df_anova.groupby('model', observed=False)]
            
            if all(len(g) >= 2 for g in model_groups_h2) and len(model_groups_h2) >=2:
                # Levene's Test
                levene_stat_h2m, levene_p_h2m = stats.levene(*model_groups_h2)
                logger.info(f"Levene's Test for Homogeneity of Variances (Model): Statistic={levene_stat_h2m:.4f}, P-value={levene_p_h2m:.4g}")

                # Standard One-way ANOVA
                f_stat_h2m_anova, p_val_h2m_anova = stats.f_oneway(*model_groups_h2)
                logger.info(f"Standard One-way ANOVA Results (Model vs. Agreement):")
                logger.info(f"  F-Statistic: {f_stat_h2m_anova:.4f}, P-value (ANOVA): {p_val_h2m_anova:.4g}")
                significant_anova_h2m = p_val_h2m_anova < ALPHA_H
                
                if levene_p_h2m < ALPHA_H:
                    logger.warning(f"  Warning: Variances for Model groups are NOT equal (Levene's p < {ALPHA_H}). Standard ANOVA results should be interpreted with caution.")
                    logger.info("  Performing Kruskal-Wallis H test as variances are not equal...")
                    try:
                        h_stat_kw_model, p_val_kw_model = stats.kruskal(*model_groups_h2)
                        logger.info(f"  Kruskal-Wallis H Test Results (Model vs. Agreement):")
                        logger.info(f"    H-Statistic: {h_stat_kw_model:.4f}, P-value (Kruskal-Wallis): {p_val_kw_model:.4g}")
                        
                        kw_results_model_df = pd.DataFrame({
                            'Test_Type': ['Kruskal-Wallis'], 'Factor': ['Model'], 
                            'Statistic_Value': [h_stat_kw_model], 'P_Value': [p_val_kw_model],
                            'Levene_P_Value_Homogeneity': [levene_p_h2m],
                            'Significant_Factor_KW': [p_val_kw_model < ALPHA_H]
                        })
                        kw_results_model_df.to_csv(os.path.join(OUTPUT_DIR, "h2a_kruskal_wallis_model_results.csv"), index=False)
                        logger.info(f"  H2a Kruskal-Wallis (Model) results saved to CSV.")

                        if p_val_kw_model < ALPHA_H:
                             logger.info(f"    Conclusion (Kruskal-Wallis): Reject H0 (p < {ALPHA_H}). Significant difference in agreement_numeric medians/distributions across LLM models.")
                        else:
                             logger.info(f"    Conclusion (Kruskal-Wallis): Fail to reject H0 (p >= {ALPHA_H}). No significant difference in agreement_numeric medians/distributions across LLM models.")
                    except Exception as e_kw_m:
                        logger.error(f"    Error during Kruskal-Wallis test for Model: {e_kw_m}", exc_info=True)
                else:
                    logger.info(f"  Variances for Model groups are homogeneous (Levene's p >= {ALPHA_H}). Standard ANOVA results are appropriate for mean comparison.")

                if significant_anova_h2m:
                    logger.info(f"  Conclusion (ANOVA): Reject H0 (p < {ALPHA_H}). Significant difference in mean agreement_numeric across LLM models.")
                    if levene_p_h2m >= ALPHA_H:
                        logger.info("  Performing Tukey HSD post-hoc test for Model (as variances are homogeneous)...")
                        try:
                            tukey_model_h2 = pairwise_tukeyhsd(endog=df_anova['agreement_numeric'], groups=df_anova['model'], alpha=ALPHA_H)
                            logger.info(f"  Tukey HSD Results (Model):\n{tukey_model_h2.summary().as_text()}")
                            with open(os.path.join(OUTPUT_DIR, "h2a_tukey_hsd_model.txt"), "w", encoding='utf-8') as f_tukey_m: f_tukey_m.write(str(tukey_model_h2.summary()))
                            logger.info(f"  H2a Tukey HSD (Model) results saved to TXT.")
                        except Exception as e_tukey_m:
                            logger.error(f"Error during Tukey HSD for Model: {e_tukey_m}", exc_info=True)
                    else:
                        logger.warning("  Skipping Tukey HSD for Model due to unequal variances. If Kruskal-Wallis was significant, consider non-parametric post-hoc tests (e.g., Dunn's test - not implemented here).")
                else:
                    logger.info(f"  Conclusion (ANOVA): Fail to reject H0 (p >= {ALPHA_H}). No significant difference in mean agreement_numeric across LLM models.")
            else:
                logger.warning("Not enough samples or groups for Levene/ANOVA/Kruskal-Wallis for H2a (Model). Please check data: at least 2 groups, each with at least 2 samples.")
        except Exception as e_h2a_outer:
            logger.error(f"Outer error during H2a (Model analysis) processing: {e_h2a_outer}", exc_info=True)

        # H2b: Persona Main Effect on Agreement
        logger.info("\n--- H2b: Persona Main Effect on Agreement ---")
        try:
            persona_groups_h2 = [group_data['agreement_numeric'].values for name, group_data in df_anova.groupby('persona', observed=False)]
            
            if all(len(g) >= 2 for g in persona_groups_h2) and len(persona_groups_h2) >=2:
                # Levene's Test
                levene_stat_h2p, levene_p_h2p = stats.levene(*persona_groups_h2)
                logger.info(f"Levene's Test for Homogeneity of Variances (Persona): Statistic={levene_stat_h2p:.4f}, P-value={levene_p_h2p:.4g}")

                # Standard One-way ANOVA
                f_stat_h2p_anova, p_val_h2p_anova = stats.f_oneway(*persona_groups_h2)
                logger.info(f"Standard One-way ANOVA Results (Persona vs. Agreement):")
                logger.info(f"  F-Statistic: {f_stat_h2p_anova:.4f}, P-value (ANOVA): {p_val_h2p_anova:.4g}")
                significant_anova_h2p = p_val_h2p_anova < ALPHA_H
                
                if levene_p_h2p < ALPHA_H:
                    logger.warning(f"  Warning: Variances for Persona groups are NOT equal (Levene's p < {ALPHA_H}). Standard ANOVA results should be interpreted with caution.")
                    logger.info("  Performing Kruskal-Wallis H test as a robust alternative...")
                    try:
                        h_stat_kw_persona, p_val_kw_persona = stats.kruskal(*persona_groups_h2)
                        logger.info(f"  Kruskal-Wallis H Test Results (Persona vs. Agreement):")
                        logger.info(f"    H-Statistic: {h_stat_kw_persona:.4f}, P-value (Kruskal-Wallis): {p_val_kw_persona:.4g}")
                        
                        kw_results_persona_df = pd.DataFrame({
                            'Test_Type': ['Kruskal-Wallis'], 'Factor': ['Persona'],
                            'Statistic_Value': [h_stat_kw_persona], 'P_Value': [p_val_kw_persona],
                            'Levene_P_Value_Homogeneity': [levene_p_h2p],
                            'Significant_Factor_KW': [p_val_kw_persona < ALPHA_H]
                        })
                        kw_results_persona_df.to_csv(os.path.join(OUTPUT_DIR, "h2b_kruskal_wallis_persona.csv"), index=False)
                        logger.info(f"  H2b Kruskal-Wallis (Persona) results saved to CSV.")

                        if p_val_kw_persona < ALPHA_H:
                             logger.info(f"    Conclusion (Kruskal-Wallis): Reject H0 (p < {ALPHA_H}). Significant difference in agreement_numeric medians/distributions across Personas.")
                        else:
                             logger.info(f"    Conclusion (Kruskal-Wallis): Fail to reject H0 (p >= {ALPHA_H}). No significant difference in agreement_numeric medians/distributions across Personas.")
                    except Exception as e_kw_p:
                        logger.error(f"    Error during Kruskal-Wallis test for Persona: {e_kw_p}", exc_info=True)
                else:
                    logger.info(f"  Variances for Persona groups are homogeneous (Levene's p >= {ALPHA_H}). Standard ANOVA results are appropriate for mean comparison.")

                if significant_anova_h2p:
                    logger.info(f"  Conclusion (ANOVA): Reject H0 (p < {ALPHA_H}). Significant difference in mean agreement_numeric across Personas.")
                    if levene_p_h2p >= ALPHA_H:
                        logger.info("  Performing Tukey HSD post-hoc test for Persona...")
                        try:
                            tukey_persona_h2 = pairwise_tukeyhsd(endog=df_anova['agreement_numeric'], groups=df_anova['persona'], alpha=ALPHA_H)
                            logger.info(f"  Tukey HSD Results (Persona):\n{tukey_persona_h2.summary().as_text()}")
                            with open(os.path.join(OUTPUT_DIR, "h2b_tukey_hsd_persona.txt"), "w", encoding='utf-8') as f_tukey_p: f_tukey_p.write(str(tukey_persona_h2.summary()))
                            logger.info(f"  H2b Tukey HSD (Persona) results saved to TXT.")
                        except Exception as e_tukey_p:
                            logger.error(f"Error during Tukey HSD for Persona: {e_tukey_p}", exc_info=True)
                    else:
                        logger.warning("  Skipping Tukey HSD for Persona due to unequal variances. If Kruskal-Wallis was significant, consider non-parametric post-hoc tests (e.g., Dunn's test - not implemented here).")
                else:
                    logger.info(f"  Conclusion (ANOVA): Fail to reject H0 (p >= {ALPHA_H}). No significant difference in mean agreement_numeric across Personas.")
            else:
                logger.warning("Not enough samples or groups for Levene/ANOVA/Kruskal-Wallis for H2b (Persona). Please check data: at least 2 groups, each with at least 2 samples.")
        except Exception as e_h2b_outer:
            logger.error(f"Outer error during H2b (Persona analysis) processing: {e_h2b_outer}", exc_info=True)

        # H3: Model and Persona Interaction Effect (Two-way ANOVA)
        logger.info("\n--- H3: Model & Persona Interaction Effect on Agreement (Two-way ANOVA) ---")
        try:
            formula_h3 = 'agreement_numeric ~ C(model) + C(persona) + C(model):C(persona)'
            logger.info(f"Fitting Two-way ANOVA model with formula: {formula_h3}")
            
            interaction_check = df_anova.groupby(['model', 'persona'], observed=False)['agreement_numeric'].count()
            if (interaction_check < 2).any():
                logger.warning(f"Warning for H3: Some model-persona combinations have fewer than 2 observations. Interaction results might be unreliable or model may fail.")
                logger.warning(f"Cell counts for model-persona combinations:\n{interaction_check.unstack(fill_value=0).to_string()}")

            model_anova_h3 = ols(formula_h3, data=df_anova).fit()
            anova_table_h3_results = sm.stats.anova_lm(model_anova_h3, typ=2)
            
            logger.info(f"Two-way ANOVA Table (Model * Persona on Agreement):\n{anova_table_h3_results.to_string()}")
            anova_table_h3_results.to_csv(os.path.join(OUTPUT_DIR, "h3_anova_table_interaction.csv"))
            logger.info(f"H3 Two-way ANOVA table saved to CSV.")

            interaction_p_value_h3 = anova_table_h3_results.loc['C(model):C(persona)', 'PR(>F)']
            logger.info(f"\nP-value for Interaction Effect (C(model):C(persona)): {interaction_p_value_h3:.4g}")
            significant_h3 = interaction_p_value_h3 < ALPHA_H
            logger.info(f"  Conclusion: {'Reject H0' if significant_h3 else 'Fail to reject H0'} (p {'<' if significant_h3 else '>='} {ALPHA_H}). "
                        f"{'There is a statistically significant interaction effect' if significant_h3 else 'No statistically significant interaction effect found'} between model and persona on agreement_numeric.")
        except Exception as e_h3:
            logger.error(f"Error during H3 (Two-way ANOVA) analysis: {e_h3}", exc_info=True)

logger.info("\n" + "=" * 70)
logger.info(f"{SCRIPT_NAME} Complete")
logger.info(f"Log and result files saved in: {OUTPUT_DIR}")
logger.info("=" * 70)