# Data Processing and Transformations

## Primary Preprocessing Script
- Script: `src/preprocess_main_dataset.py`
- Input (as coded): `dataset/analysis_dataset_full_new.parquet` or `dataset/analysis_dataset_full_new.jsonl`
- Output (as coded): `results/processed_data/analysis_dataset_processed.parquet` and `.jsonl`

Note: In this repository, the data lives under `data/`. When re-running the preprocessing script, either update the file paths in the script or create symlinks to match the expected layout. The processed dataset is stored once in `data/processed/` (duplicate copies under outputs are not retained).

## Processing Steps
1) **Uniqueness check**
   - Validates `task_id` uniqueness when present.

2) **Categorical standardization**
   - Normalizes `vote` and `real_outcome` to title case.
   - Collapses variations of abstain into `Abstain`.

3) **Score cleaning**
   - Converts all `score_*` columns to numeric.
   - Clips scores to the 1-5 range.
   - Imputes missing score values with the median per column.

4) **Missing-value audit**
   - Logs columns with remaining missing values after score imputation.

5) **Derived features**
   - `agreement_numeric`: 1 if LLM vote matches `real_outcome`, 0 otherwise. Set to NaN when `vote` is `Abstain` or `real_outcome` is not in {`Passed`, `Failed`}.
   - `avg_score`: mean of the five `score_*` columns.
   - `eth_request_pct`: `total_value_eth / td_current_eth_balance * 100` (NaN if balance is missing or zero).

6) **Cleanup**
   - Drops any intermediate `scores` dictionary column if present.

## Stability Experiments
The stability analysis uses separate raw JSONL files in `data/raw/`:
- `simulation_results_3model_3temp.jsonl`
- `simulation_results_grok3_3temp.jsonl`
- `simulation_results_run1.jsonl`
- `simulation_results_run2.jsonl`

See `src/analyse_stability_check.py` for the full evaluation logic.
