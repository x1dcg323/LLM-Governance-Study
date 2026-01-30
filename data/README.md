# Data Directory

## raw/
- `analysis_dataset_full_new.jsonl`: merged raw records prior to preprocessing.
- `proposal_final_v1_newcategory.json`: proposal metadata and manual category labels.
- `simulation_results_3model_3temp.jsonl`: stability experiment (3 models x 3 temperatures).
- `simulation_results_grok3_3temp.jsonl`: stability experiment (single model x 3 temperatures).
- `simulation_results_run1.jsonl` and `simulation_results_run2.jsonl`: run-to-run stability experiment pairs.
- `simulation_results_test_temp.jsonl`: additional temperature sweep runs.

## processed/
- `analysis_dataset_full_new.parquet`: raw merged dataset in Parquet format.
- `analysis_dataset_processed.parquet`: cleaned analysis dataset used across analysis stages.
- `analysis_dataset_processed.jsonl`: JSONL mirror of the processed dataset.
