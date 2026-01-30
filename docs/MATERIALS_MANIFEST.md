# Materials Manifest

## Core data
- `data/raw/analysis_dataset_full_new.jsonl`: merged raw records prior to preprocessing.
- `data/raw/proposal_final_v1_newcategory.json`: proposal metadata and manual categories.
- `data/processed/analysis_dataset_full_new.parquet`: merged raw dataset in Parquet format.
- `data/processed/analysis_dataset_processed.parquet`: cleaned analysis dataset used in the paper.
- `data/processed/analysis_dataset_processed.jsonl`: JSONL mirror of the processed dataset.

## Stability experiment inputs
- `data/raw/simulation_results_3model_3temp.jsonl`
- `data/raw/simulation_results_grok3_3temp.jsonl`
- `data/raw/simulation_results_run1.jsonl`
- `data/raw/simulation_results_run2.jsonl`
- `data/raw/simulation_results_test_temp.jsonl`

## Analysis scripts
- `src/preprocess_main_dataset.py`: preprocessing and feature construction.
- `src/analyse_stage1.py` to `src/analyse_stage4.2&4.3.py`: stage analyses.
- `src/analyse_committee_decision.py`, `src/analyse_divergence_drivers.py`, `src/analyse_stability_check.py`: supplementary analyses.

## Documentation
- `docs/DATASET_DESCRIPTION.md`: dataset scope and file overview.
- `docs/DATA_DICTIONARY.md`: variable definitions for the 85-column dataset.
- `docs/CODING_SCHEME.md`: category coding scheme for `new_category`.
- `docs/DATA_PROVENANCE.md`: data sources and context alignment notes.
- `docs/ENVIRONMENT.md`: Python and library versions.
- `docs/PROMPTS.md`: prompt templates and persona instructions used in simulations.
- `docs/PROCESSING.md`: preprocessing and transformation details.
- `data/README.md`: data directory guide.
- `README.md`: full pipeline and replication steps.
