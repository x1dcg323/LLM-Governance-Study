# Dataset Description

## Overview
This repository contains a curated corpus of NounsDAO governance proposals and large-scale LLM evaluations. The primary analysis dataset has 21,336 rows (7 personas x 6 models x 508 proposals), and the raw data include 17,668 additional stability runs with varied temperatures and repeated executions.

## Corpus Scope
- Proposals: 508 NounsDAO proposals selected from Proposal #1 through #766 after filtering canceled or insufficiently described items.
- Filtering: removed 113 canceled proposals and 145 proposals with insufficient text or heavy reliance on non-text media.
- Time period: August 2021 through March 2025 (see the manuscript for details).
- Evaluation grid: 7 personas (P1-P7) and 6 LLM backends.

## Stability Experiment Breakdown
- Exp 1 (cross-model, 3 temps): 3,150 runs = 50 proposals x 7 personas x 3 models x 3 temperatures (0, 0.5, 1.0).
- Exp 2 (single model, 3 temps): 10,668 runs = 508 proposals x 7 personas x 1 model x 3 temperatures (0, 0.35, 0.7).
- Exp 3 (run-to-run repeatability): 2,800 runs total = 2 independent runs of 1,400 each (100 proposals x 7 personas x 1 model x 2 temperatures: 0, 1.0).
- Additional temperature sweep: 1,050 runs = 50 proposals x 7 personas x 1 model x 3 temperatures (0, 0.35, 0.7).

## Data Files
Raw inputs:
- `data/raw/analysis_dataset_full_new.jsonl`: merged raw records (LLM outputs + proposal metadata) before preprocessing.
- `data/raw/proposal_final_v1_newcategory.json`: proposal metadata and manual category labels.
- `data/raw/simulation_results_3model_3temp.jsonl`: stability experiment (3 models x 3 temps).
- `data/raw/simulation_results_grok3_3temp.jsonl`: stability experiment (single model x 3 temps).
- `data/raw/simulation_results_run1.jsonl` and `data/raw/simulation_results_run2.jsonl`: run-to-run stability experiment.
- `data/raw/simulation_results_test_temp.jsonl`: additional temperature sweep runs.

Processed outputs:
- `data/processed/analysis_dataset_full_new.parquet`: raw merged dataset in Parquet.
- `data/processed/analysis_dataset_processed.parquet`: cleaned analysis dataset used in all stages.
- `data/processed/analysis_dataset_processed.jsonl`: JSONL mirror of the processed dataset.

## Key Outputs
Each processed row includes:
- Proposal identifiers and on-chain metadata.
- Time-aligned treasury and market context.
- LLM evaluation outputs (vote, scores, reasoning text).
- Derived analysis fields such as `agreement_numeric`, `avg_score`, and `eth_request_pct`.

## Privacy and Sensitivity
All identifiers (e.g., proposer addresses) are on-chain public data. No private or off-chain data is included.

## Note on Unused Fields
Some columns are retained for context but are not used in the main analyses (e.g., `is_kol_proposer`, `include_entity_context`). See `docs/DATA_DICTIONARY.md` for column definitions.
