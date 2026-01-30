## Data& Scripts Overview

Large language models (LLMs) are instantiated as seven **governance personas** (P1–P7) and evaluated across six frontier models on 508 Nouns DAO proposals, yielding **21,336 structured judgments** plus a **17k-run repeatability audit**. The analyses show:

1. **Instruction-dominant behavior** – persona prompts reliably steer model behavior, creating programmable cognitive diversity.
2. **Systematic divergence from humans** – algorithmic committees expose principled counter-perspectives instead of imitating historical DAO outcomes.
3. **Tiered trustworthiness** – textual reasons and multi-criteria scores are stable, while final votes are sensitive to sampling noise, motivating human escalation for low-trust outputs.

The repository lets readers recreate the full pipeline: preprocessing, Stages 1–4 analyses, committee synthesis, divergence diagnostics, and stability checks.

## Repository Layout

```
├── README.md
├── data/
│   ├── raw/
│   │   ├── simulation_results_*.jsonl
│   │   └── proposal_final_v1_newcategory.json
│   └── processed/
│       ├── analysis_dataset_full_new.parquet
│       ├── analysis_dataset_processed.parquet
│       └── analysis_dataset_processed.jsonl     # optional textual mirror
├── outputs/
│   └── paper_run/               # single canonical set per stage
├── src/
│   ├── preprocess_main_dataset.py
│   ├── stage1_analyse_stage1.py
│   ├── stage2_analyse_stage2.py
│   ├── stage3_1_comparison_metrics.py
│   ├── stage3_2_case_prep.py
│   ├── stage3_3_feature_impact.py
│   ├── stage3_4_environmental.py
│   ├── stage3_5_persona_p7.py
│   ├── stage4_1_hypothesis_H1_H3.py
│   ├── stage4_1_hypothesis_H4_H6.py
│   ├── stage4_2_4_3_predictive_modeling.py
│   ├── analyse_committee_decision.py
│   ├── analyse_divergence_drivers.py
│   └── analyse_stability_check.py

```



## Data Overview

| File | Description |
| --- | --- |
| `data/raw/simulation_results_*.jsonl` | Raw LLM transcripts covering seven personas × six models × 508 proposals (primary corpus + repeatability audit) |
| `data/raw/proposal_final_v1_newcategory.json` | Curated metadata for all proposals and category assignments |
| `data/processed/analysis_dataset_full_new.parquet` | Consolidated table prior to cleaning |
| `data/processed/analysis_dataset_processed.parquet` | Final dataset used throughout the paper (21,336 rows × 85 columns) |
| `docs/PROMPTS.md` | Prompt templates and persona instructions used in the simulations |

> **Privacy note:** Ethereum addresses and proposal metadata are public on-chain records; remove any additional annotations that should remain private before releasing.

## Data Documentation

- `docs/DATASET_DESCRIPTION.md`: dataset scope, counts, and file list.
- `docs/DATA_DICTIONARY.md`: variable definitions for all 85 columns.
- `docs/PROCESSING.md`: preprocessing steps and derived features.
- `docs/CODING_SCHEME.md`: category coding scheme for `new_category`.
- `docs/DATA_PROVENANCE.md`: data sources and context alignment notes.
- `docs/ENVIRONMENT.md`: Python and library versions.
- `docs/PROMPTS.md`: prompt templates and persona instructions used in simulations.
- `data/README.md`: raw vs processed file guide.
- `docs/DATA_AVAILABILITY.md`: template statement for submissions.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate

# Stage 2 sentiment analysis needs these NLTK resources
python -m nltk.downloader vader_lexicon stopwords punkt
```

Additional dependency: `sentence-transformers` (used in `analyse_stability_check.py`; caches model weights locally on first run).

## Reproduction Pipeline

The scripts are intentionally modular so each stage can be rerun independently. The canonical order mirrors the paper:

1. **Preprocessing** – construct the processed dataset used everywhere.
   ```bash
   python src/preprocess_main_dataset.py
   ```
2. **Stage 1** – exploratory data analysis and integrity checks.
   ```bash
   python src/analyse_stage1.py
   ```
3. **Stage 2** – multidimensional agreement analysis, PCA, sentiment diagnostics.
   ```bash
   python src/analyse_stage2.py
   ```
4. **Stage 3** – proposal-level comparisons, case extraction, feature & environmental impact, persona deep dive.
   ```bash
   python src/analyse_stage3.1.py
   python src/analyse_stage3.2.py
   python src/analyse_stage3.3.py
   python src/analyse_stage3.4.py
   python src/analyse_stage3.5.py
   ```
5. **Stage 4** – hypothesis testing (H1–H6) and predictive modeling.
   ```bash
   python src/analyse_stage4.1_H1-H3.py
   python src/analyse_stage4.1_H4-H6.py
   python src/analyse_stage4.2&4.3.py
   ```
6. **Supplementary analyses** – algorithmic committee synthesis, divergence drivers, and stability check.
   ```bash
   python src/analyse_committee_decision.py
   python src/analyse_divergence_drivers.py
   python src/analyse_stability_check.py
   ```

Optionally, build an orchestration script (e.g., `scripts/run_all.sh`) chaining the commands above for one-click reproduction.
