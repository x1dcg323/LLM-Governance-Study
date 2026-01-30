# Data Provenance and Context Alignment

## Sources
The proposal corpus and governance outcomes are derived from NounsDAO on-chain records and publicly available APIs. These sources provide proposal metadata, voting outcomes, and execution information.

## Proposal Metadata
Key proposal-level fields include:
- Proposal identifiers and descriptions
- Proposer address/ENS (when available)
- Voting statistics (for/against/abstain, quorum, participation)
- Start/end blocks and execution state
- Transaction summaries and execution characteristics

These fields are included in `data/raw/proposal_final_v1_newcategory.json` and merged into the analysis dataset.

## Treasury and Market Context
For each proposal, treasury and market context is aligned to the proposal’s `start_block` and includes:
- Treasury balances (ETH, stETH, rETH, wstETH, USDC)
- ETH/USDC price at the aligned block
- Average Noun auction price (ETH and USDC)
- Total treasury value (ETH and USDC)
- 90-day and 1-year change metrics for key treasury and price indicators

The aligned context fields are stored in `data/processed/analysis_dataset_processed.parquet` and documented in `docs/DATA_DICTIONARY.md`.

## Stability Experiments
Additional evaluation runs are provided in `data/raw/` for stability analysis, including cross-model, temperature sweep, and run-to-run repeatability experiments. These are used by `src/analyse_stability_check.py`.

## Prompting Materials
Prompt templates and persona instructions used in the simulations are documented in `docs/PROMPTS.md`.
