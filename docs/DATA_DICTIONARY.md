# Data Dictionary

All columns below are from `data/processed/analysis_dataset_processed.parquet`. Some fields are retained for context but not used in the main analyses described in the paper.

| Column | Description |
| --- | --- |
| `proposal_id` | Unique NounsDAO proposal identifier. |
| `persona` | Evaluator persona label used in the prompt. |
| `model` | LLM backend identifier used for the run. |
| `temperature` | Sampling temperature used for the run. |
| `top_p` | Top-p nucleus sampling parameter. |
| `include_entity_context` | Prompt-assembly flag; see raw JSONL for exact behavior. |
| `task_id` | Unique simulation run identifier. |
| `vote` | Evaluator categorical vote (For/Against/Abstain). |
| `reason` | Evaluator free-text justification. |
| `proposer` | Proposal author address from on-chain metadata. |
| `proposer_ens` | ENS name for proposer if available. |
| `is_kol_proposer` | Metadata flag from simulation inputs (definition in raw JSONL). |
| `state` | On-chain proposal state at close (raw). |
| `real_outcome` | Mapped historical outcome (Passed/Failed). |
| `desc_length` | Character length of the proposal description. |
| `new_category` | Manually assigned proposal category used in analysis. |
| `for_votes` | For votes (raw). |
| `against_votes` | Against votes (raw). |
| `abstain_votes` | Abstain votes (raw). |
| `total_votes` | Total votes counted (raw). |
| `quorum_votes` | Quorum threshold (raw). |
| `unique_voters_count` | Number of unique voters. |
| `participation_rate` | Participation rate at close. |
| `total_supply` | Total Noun supply at close. |
| `start_block` | Proposal start block. |
| `end_block` | Proposal end block. |
| `canceled` | Boolean flag for canceled proposals. |
| `vetoed` | Boolean flag for vetoed proposals. |
| `executed` | Boolean flag for executed proposals. |
| `tx_count` | Number of transactions in the proposal execution. |
| `unique_targets` | Count of unique target contracts in proposal transactions. |
| `unique_signatures` | Count of unique function signatures in proposal transactions. |
| `has_eth_transfer` | Indicator for ETH transfer in proposal transactions. |
| `has_weth_interaction` | Indicator for WETH interaction in proposal transactions. |
| `has_approve` | Indicator for ERC20 approve call in proposal transactions. |
| `has_create_stream` | Indicator for stream creation in proposal transactions. |
| `total_value_eth` | Requested ETH amount for the proposal (as parsed). |
| `avg_auction_price_eth` | Average Noun auction price (ETH) around proposal time. |
| `avg_auction_price_usdc` | Average Noun auction price (USDC) around proposal time. |
| `td_current_block` | Block number used for time-aligned treasury snapshot. |
| `td_current_timestamp` | Timestamp for the time-aligned snapshot. |
| `td_current_date` | Date for the time-aligned snapshot. |
| `td_current_eth_balance` | Treasury ETH balance at the snapshot. |
| `td_current_steth_balance` | Treasury stETH balance at the snapshot. |
| `td_current_reth_balance` | Treasury rETH balance at the snapshot. |
| `td_current_wsteth_balance` | Treasury wstETH balance at the snapshot. |
| `td_current_usdc_balance` | Treasury USDC balance at the snapshot. |
| `td_current_eth_usdc_price` | ETH/USDC price at the snapshot. |
| `td_current_usdc_in_eth` | USDC balance converted to ETH at the snapshot. |
| `td_current_total_eth_value` | Total treasury value in ETH at the snapshot. |
| `td_current_total_usdc_value` | Total treasury value in USDC at the snapshot. |
| `td_change90d_from_block` | 90-day window start block for change metrics. |
| `td_change90d_to_block` | 90-day window end block for change metrics. |
| `td_change90d_block_difference` | Block count between 90-day window start and end. |
| `td_change90d_from_eth_usdc_price` | ETH/USDC price at 90-day window start. |
| `td_change90d_to_eth_usdc_price` | ETH/USDC price at 90-day window end. |
| `td_change90d_eth_usdc_price_change` | Absolute ETH/USDC price change over 90 days. |
| `td_change90d_eth_usdc_price_change_pct` | Percent ETH/USDC price change over 90 days. |
| `td_change90d_eth_balance_change` | Absolute treasury ETH balance change over 90 days. |
| `td_change90d_eth_balance_change_pct` | Percent treasury ETH balance change over 90 days. |
| `td_change90d_total_eth_value_change` | Absolute change in total treasury value (ETH) over 90 days. |
| `td_change90d_total_eth_value_change_pct` | Percent change in total treasury value (ETH) over 90 days. |
| `td_change90d_total_usdc_value_change` | Absolute change in total treasury value (USDC) over 90 days. |
| `td_change90d_total_usdc_value_change_pct` | Percent change in total treasury value (USDC) over 90 days. |
| `td_change1y_from_block` | 1-year window start block for change metrics. |
| `td_change1y_to_block` | 1-year window end block for change metrics. |
| `td_change1y_block_difference` | Block count between 1-year window start and end. |
| `td_change1y_from_eth_usdc_price` | ETH/USDC price at 1-year window start. |
| `td_change1y_to_eth_usdc_price` | ETH/USDC price at 1-year window end. |
| `td_change1y_eth_usdc_price_change` | Absolute ETH/USDC price change over 1 year. |
| `td_change1y_eth_usdc_price_change_pct` | Percent ETH/USDC price change over 1 year. |
| `td_change1y_eth_balance_change` | Absolute treasury ETH balance change over 1 year. |
| `td_change1y_eth_balance_change_pct` | Percent treasury ETH balance change over 1 year. |
| `td_change1y_total_eth_value_change` | Absolute change in total treasury value (ETH) over 1 year. |
| `td_change1y_total_eth_value_change_pct` | Percent change in total treasury value (ETH) over 1 year. |
| `td_change1y_total_usdc_value_change` | Absolute change in total treasury value (USDC) over 1 year. |
| `td_change1y_total_usdc_value_change_pct` | Percent change in total treasury value (USDC) over 1 year. |
| `score_alignment_ethos_mission` | LLM score (1-5) for alignment with ethos/mission. |
| `score_financial_viability_justification` | LLM score (1-5) for financial viability. |
| `score_community_impact_benefit` | LLM score (1-5) for community impact. |
| `score_innovation_experimentation_value` | LLM score (1-5) for innovation/experimentation. |
| `score_execution_feasibility_risk` | LLM score (1-5) for execution feasibility/risk. |
| `agreement_numeric` | Binary agreement between LLM vote and real outcome (1/0), NaN for abstain/invalid. |
| `avg_score` | Mean of the five LLM scores. |
| `eth_request_pct` | Requested ETH as % of treasury ETH balance at proposal time. |
