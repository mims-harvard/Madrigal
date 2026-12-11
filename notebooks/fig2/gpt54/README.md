# GPT-5.4 subset predictions

GPT-5.4 was queried once for each (drug, drug, outcome) sample in an outcome-stratified subset of the 12 test sets of the main benchmark:
- DrugBank and TWOSIDES;
- split-by-drugs (targets), split-by-drugs (ATC), split-by-drugs (random) with its three partitions, and split-by-drug pairs.

Each test set contributes 5,000 positive samples and the two negatives the split prescribes for each, 15,000 samples per test set and 180,000 in total. The queries ran on 2026-08-12. The released files give the GPT-5.4 rows of Supplementary Table "Madrigal compared with GPT-5.4" (Supplementary Note "Details on GPT-5.4 inference").

## Files

The predictions and the metrics are in the Harvard Dataverse dataset doi:10.7910/DVN/ZFTW3J, folder `llm_benchmark/gpt54/`. The two scripts are in the GitHub repository, folder `notebooks/fig2/gpt54/`.

- `gpt54_subset_predictions.tsv.gz`: one row per sample, tab-separated.
- `gpt54_subset_metrics.csv`: AUPRC, AUROC, Fmax and counts for each test set.
- `score_gpt54_subset.py`: recomputes the scores and the metrics from the predictions and checks them against the supplementary table.
- `request_gpt54.py`: the prompt, the request parameters and the scoring rule. It reads the prompt fields from the predictions file. Credentials come from `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`.

## Columns of `gpt54_subset_predictions.tsv.gz`

| Column | Content |
|---|---|
| `dataset`, `split` | DrugBank or TWOSIDES; split folder name |
| `partition` | empty for the split folder itself; 1 or 2 for the additional partitions of split-by-drugs (random) |
| `test_csv`, `test_csv_row` | file of the test set in the Madrigal data release (Harvard Dataverse, doi:10.7910/DVN/ZFTW3J) and the 0-based data row of the group's positive sample |
| `group`, `member` | sampled positive (0 to 4,999) and position within its group of three (0 to 2) |
| `head`, `tail` | Madrigal drug indices |
| `drug_a`, `drug_b` | drug names sent in the prompt, from the DrugBank and TWOSIDES interaction tables. For 11 of the 3,736 drugs they differ from `node_name` in `processed_data/drug_features/drug_metadata_ddi.pkl`, which holds a development code or another form of the name, for example Sotorasib (AMG-510) |
| `smiles_a`, `smiles_b` | SMILES sent in the prompt; equal to `canonical_smiles` in `drug_metadata_ddi.pkl` |
| `outcome_index`, `outcome` | outcome label index and the outcome text sent in the prompt |
| `label` | 1 positive, 0 negative |
| `answer` | the model's reply (`Yes` or `No`) |
| `logprob` | log-probability of the answer token |
| `p_yes` | score: exp(`logprob`) if the answer is Yes, 1 − exp(`logprob`) if it is No |

The negatives of a group come from the negative columns of `test_csv_row`:
- `neg_tail_1` and `neg_tail_2` for split-by-drugs;
- `neg_tail` and `neg_head` for split-by-drug pairs.

## Request

Azure OpenAI Chat Completions, deployment `gpt-5.4`, API version 2025-04-01-preview. Each request carried:
- a system message and a user message (in `request_gpt54.py` and the Supplementary Note);
- temperature 0;
- at most 16 output tokens;
- log-probabilities with the five most likely alternatives.

No reasoning effort was sent, so the model default applied. No tools were sent.

## Reproduce the table

```
python score_gpt54_subset.py gpt54_subset_predictions.tsv.gz --out gpt54_subset_metrics.csv
```
Metrics are computed per outcome (outcomes with at least one positive and one negative) and averaged over outcomes without weighting. For split-by-drugs (random), the table gives the mean ± sample standard deviation over the three partitions. Requires numpy, pandas and scikit-learn.
