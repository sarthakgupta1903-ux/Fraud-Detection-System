# Transaction fraud screening
[🚀 Launch Live Application](https://dkn429eqicfdrvfre44izd.streamlit.app/)
A Streamlit demo for comparing fraud detection against the workload created by false alarms. On 4,997 test transactions, lowering the flagging threshold from 0.50 to 0.28 caught 15 more frauds and flagged 343 more genuine transactions. Whether that trade is worthwhile depends on the cost of each error.

## Try the demo

Use Python 3.13 and a trusted copy of the supplied Joblib pipeline. Loading an untrusted serialized model can execute code. The model was saved with scikit-learn 1.6.1. Keep that version when serving it.

From the repository root in Windows PowerShell run

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

1. Submit the default single transaction. Expect approximately 2.85/100 and APPROVE.
2. In Bulk Prediction, download and upload the synthetic sample. Expect 9 approvals, 1 review and 3 blocks. Filter to BLOCK and verify the export contains T07, T08 and T09. The invalid sample should fail at CSV row 3.
3. In Model Performance, increase the false-positive cost from $5 to $20 while keeping a missed fraud at $200. The preferred binary cutoff switches to 0.50. This comparison leaves the scoring policy unchanged.

Use synthetic examples only. Decisions are illustrative. The app has no payment integration.

## Model and validation

The educational transaction file contained 20,060 rows. Removing 60 exact duplicates and 14 invalid records left 19,986 transactions, including 331 frauds (1.66%). The origin, collection method and redistribution terms of the training file remain unconfirmed. The file is omitted. The two demonstration CSVs are synthetic.

A stratified random split with seed 42 reserved 25% for testing. The pipeline fits median imputation and scaling for 14 numeric inputs and one-hot encodes three categorical inputs into 14 indicators. The forest receives 28 columns. The notebook demonstrates how oversampling before splitting inflates scores. That demonstration is excluded from deployment.

Five-fold stratified cross-validation compared balanced logistic regression, random forest and gradient boosting using average precision. The selected 200-tree forest uses balanced subsampling, depth 14 and minimum leaf size 20. Grid search achieved mean CV average precision of 0.502. Test average precision was 0.494 and ROC-AUC was 0.899. The JSON key PR_AUC stores scikit-learn average precision. The threshold search used out-of-fold training scores from the selected configuration.

| Binary cutoff | Fraud caught | Fraud missed | Genuine flagged | Genuine cleared | Precision | Recall | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 46 | 37 | 154 | 4,760 | 23.00% | 55.42% | $8,170 |
| 0.28 | 61 | 22 | 497 | 4,417 | 10.93% | 73.49% | $6,885 |

At $200 per missed fraud and $5 per false alarm, the estimated difference is $1,285 (15.73%). The lower threshold wins when 15 times the missed-fraud cost exceeds 343 times the false-alarm cost. These are simulated costs. No realized savings were measured.

## Three-way policy

| Score on 0–100 scale | Action | Transactions | Fraud | Genuine |
|---|---|---:|---:|---:|
| Below 28 | Approve | 4,439 | 22 | 4,417 |
| 28 to below 60 | Review | 449 | 16 | 433 |
| 60 and above | Block | 109 | 45 | 64 |

Decisions use unrounded scores. The 60-point cutoff is a manual assumption. With 64 genuine cases among 109 proposed blocks, test secondary verification before considering automatic blocking. Review staffing, recovery rates and customer impact need their own evaluation. The binary cost estimate cannot establish savings for this policy.

## Input guide

See [the sample](sample_data/fraud_batch_test.csv) for exact headers. One row represents one transaction. txn_id is optional and excluded from scoring.

| Fields | Format |
|---|---|
| hour, day_of_week | Integers 0–23 and 0–6 using the training convention |
| amount_usd, avg_amount_30d | Positive USD values. Their quotient gives amount_ratio |
| merchant_category | Gaming, Travel, Utilities, Restaurants, Groceries, Electronics, Luxury or Digital Goods |
| payment_method, device_type | Card, Bank Transfer or Wallet Balance. Mobile, Desktop or Tablet |
| account_age_days, txns_last_24h, failed_logins_24h | Nonnegative counts |
| distance_from_home_km, ip_risk_score | Nonnegative distance and a score from 0 to 100 |
| is_new_device, is_international, country_mismatch, is_first_time_merchant | 0 or 1 |

Include all 16 input columns. Account age, distance and IP risk may have blank values. The fitted pipeline imputes those from training medians. The first invalid record stops the batch. The preview displays up to 500 filtered results. CSV export includes all filtered rows.

## Reproduce and deploy

The app needs app.py, src/, model/, sample_data/ and requirements.txt. To run the notebook, install requirements-training.txt in the same environment and place an authorized copy of transactions_project.csv under notebooks/. Run notebooks/fraud_detection_portfolio.ipynb from the repository root or notebooks directory. Back up model/ first. Execution replaces both the fitted pipeline and evaluation JSON. Restart Streamlit and rerun the tests after retraining. The full holdout check skips when the original file is absent.

For hosting, use app.py as the entry point, Python 3.13 and the runtime requirements. Start with a private test deployment. Verify permission to distribute the model, notebook and results before sharing publicly. Repeat the three demo checks on the hosted build.

## Limitations

Scores have no demonstrated probability calibration. Impurity importance describes global tree splits and cannot explain individual decisions. The test split was inspected during model comparisons. A fresh time-based evaluation and checks for repeat customers would strengthen generalization claims. No transaction timestamp or customer identifier is available in this file for those checks.
