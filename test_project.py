"""Run with python -m unittest -v from the project root."""
import json
import unittest
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from src.prediction import (BASE_DIR, predict_transaction, predict_batch, model,
                            get_action, feature_columns, review_threshold, block_threshold)

sample = pd.read_csv(BASE_DIR / "sample_data/fraud_batch_test.csv")
metrics = json.loads((BASE_DIR / "model/evaluation_metrics.json").read_text())
raw = BASE_DIR / "notebooks/transactions_project.csv"


class FraudTests(unittest.TestCase):
    def test_sample(self):
        scored = predict_batch(sample)
        self.assertEqual(scored.action.value_counts().to_dict(), {"APPROVE":9,"REVIEW":1,"BLOCK":3})
        for i, record in enumerate(sample.to_dict("records")):
            self.assertEqual(predict_transaction(record), scored.loc[i, ["risk_score","action"]].to_dict())

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "row 3"):
            predict_batch(pd.read_csv(BASE_DIR / "sample_data/fraud_invalid_test.csv"))
        for invalid in (sample.iloc[:0], sample.drop(columns="hour"), sample.assign(avg_amount_30d=0), sample.assign(amount_usd=float("inf"))):
            with self.assertRaises(ValueError):
                predict_batch(invalid)

    def test_inputs(self):
        row = sample.iloc[0].to_dict()
        self.assertEqual(predict_transaction(row), predict_transaction(dict(row,merchant_category=" restaurants ")))
        self.assertEqual(len(predict_batch(sample.assign(ip_risk_score=None, distance_from_home_km=None,account_age_days=None))),13)

    def test_policy(self):
        self.assertEqual(review_threshold,metrics["threshold_analysis"]["optimized_threshold"])
        self.assertEqual(block_threshold,metrics.get("block_threshold",0.60))
        self.assertEqual([get_action(x) for x in [review_threshold-1e-8, review_threshold, block_threshold-1e-8, block_threshold]],["APPROVE","REVIEW","REVIEW","BLOCK"])
        self.assertEqual(list(model.classes_),[0,1])

    @unittest.skipUnless(raw.exists(), "Requires original training data")
    def test_holdout(self):
        data = pd.read_csv(raw).drop_duplicates()
        data = data[~((data.amount_usd<=0)|(data.account_age_days<0))].copy()
        for k in ["merchant_category","device_type","payment_method"]:
            data[k]=data[k].str.strip().str.title()
        data["amount_ratio"]=data.amount_usd/data.avg_amount_30d
        train,test = train_test_split(data,test_size=.25,random_state=42,stratify=data.fraud)
        num=model[0].transformers_[0][2]
        self.assertEqual(list(model[0].named_transformers_["num"][0].statistics_),list(train[num].median()))
        scores=model.predict_proba(test[feature_columns])[:,1]
        batch=predict_batch(test.drop(columns=["fraud","amount_ratio"]))
        self.assertEqual(batch.action.tolist(),[get_action(x) for x in scores])
        self.assertEqual(batch.risk_score.tolist(),[round(float(x)*100,2) for x in scores])
        saved=metrics["baseline_models"]["Tuned Random Forest"]
        self.assertEqual(round(average_precision_score(test.fraud,scores),3),saved["PR_AUC"])
        self.assertEqual(round(roc_auc_score(test.fraud,scores),3),saved["ROC_AUC"])
        a=metrics["threshold_analysis"]
        for key in ["default","optimized"]:
            r=a[key+"_results"]
            counts=confusion_matrix(test.fraud,scores>=a[key+"_threshold"]).ravel()
            self.assertEqual(list(counts),[r[k] for k in ["TN","FP","FN","TP"]])
            self.assertEqual(r["cost"],r["FN"]*a["cost_fn"]+r["FP"]*a["cost_fp"])
        for action,values in metrics["decision_summary"].items():
            flags=batch.action==action
            self.assertEqual(flags.sum(),values["transactions"])
            self.assertEqual(test.loc[flags,"fraud"].sum(),values["frauds"])
