"""Train, evaluate, track and govern a candidate model."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import joblib
try:
    import mlflow
except ImportError:  # Local fallback when optional experiment tracking is not installed.
    mlflow = None
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.mlops.data import CATEGORICAL, FEATURES, NUMERIC, TARGET, generate_data
from src.mlops.governance import evaluate_candidate
from src.mlops.split import temporal_split

ARTIFACTS=Path(os.getenv("MODEL_DIR","artifacts"))

def build_pipeline(seed: int = 42) -> Pipeline:
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    categorical=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))])
    prep=ColumnTransformer([("num",numeric,NUMERIC),("cat",categorical,CATEGORICAL)])
    return Pipeline([("preprocess",prep),("classifier",LogisticRegression(max_iter=2000,class_weight="balanced",random_state=seed))])

def train(rows: int = 12000, seed: int = 42) -> dict:
    data=generate_data(rows,seed)
    train_df,val_df,test_df=temporal_split(data)
    model=build_pipeline(seed)
    model.fit(train_df[FEATURES],train_df[TARGET])
    p_val=model.predict_proba(val_df[FEATURES])[:,1]
    metrics={"roc_auc":float(roc_auc_score(val_df[TARGET],p_val)),
             "pr_auc":float(average_precision_score(val_df[TARGET],p_val)),
             "brier_score":float(brier_score_loss(val_df[TARGET],p_val))}
    decision=evaluate_candidate(metrics)
    p_test=model.predict_proba(test_df[FEATURES])[:,1]
    test_metrics={"roc_auc":float(roc_auc_score(test_df[TARGET],p_test)),
                  "pr_auc":float(average_precision_score(test_df[TARGET],p_test)),
                  "brier_score":float(brier_score_loss(test_df[TARGET],p_test))}
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    model_path=ARTIFACTS/"model.joblib"
    joblib.dump(model,model_path)
    (ARTIFACTS/"governance_decision.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    (ARTIFACTS/"model_metadata.json").write_text(json.dumps({"features":FEATURES,"seed":seed,"rows":rows,"validation_metrics":metrics,"test_metrics":test_metrics,"approved":decision["approved"]},indent=2),encoding="utf-8")
    pd.DataFrame({"y_true":test_df[TARGET].to_numpy(),"probability":p_test}).to_csv(ARTIFACTS/"test_predictions.csv",index=False)
    tracking=os.getenv("MLFLOW_TRACKING_URI")
    metadata={"tracking_mode":"mlflow" if tracking else "local"}
    # Do not initialise an implicit local MLflow run on Streamlit Community Cloud.
    # The local dashboard uses the portable joblib artefact above. This avoids
    # MLflow's skops deserialisation/trust audit path for a model that does not
    # need to be uploaded to a tracking server.
    if tracking:
        if mlflow is None:
            raise RuntimeError("MLFLOW_TRACKING_URI is set but mlflow is not installed. Install requirements.txt.")
        mlflow.set_tracking_uri(tracking)
        mlflow.set_experiment("enterprise-mlops-retention-risk")
        with mlflow.start_run() as run:
            mlflow.log_params({"seed":seed,"rows":rows,"model":"LogisticRegression","split":"chronological"})
            mlflow.log_metrics({f"validation_{k}":v for k,v in metrics.items()})
            mlflow.log_metrics({f"test_{k}":v for k,v in test_metrics.items()})
            mlflow.log_metric("governance_approved",int(decision["approved"]))
            mlflow.log_artifact(str(ARTIFACTS/"governance_decision.json"))
            registered_name=os.getenv("MODEL_NAME","retention-risk-classifier")
            logged=mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                serialization_format="cloudpickle",
                registered_model_name=registered_name if decision["approved"] else None,
            )
            metadata.update({"mlflow_run_id":run.info.run_id,"mlflow_model_uri":logged.model_uri})
            if decision["approved"]:
                metadata["registry_name"]=registered_name
                metadata["registry_status"]="registered candidate; deployment approval remains a separate governance action"
    metadata.update({"validation_metrics":metrics,"test_metrics":test_metrics,"governance":decision,"model_path":str(model_path),"train_rows":len(train_df),"validation_rows":len(val_df),"test_rows":len(test_df)})
    (ARTIFACTS/"run_summary.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return metadata

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=int,default=12000); parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args(); print(json.dumps(train(args.rows,args.seed),indent=2))

if __name__=="__main__": main()
