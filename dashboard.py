"""Streamlit operations dashboard for model lifecycle governance."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.mlops.data import NUMERIC, generate_data
from src.mlops.monitoring import drift_report
from src.mlops.train import train

ROOT=Path(__file__).resolve().parent; ART=ROOT/"artifacts"
st.set_page_config(page_title="MLOps Governance Console",page_icon="🧭",layout="wide")
st.markdown("""
<style>
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#f5f7fb!important;color:#17243a!important}
.block-container{max-width:1400px;padding-top:1.5rem}
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3,
[data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] p,label,
[data-testid="stMetricLabel"],[data-testid="stMetricValue"],[data-testid="stMetricDelta"],
[data-baseweb="tab"],button[role="tab"]{color:#17243a!important}
[data-testid="stMetric"]{background:#ffffff!important;border:1px solid #e3eaf1;border-radius:14px;padding:14px}
[data-testid="stMetricLabel"]{color:#53647a!important}
[data-testid="stMetricValue"]{color:#17243a!important}
[data-baseweb="tab"],button[role="tab"]{color:#33465f!important}
button[role="tab"][aria-selected="true"]{color:#315b91!important}
[data-testid="stDataFrame"],[data-testid="stPlotlyChart"]{background:#ffffff!important}
.hero{padding:2rem;border-radius:20px;color:#ffffff;background:linear-gradient(115deg,#14243d,#245b70);margin-bottom:1rem}
.hero h1{color:#ffffff!important;font-size:2.6rem}
.hero p,.hero div{color:#e0ebf5!important}
</style>
""",unsafe_allow_html=True)
summary_path=ART/"run_summary.json"
required_artifacts = [summary_path, ART/"model.joblib", ART/"model_metadata.json", ART/"test_predictions.csv"]
if not all(path.exists() for path in required_artifacts):
    with st.spinner("Training the reproducible synthetic demonstration model. The first start may take a minute..."):
        train(rows=12000, seed=42)
summary=json.loads(summary_path.read_text()); decision=summary["governance"]
meta=json.loads((ART/"model_metadata.json").read_text())
pred=pd.read_csv(ART/"test_predictions.csv")
st.markdown("<section class='hero'><div>PRODUCTION AI ENGINEERING · MODEL LIFECYCLE GOVERNANCE</div><h1>Enterprise MLOps<br>Governance Console</h1><p>Experiment tracking, validation gates, model artefacts, inference readiness and data-drift screening in one reproducible workspace.</p></section>",unsafe_allow_html=True)
cols=st.columns(4); cols[0].metric("Validation ROC-AUC",f"{meta['validation_metrics']['roc_auc']:.3f}"); cols[1].metric("Validation PR-AUC",f"{meta['validation_metrics']['pr_auc']:.3f}"); cols[2].metric("Test Brier score",f"{meta['test_metrics']['brier_score']:.3f}"); cols[3].metric("Governance decision",decision["decision"])
st.warning("Synthetic data only. Governance approval in this demonstration means only that configured technical gates passed. It is not institutional, regulatory or human approval for consequential deployment.")
t1,t2,t3,t4=st.tabs(["Lifecycle","Validation gates","Drift monitoring","Artefacts & methodology"])
with t1:
    st.markdown("### Model lifecycle")
    st.write("Data contract → chronological split → training → MLflow tracking → validation gates → versioned artefact → FastAPI serving → monitoring.")
    st.json({"MLflow run ID":summary.get("mlflow_run_id","Local tracking mode"),"Training rows":summary["train_rows"],"Validation rows":summary["validation_rows"],"Test rows":summary["test_rows"],"Model artefact":summary["model_path"]})
    histogram=px.histogram(pred,x="probability",nbins=30,title="Holdout predicted-risk distribution",template="plotly_white")
    histogram.update_layout(paper_bgcolor="#ffffff",plot_bgcolor="#ffffff",font=dict(color="#17243a"))
    st.plotly_chart(histogram,use_container_width=True)
with t2:
    st.markdown("### Validation policy")
    st.caption("Candidate acceptance is evaluated on the validation partition only. The final test partition is reported separately and does not determine promotion.")
    policy=json.loads((ROOT/"configs"/"model_policy.json").read_text(encoding="utf-8"))
    validation_metrics=meta["validation_metrics"]
    gate_rows=[
        {"Validation gate":"ROC-AUC","Observed":f"{validation_metrics['roc_auc']:.3f}","Acceptance criterion":f">= {policy['minimum_validation_roc_auc']:.2f}","Result":"PASS" if decision["checks"]["roc_auc"] else "FAIL","passed":decision["checks"]["roc_auc"]},
        {"Validation gate":"PR-AUC (average precision)","Observed":f"{validation_metrics['pr_auc']:.3f}","Acceptance criterion":f">= {policy['minimum_validation_pr_auc']:.2f}","Result":"PASS" if decision["checks"]["pr_auc"] else "FAIL","passed":decision["checks"]["pr_auc"]},
        {"Validation gate":"Brier score","Observed":f"{validation_metrics['brier_score']:.3f}","Acceptance criterion":f"<= {policy['maximum_validation_brier_score']:.2f}","Result":"PASS" if decision["checks"]["brier_score"] else "FAIL","passed":decision["checks"]["brier_score"]},
    ]
    gate_frame=pd.DataFrame(gate_rows)
    gate_metrics=st.columns(3)
    gate_metrics[0].metric("ROC-AUC",f"{validation_metrics['roc_auc']:.3f}",f"Minimum {policy['minimum_validation_roc_auc']:.2f}")
    gate_metrics[1].metric("PR-AUC",f"{validation_metrics['pr_auc']:.3f}",f"Minimum {policy['minimum_validation_pr_auc']:.2f}")
    gate_metrics[2].metric("Brier score",f"{validation_metrics['brier_score']:.3f}",f"Maximum {policy['maximum_validation_brier_score']:.2f}")
    st.dataframe(gate_frame.drop(columns=["passed"]),use_container_width=True,hide_index=True)
    if decision["approved"]:
        st.success("Candidate passed all configured technical validation gates.")
    else:
        st.error("Candidate did not pass all configured technical validation gates. Promotion is blocked.")
    st.caption(f"Policy version {policy['policy_version']} · All-gates-required: {policy['promotion_requires_all_gates']}")
    with st.expander("View complete governance decision record"):
        st.json(decision)
with t3:
    base=generate_data(max(12000,meta["rows"]),seed=meta["seed"])
    current=base.copy(); current["monthly_charges"]=(current["monthly_charges"]*1.25).clip(15,220)
    report=drift_report(base,current,NUMERIC)
    st.caption("Illustrative drift simulation: monthly charges are shifted by 25%. PSI is a screening signal, not proof of model degradation.")
    st.dataframe(report.round(4),use_container_width=True,hide_index=True)
    st.plotly_chart(px.bar(report,x="feature",y="psi",color="screening_band",title="Population Stability Index by feature"),use_container_width=True)
with t4:
    st.markdown("### Methodological safeguards")
    st.markdown("- Temporal holdout: training precedes validation and test.\n- Preprocessing is fitted within the model pipeline.\n- Validation gates are evaluated before a candidate is marked approved.\n- Test metrics are reported separately and are not used for model selection.\n- PSI indicates distribution shift; it does not establish concept drift or performance decline.")
    st.download_button("Download run summary",json.dumps(summary,indent=2),"run_summary.json","application/json")
    st.download_button("Download holdout predictions",pred.to_csv(index=False),"test_predictions.csv","text/csv")
