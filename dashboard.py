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
:root{--ink:#17243a;--muted:#64748b;--line:#e3eaf1;--blue:#315b91;--teal:#16877f;--canvas:#f3f6fa}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--canvas)!important;color:var(--ink)!important}
.block-container{max-width:1480px;padding-top:1.35rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3,[data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] p,label,[data-testid="stMetricLabel"],[data-testid="stMetricValue"],[data-baseweb="tab"],button[role="tab"]{color:var(--ink)!important}
.hero{padding:2.1rem 2.3rem;border-radius:22px;color:#fff;background:linear-gradient(118deg,#14243d 0%,#23456b 58%,#147b78 100%);margin-bottom:1.15rem;box-shadow:0 14px 34px rgba(25,48,78,.12);position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;width:260px;height:260px;right:-85px;top:-155px;border:1px solid rgba(255,255,255,.18);border-radius:50%;box-shadow:0 0 0 30px rgba(255,255,255,.04),0 0 0 65px rgba(255,255,255,.025)}
.hero .eyebrow{font-size:.72rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:#cfe5f1}.hero h1{color:#fff!important;font-size:clamp(2rem,4vw,3rem);line-height:1.08;letter-spacing:-.04em;margin:.65rem 0}
.hero p,.hero div{color:#e1edf5!important}
.section-kicker{font-size:.69rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--teal);margin:.3rem 0 .2rem}
.section-title{font-size:1.4rem;font-weight:760;letter-spacing:-.025em;color:var(--ink);margin:0}
.section-copy{color:var(--muted);font-size:.9rem;margin:.2rem 0 1rem}
[data-testid="stMetric"]{background:#fff!important;border:1px solid var(--line);border-radius:15px;padding:15px 17px;box-shadow:0 4px 14px rgba(25,48,78,.035)}
[data-testid="stMetricLabel"]{color:var(--muted)!important}[data-testid="stMetricValue"]{color:var(--ink)!important;font-weight:760}
[data-testid="stDataFrame"],[data-testid="stPlotlyChart"]{background:#fff;border:1px solid var(--line);border-radius:14px;padding:8px}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid var(--line)}
[data-testid="stTabs"] button[role="tab"]{padding:.72rem .9rem;font-weight:650;color:#41536a!important}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--blue)!important}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:650}
div[data-testid="stExpander"]{background:#fff;border:1px solid var(--line);border-radius:12px}
.lifecycle{display:flex;gap:8px;flex-wrap:wrap;margin:.8rem 0 1.2rem}
.lifecycle span{flex:1;min-width:115px;text-align:center;background:#fff;border:1px solid var(--line);border-radius:10px;padding:11px 8px;color:#31506b;font-size:.78rem;font-weight:700}
.footer{border-top:1px solid var(--line);margin-top:2rem;padding-top:1rem;color:#718096;font-size:.78rem}

@media(max-width:900px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:1.55rem}}
@media(max-width:600px){.block-container{padding-top:.8rem}.hero h1{font-size:1.9rem}.section-title{font-size:1.2rem}[data-testid="stMetric"]{padding:11px}}
[data-testid="stMetric"],[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{transition:box-shadow .18s ease,border-color .18s ease}
[data-testid="stMetric"]:hover,[data-testid="stPlotlyChart"]:hover{box-shadow:0 10px 26px rgba(20,36,61,.08);border-color:#cbd8e6}
.stButton>button,.stDownloadButton>button{min-height:2.55rem;transition:all .16s ease}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 7px 18px rgba(20,36,61,.13)}
button:focus-visible,input:focus-visible{outline:3px solid rgba(22,135,127,.35)!important;outline-offset:2px}
</style>
""",unsafe_allow_html=True)
def style_chart(fig,height=360):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=12,r=12,t=54,b=12),
        paper_bgcolor="rgba(255,255,255,0)",plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Arial, sans-serif",color="#53647a",size=12),
        title=dict(font=dict(size=14,color="#1d2c43"),x=.02,xanchor="left"))
    fig.update_xaxes(showgrid=False,linecolor="#e6ebf2")
    fig.update_yaxes(gridcolor="#edf1f6",zeroline=False)
    return fig

summary_path=ART/"run_summary.json"
required_artifacts = [summary_path, ART/"model.joblib", ART/"model_metadata.json", ART/"test_predictions.csv"]
if not all(path.exists() for path in required_artifacts):
    with st.spinner("Training the reproducible synthetic demonstration model. The first start may take a minute..."):
        train(rows=12000, seed=42)
summary=json.loads(summary_path.read_text()); decision=summary["governance"]
meta=json.loads((ART/"model_metadata.json").read_text())
pred=pd.read_csv(ART/"test_predictions.csv")
st.markdown("""<section class="hero"><div class="eyebrow">PRODUCTION AI ENGINEERING · MODEL LIFECYCLE GOVERNANCE</div><h1>Enterprise MLOps<br>Governance Console</h1><p>Experiment tracking, validation gates, model artefacts, inference readiness and data-drift screening in one reproducible workspace.</p></section>""",unsafe_allow_html=True)
st.markdown('<div class="section-kicker">PORTFOLIO SNAPSHOT</div><div class="section-title">Model governance at a glance</div><div class="section-copy">Synthetic retention-risk model · Temporal validation · Technical promotion policy</div>',unsafe_allow_html=True)
cols=st.columns(4); cols[0].metric("Validation ROC-AUC",f"{meta['validation_metrics']['roc_auc']:.3f}"); cols[1].metric("Validation PR-AUC",f"{meta['validation_metrics']['pr_auc']:.3f}"); cols[2].metric("Test Brier score",f"{meta['test_metrics']['brier_score']:.3f}"); cols[3].metric("Governance decision",decision["decision"])
st.warning("Synthetic data only. Governance approval in this demonstration means only that configured technical gates passed. It is not institutional, regulatory or human approval for consequential deployment.")
t1,t2,t3,t4=st.tabs(["Lifecycle","Validation gates","Drift monitoring","Artefacts & methodology"])
with t1:
    st.markdown('<div class="section-kicker">01 / OPERATE</div><div class="section-title">Model lifecycle</div><div class="section-copy">Follow the candidate from data validation through training, governance review, artefact creation and inference.</div>',unsafe_allow_html=True)
    st.markdown("<div class='lifecycle'><span>01 · Data contract</span><span>02 · Train</span><span>03 · Validate</span><span>04 · Govern</span><span>05 · Serve</span><span>06 · Monitor</span></div>",unsafe_allow_html=True)
    life=st.columns(3)
    life[0].metric("Training records",f"{summary['train_rows']:,}")
    life[1].metric("Validation records",f"{summary['validation_rows']:,}")
    life[2].metric("Test records",f"{summary['test_rows']:,}")
    with st.expander("Run metadata and model artefact details"):
        st.json({"MLflow run ID":summary.get("mlflow_run_id","Local tracking mode"),"Model artefact":summary["model_path"]})
    histogram=px.histogram(pred,x="probability",nbins=30,title="Holdout predicted-risk distribution",template="plotly_white")
    histogram.update_layout(paper_bgcolor="#ffffff",plot_bgcolor="#ffffff",font=dict(color="#17243a"))
    st.plotly_chart(style_chart(histogram,360),use_container_width=True)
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
    st.plotly_chart(style_chart(px.bar(report,x="feature",y="psi",color="screening_band",title="Population Stability Index by feature",color_discrete_sequence=["#16877f","#d69e36","#c44e52"]),380),use_container_width=True)
with t4:
    st.markdown("### Methodological safeguards")
    st.markdown("- Temporal holdout: training precedes validation and test.\n- Preprocessing is fitted within the model pipeline.\n- Validation gates are evaluated before a candidate is marked approved.\n- Test metrics are reported separately and are not used for model selection.\n- PSI indicates distribution shift; it does not establish concept drift or performance decline.")
    st.download_button("Download run summary",json.dumps(summary,indent=2),"run_summary.json","application/json")
    st.download_button("Download holdout predictions",pred.to_csv(index=False),"test_predictions.csv","text/csv")

st.markdown("<div class='footer'><strong>Enterprise MLOps Governance Console</strong> · Portfolio demonstration v1.1.0<br>Synthetic data only · Technical gates are not production deployment approval</div>",unsafe_allow_html=True)
