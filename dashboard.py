"""Enterprise MLOps model governance command centre."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.mlops.data import NUMERIC,generate_data
from src.mlops.monitoring import drift_report
from src.mlops.train import train

ROOT=Path(__file__).resolve().parent
ART=ROOT/"artifacts"
st.set_page_config(page_title="MLOps Governance Console",page_icon="◈",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
:root{--ink:#18243a;--muted:#66758b;--line:#e3e8f0;--navy:#101b31;--violet:#6655a5;--cyan:#38a6b8;--canvas:#f3f5fa}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--canvas)!important;color:var(--ink)!important}
.block-container{max-width:1500px;padding:1.35rem 2rem 3rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]{color:var(--ink)}
[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3,[data-testid="stWidgetLabel"],[data-testid="stMetricLabel"],[data-testid="stMetricValue"],label{color:var(--ink)!important}
.hero{padding:2.15rem 2.35rem;border-radius:23px;background:linear-gradient(118deg,#111c32 0%,#29375d 58%,#514783 100%);color:#fff;position:relative;overflow:hidden;margin-bottom:1.35rem;box-shadow:0 16px 36px rgba(24,36,58,.13)}
.hero:after{content:"";position:absolute;width:280px;height:280px;right:-85px;top:-170px;border:1px solid rgba(255,255,255,.2);border-radius:50%;box-shadow:0 0 0 34px rgba(255,255,255,.045),0 0 0 72px rgba(255,255,255,.025)}
.hero .eyebrow{font-size:.7rem;letter-spacing:.16em;text-transform:uppercase;font-weight:800;color:#c9d4f2}
.hero h1{font-size:clamp(2.1rem,4vw,3.15rem);line-height:1.05;letter-spacing:-.045em;color:#fff!important;margin:.65rem 0}
.hero p{color:#e4e8f4!important;max-width:850px;line-height:1.65;margin:0}
.section-kicker{font-size:.68rem;letter-spacing:.15em;text-transform:uppercase;color:#6655a5;font-weight:850;margin:.3rem 0}
.section-title{font-size:1.42rem;letter-spacing:-.025em;font-weight:760;color:var(--ink);margin:0}
.section-copy{font-size:.9rem;color:var(--muted);margin:.2rem 0 1rem}
[data-testid="stMetric"]{background:#fff!important;border:1px solid var(--line);border-radius:15px;padding:15px 17px;box-shadow:0 4px 14px rgba(24,36,58,.035)}
[data-testid="stMetricLabel"]{color:var(--muted)!important}[data-testid="stMetricValue"]{font-weight:760;color:var(--ink)!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:#fff;border:1px solid var(--line);border-radius:14px;padding:8px}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:650;min-height:2.5rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.25rem .1rem}
.lifecycle{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;margin:1rem 0 1.3rem}
.lifecycle span{background:#fff;border:1px solid var(--line);border-radius:11px;padding:12px 8px;text-align:center;font-size:.76rem;font-weight:700;color:#405071}
.lifecycle b{display:block;color:#6655a5;font-size:.68rem;margin-bottom:4px}
.footer{border-top:1px solid var(--line);margin-top:2rem;padding-top:1rem;color:#748197;font-size:.78rem}
@media(max-width:900px){.block-container{padding:1rem}.hero{padding:1.6rem}.lifecycle{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:600px){.block-container{padding:.75rem}.hero h1{font-size:1.9rem}.section-title{font-size:1.2rem}.lifecycle{grid-template-columns:repeat(2,minmax(0,1fr))}[data-testid="stMetric"]{padding:10px}}
</style>
""",unsafe_allow_html=True)

def section(kicker,title,copy):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{copy}</div>',unsafe_allow_html=True)

def style_chart(fig,height=360):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=12,r=12,t=55,b=12),
        paper_bgcolor="rgba(255,255,255,0)",plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Arial, sans-serif",color="#56647a",size=12),
        title=dict(font=dict(size=14,color="#1c2940"),x=.02,xanchor="left"))
    fig.update_xaxes(showgrid=False,linecolor="#e5eaf1")
    fig.update_yaxes(gridcolor="#edf0f5",zeroline=False)
    return fig

summary_path=ART/"run_summary.json"
required=[summary_path,ART/"model.joblib",ART/"model_metadata.json",ART/"test_predictions.csv"]
if not all(path.exists() for path in required):
    with st.spinner("Training the reproducible synthetic demonstration model..."):
        train(rows=12000,seed=42)
summary=json.loads(summary_path.read_text())
decision=summary["governance"]
meta=json.loads((ART/"model_metadata.json").read_text())
pred=pd.read_csv(ART/"test_predictions.csv")

with st.sidebar:
    st.markdown("## ◈ MODEL GOVERNANCE")
    st.caption("Enterprise AI operations workspace")
    st.divider()
    page=st.radio("WORKSPACE",["Executive overview","Model lifecycle","Validation policy","Drift observability","Artefacts & methodology"],label_visibility="collapsed")
    st.divider()
    st.markdown("**MODEL STATUS**")
    st.markdown("🟢 Technical gates passed" if decision["approved"] else "🔴 Promotion blocked")
    st.caption(f"Policy version · {decision.get('policy_version','1.0')}")
    st.divider()
    st.markdown("[GitHub repository ↗](https://github.com/trevorsixey-svg/enterprise-mlops-model-governance)")

st.markdown("""<section class="hero"><div class="eyebrow">MODEL RISK · LIFECYCLE CONTROL · PRODUCTION READINESS</div><h1>Enterprise MLOps<br>Governance Console</h1><p>A model operations workspace for experiment reproducibility, validation gates, controlled promotion, inference readiness and feature-drift observability.</p></section>""",unsafe_allow_html=True)
st.warning("Synthetic data only. Governance approval means only that the configured technical gates passed. It is not institutional, regulatory or human approval for consequential deployment.")
if page=="Executive overview":
    section("Portfolio snapshot","Model governance at a glance","Synthetic retention-risk model · Temporal validation · Explicit technical promotion policy")
    cols=st.columns(4)
    cols[0].metric("Validation ROC-AUC",f"{meta['validation_metrics']['roc_auc']:.3f}")
    cols[1].metric("Validation PR-AUC",f"{meta['validation_metrics']['pr_auc']:.3f}")
    cols[2].metric("Test Brier score",f"{meta['test_metrics']['brier_score']:.3f}")
    cols[3].metric("Governance decision",decision["decision"])
    st.markdown("<div class='lifecycle'><span><b>01</b>DATA CONTRACT</span><span><b>02</b>TRAINING</span><span><b>03</b>VALIDATION</span><span><b>04</b>GOVERNANCE</span><span><b>05</b>REGISTRY</span><span><b>06</b>MONITORING</span></div>",unsafe_allow_html=True)
    a,b=st.columns([1.1,.9])
    hist=px.histogram(pred,x="probability",nbins=30,title="Holdout predicted-risk distribution",color_discrete_sequence=["#6655a5"])
    a.plotly_chart(style_chart(hist),use_container_width=True)
    b.metric("Training records",f"{summary['train_rows']:,}")
    b.metric("Validation records",f"{summary['validation_rows']:,}")
    b.metric("Test records",f"{summary['test_rows']:,}")
    with st.expander("Run metadata"):
        st.json({"MLflow run ID":summary.get("mlflow_run_id","Local tracking mode"),"Model artefact":summary["model_path"]})
elif page=="Model lifecycle":
    section("01 / Operate","Model lifecycle","Trace the candidate from the training data contract to technical approval and inference readiness.")
    st.markdown("<div class='lifecycle'><span><b>01</b>DATA CONTRACT</span><span><b>02</b>TRAINING</span><span><b>03</b>VALIDATION</span><span><b>04</b>GOVERNANCE</span><span><b>05</b>REGISTRY</span><span><b>06</b>MONITORING</span></div>",unsafe_allow_html=True)
    a,b,c=st.columns(3)
    a.metric("Training records",f"{summary['train_rows']:,}")
    b.metric("Validation records",f"{summary['validation_rows']:,}")
    c.metric("Test records",f"{summary['test_rows']:,}")
    with st.expander("Inspect model metadata and artefact details"):
        st.json(meta)
elif page=="Validation policy":
    section("02 / Govern","Validation acceptance policy","Promotion is based on validation metrics. The final temporal test partition is reported separately and does not determine promotion.")
    policy=json.loads((ROOT/"configs"/"model_policy.json").read_text(encoding="utf-8"))
    vm=meta["validation_metrics"]
    rows=[
      {"Gate":"ROC-AUC","Observed":f"{vm['roc_auc']:.3f}","Criterion":f">= {policy['minimum_validation_roc_auc']:.2f}","Result":"PASS" if decision["checks"]["roc_auc"] else "FAIL"},
      {"Gate":"PR-AUC","Observed":f"{vm['pr_auc']:.3f}","Criterion":f">= {policy['minimum_validation_pr_auc']:.2f}","Result":"PASS" if decision["checks"]["pr_auc"] else "FAIL"},
      {"Gate":"Brier score","Observed":f"{vm['brier_score']:.3f}","Criterion":f"<= {policy['maximum_validation_brier_score']:.2f}","Result":"PASS" if decision["checks"]["brier_score"] else "FAIL"}]
    k=st.columns(3)
    k[0].metric("ROC-AUC",f"{vm['roc_auc']:.3f}",f"Minimum {policy['minimum_validation_roc_auc']:.2f}")
    k[1].metric("PR-AUC",f"{vm['pr_auc']:.3f}",f"Minimum {policy['minimum_validation_pr_auc']:.2f}")
    k[2].metric("Brier score",f"{vm['brier_score']:.3f}",f"Maximum {policy['maximum_validation_brier_score']:.2f}")
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    if decision["approved"]: st.success("Candidate passed all configured technical validation gates.")
    else: st.error("Candidate did not pass all configured technical validation gates. Promotion is blocked.")
    with st.expander("Full governance decision record"): st.json(decision)
elif page=="Drift observability":
    section("03 / Observe","Feature drift monitoring","Inspect a controlled synthetic feature shift. PSI is a distribution-screening statistic, not proof of model performance degradation.")
    base=generate_data(max(12000,meta["rows"]),seed=meta["seed"])
    current=base.copy()
    current["monthly_charges"]=(current["monthly_charges"]*1.25).clip(15,220)
    report=drift_report(base,current,NUMERIC)
    a,b=st.columns(2)
    a.metric("Features screened",len(report))
    b.metric("Largest PSI",f"{report['psi'].max():.3f}")
    st.plotly_chart(style_chart(px.bar(report,x="feature",y="psi",color="screening_band",title="Population Stability Index by feature",color_discrete_sequence=["#38a6b8","#d6a64c","#c65b6a"]),400),use_container_width=True)
    st.dataframe(report.round(4),use_container_width=True,hide_index=True)
else:
    section("04 / Document","Artefacts and methodology","Review experiment safeguards and download reproducible model outputs.")
    st.markdown("- Temporal holdout: training precedes validation and test.\n- Preprocessing is fitted within the model pipeline.\n- Validation gates are evaluated before a candidate is marked approved.\n- Test metrics are reported separately and are not used for model selection.\n- PSI indicates distribution shift; it does not establish concept drift or performance decline.")
    st.download_button("Download run summary",json.dumps(summary,indent=2),"run_summary.json","application/json")
    st.download_button("Download holdout predictions",pred.to_csv(index=False),"test_predictions.csv","text/csv")
st.markdown("<div class='footer'><strong>Enterprise MLOps Governance Console</strong> · Portfolio demonstration v1.2.0<br>Synthetic data only · Technical gates are not production deployment approval</div>",unsafe_allow_html=True)
