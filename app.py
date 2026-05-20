"""
Customer Churn Predictor — Streamlit Dashboard
Real-time prediction, batch upload, model metrics, and evaluation charts.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Path fix for module imports ────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnShield · AI Churn Predictor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0f1117; }

.stApp { background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 100%); }

/* Header */
.hero-header {
    background: linear-gradient(135deg, #6366f1 0%, #22d3ee 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2.8rem; font-weight: 700; margin-bottom: 0.2rem;
}
.hero-sub { color: #64748b; font-size: 1rem; margin-bottom: 2rem; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1e2235 0%, #252b3b 100%);
    border: 1px solid #2d3748; border-radius: 12px;
    padding: 1.2rem 1.5rem; text-align: center;
}
.metric-value { font-size: 2rem; font-weight: 700; color: #6366f1; }
.metric-label { font-size: 0.8rem; color: #64748b; margin-top: 0.2rem; }

/* Risk badges */
.risk-low    { background:#065f46; color:#6ee7b7; border-radius:8px; padding:4px 12px; font-weight:600; }
.risk-medium { background:#78350f; color:#fcd34d; border-radius:8px; padding:4px 12px; font-weight:600; }
.risk-high   { background:#7f1d1d; color:#fca5a5; border-radius:8px; padding:4px 12px; font-weight:600; }
.risk-critical{ background:#4c0519; color:#f9a8d4; border-radius:8px; padding:4px 12px; font-weight:600; }

/* Result box */
.result-box {
    background: linear-gradient(135deg, #1e2235 0%, #1a2744 100%);
    border: 1px solid #6366f1; border-radius: 16px; padding: 1.5rem 2rem;
    margin-top: 1rem;
}
.prob-bar-bg { background:#1e293b; border-radius:8px; height:12px; margin-top:0.5rem; }
.prob-bar-fill {
    height:12px; border-radius:8px;
    background: linear-gradient(90deg, #6366f1, #22d3ee);
    transition: width 0.6s ease;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #131720 0%, #1a1f2e 100%);
    border-right: 1px solid #2d3748;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #22d3ee);
    color: white; border: none; border-radius: 10px;
    font-weight: 600; padding: 0.6rem 2rem;
    transition: transform 0.2s, box-shadow 0.2s;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.4);
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    background: #1e2235; border-radius: 8px 8px 0 0; color: #94a3b8;
    font-weight: 500; border: 1px solid #2d3748; border-bottom: none;
}
.stTabs [aria-selected="true"] { color: #6366f1 !important; border-top: 2px solid #6366f1 !important; }

/* Divider */
hr { border-color: #2d3748; }
</style>
""", unsafe_allow_html=True)


# ── Artifact Loading ───────────────────────────────────────────────────────────
ARTIFACT_DIR = Path("models/artifacts")
CHARTS_DIR   = Path("reports/charts")

@st.cache_resource(show_spinner="🔄 Loading model artifacts…")
def load_predictor():
    from src.model.predict import ChurnPredictor
    return ChurnPredictor(artifact_dir=ARTIFACT_DIR)


def load_metadata():
    meta_path = ARTIFACT_DIR / "training_metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    return {}


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ ChurnShield")
    st.markdown("*AI-Powered Retention Intelligence*")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🔮 Live Prediction", "📊 Model Dashboard", "📁 Batch Prediction"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    meta = load_metadata()
    if meta:
        m = meta.get("metrics", {})
        st.markdown("**Model Performance**")
        st.metric("ROC-AUC", f"{m.get('roc_auc', 0):.3f}", delta=None)
        st.metric("F1 Score", f"{m.get('f1_score', 0):.3f}", delta=None)
        st.caption(f"Model: {meta.get('best_model_name','N/A')}")

    st.markdown("---")
    st.caption("Built with Scikit-learn · XGBoost · MLflow")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Live Prediction
# ═══════════════════════════════════════════════════════════════════════════════
if "Live" in page:
    st.markdown('<p class="hero-header">🛡️ ChurnShield</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Real-time customer churn prediction powered by XGBoost & Random Forest ensemble</p>', unsafe_allow_html=True)

    model_ready = ARTIFACT_DIR.exists() and (ARTIFACT_DIR / "best_model.pkl").exists()

    if not model_ready:
        st.error("⚠️ No trained model found. Please run the pipeline first:")
        st.code("python pipeline.py --stage all", language="bash")
        st.stop()

    predictor = load_predictor()

    # ── Input Form ─────────────────────────────────────────────────────────────
    with st.form("prediction_form"):
        st.subheader("👤 Customer Profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics**")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        with col2:
            st.markdown("**Account Details**")
            tenure = st.slider("Tenure (months)", 1, 72, 12)
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        with col3:
            st.markdown("**Financials & Support**")
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
            total_charges = st.number_input("Total Charges ($)", min_value=18.0, value=float(monthly_charges * tenure))
            num_calls = st.slider("Support Calls", 0, 10, 1)

        st.markdown("**Services Subscribed**")
        s1, s2, s3, s4 = st.columns(4)
        phone    = s1.selectbox("Phone Service", ["Yes", "No"])
        internet = s2.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security = s3.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup   = s4.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        s5, s6, s7, s8 = st.columns(4)
        device   = s5.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech     = s6.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        tv       = s7.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies   = s8.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        multi    = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

        submitted = st.form_submit_button("🔮 Predict Churn Risk", use_container_width=True)

    # ── Result ─────────────────────────────────────────────────────────────────
    if submitted:
        customer = {
            "gender": gender, "senior_citizen": senior, "partner": partner,
            "dependents": dependents, "tenure": tenure, "phone_service": phone,
            "multiple_lines": multi, "internet_service": internet,
            "online_security": security, "online_backup": backup,
            "device_protection": device, "tech_support": tech,
            "streaming_tv": tv, "streaming_movies": movies,
            "contract": contract, "paperless_billing": paperless,
            "payment_method": payment, "monthly_charges": monthly_charges,
            "total_charges": total_charges, "num_support_calls": num_calls,
        }

        with st.spinner("Analysing customer profile…"):
            result = predictor.predict(customer)

        churn      = result["churn_label"]
        prob       = result["churn_prob"]
        risk       = result["risk_level"]
        reco       = result["recommendation"]

        risk_colors = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444", "Critical": "#ec4899"}
        color = risk_colors.get(risk, "#6366f1")

        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.markdown(f"### Prediction: **{'🔴 Will Churn' if churn=='Yes' else '🟢 Will Stay'}**")
            st.markdown(f"**Churn Probability:** {prob*100:.1f}%")
            bar_w = int(prob * 100)
            st.markdown(f"""
            <div class="prob-bar-bg">
              <div class="prob-bar-fill" style="width:{bar_w}%; background: linear-gradient(90deg, {color}, {color}aa);"></div>
            </div>""", unsafe_allow_html=True)
            st.markdown(f"\n**Risk Level:** `{risk}`")
            st.info(f"💡 {reco}")
            st.markdown('</div>', unsafe_allow_html=True)

        with col_b:
            st.markdown("#### Quick Metrics")
            st.metric("Churn Probability", f"{prob*100:.1f}%")
            st.metric("Risk Level", risk)
            st.metric("Model", result["model_used"])


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Model Dashboard
# ═══════════════════════════════════════════════════════════════════════════════
elif "Dashboard" in page:
    st.title("📊 Model Performance Dashboard")
    meta = load_metadata()

    if not meta:
        st.warning("Run the pipeline first: `python pipeline.py --stage all`")
        st.stop()

    m = meta.get("metrics", {})
    all_r = meta.get("all_results", {})

    # ── KPI Row ────────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [
        ("ROC-AUC", m.get("roc_auc", 0), "🎯"),
        ("F1 Score", m.get("f1_score", 0), "⚖️"),
        ("Precision", m.get("precision", 0), "🔍"),
        ("Recall", m.get("recall", 0), "📡"),
        ("Accuracy", m.get("accuracy", 0), "✅"),
    ]
    for col, (label, val, icon) in zip([k1,k2,k3,k4,k5], kpis):
        col.metric(f"{icon} {label}", f"{val:.3f}")

    st.divider()

    # ── Charts ─────────────────────────────────────────────────────────────────
    charts = {
        "Confusion Matrix": CHARTS_DIR / "confusion_matrix.png",
        "ROC Curve": CHARTS_DIR / "roc_curve.png",
        "Precision-Recall": CHARTS_DIR / "precision_recall_curve.png",
        "Feature Importance": CHARTS_DIR / "feature_importance.png",
    }

    tabs = st.tabs(list(charts.keys()))
    for tab, (label, path) in zip(tabs, charts.items()):
        with tab:
            if path.exists():
                st.image(str(path), use_column_width=True)
            else:
                st.info(f"Run evaluation stage to generate this chart: `python pipeline.py --stage evaluate`")

    st.divider()
    st.subheader("📋 Model Comparison")
    if all_r:
        rows = []
        for name, info in all_r.items():
            row = {"Model": name}
            row.update(info.get("metrics", {}))
            rows.append(row)
        df_compare = pd.DataFrame(rows).set_index("Model")
        st.dataframe(df_compare.style.highlight_max(axis=0, color="#1e3a2e"), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Batch Prediction
# ═══════════════════════════════════════════════════════════════════════════════
elif "Batch" in page:
    st.title("📁 Batch Prediction")
    st.markdown("Upload a CSV of customer records to get churn predictions for all at once.")

    model_ready = ARTIFACT_DIR.exists() and (ARTIFACT_DIR / "best_model.pkl").exists()
    if not model_ready:
        st.error("No trained model found. Run the pipeline first.")
        st.stop()

    predictor = load_predictor()

    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"Loaded {len(df)} records")
        st.dataframe(df.head(), use_container_width=True)

        if st.button("🚀 Run Batch Prediction", use_container_width=True):
            with st.spinner(f"Predicting {len(df)} customers…"):
                result = predictor.predict(df)
                preds = result.get("predictions", [])

            out_df = df.copy()
            out_df["churn_label"]   = [p["churn_label"] for p in preds]
            out_df["churn_prob"]    = [p["churn_prob"] for p in preds]
            out_df["risk_level"]    = [p["risk_level"] for p in preds]
            out_df["recommendation"]= [p["recommendation"] for p in preds]

            st.success("✅ Predictions complete!")

            # Summary
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Customers", len(out_df))
            c2.metric("Predicted Churners", (out_df["churn_label"]=="Yes").sum())
            c3.metric("Churn Rate", f"{(out_df['churn_label']=='Yes').mean():.1%}")

            st.dataframe(out_df, use_container_width=True)

            csv_bytes = out_df.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Download Results CSV",
                data=csv_bytes,
                file_name="churn_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
