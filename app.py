from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="FraudShield | Fraud Detection",
                   page_icon="🛡️", layout="wide")

BASE = Path(__file__).parent
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# ---------- Styling ----------
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {padding: 1.4rem 1.8rem; border-radius: 14px; margin-bottom: 1rem;
       background: linear-gradient(120deg, #1D4ED8 0%, #0EA5E9 100%);}
.hero h1 {margin: 0; font-size: 2rem; color: white;}
.hero p {margin: .3rem 0 0 0; color: #DBEAFE; font-size: 1rem;}
div[data-testid="stMetric"] {background: rgba(148,163,184,.10);
       border: 1px solid rgba(148,163,184,.25); padding: 14px 18px; border-radius: 12px;}
.verdict {padding: 1rem 1.3rem; border-radius: 12px; font-size: 1.15rem; font-weight: 600;}
.v-high {background: rgba(239,68,68,.15); border: 1px solid #EF4444; color: #FCA5A5;}
.v-med  {background: rgba(245,158,11,.15); border: 1px solid #F59E0B; color: #FCD34D;}
.v-low  {background: rgba(34,197,94,.15); border: 1px solid #22C55E; color: #86EFAC;}
</style>
""", unsafe_allow_html=True)


# ---------- Load assets ----------
@st.cache_resource
def load_assets():
    model = joblib.load(BASE / "best_model.pkl")
    scaler = joblib.load(BASE / "scaler.pkl")
    demo = pd.read_csv(BASE / "demo_transactions.csv")
    return model, scaler, demo

try:
    model, scaler, demo = load_assets()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Keep best_model.pkl, scaler.pkl and "
             "demo_transactions.csv in the same folder as app.py.")
    st.stop()


# ---------- Helpers ----------
def validate(df):
    """Return (clean_df, error_message)."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return None, f"Missing required columns: {', '.join(missing[:8])}" + \
                     (" ..." if len(missing) > 8 else "")
    feats = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = int(feats.isna().any(axis=1).sum())
    if bad:
        return None, f"{bad} row(s) contain empty or non-numeric values. Please clean the file."
    return df, None

def score(df):
    X = df[FEATURES].astype(float).copy()
    X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])
    return model.predict_proba(X)[:, 1]

def risk_level(p, t):
    if p >= t:
        return "HIGH", "v-high", "⚠️ FLAGGED AS FRAUD: send for analyst review"
    if p >= t * 0.5:
        return "MEDIUM", "v-med", "🟡 Borderline: below threshold, but worth a look"
    return "LOW", "v-low", "✅ Looks like a normal transaction"


# ---------- Header ----------
st.markdown("""
<div class="hero">
  <h1>🛡️ FraudShield</h1>
  <p>Machine-learning fraud screening for card transactions &nbsp;|&nbsp;
     Capital University of Science and Technology &nbsp;|&nbsp; AI Project</p>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Analyst settings")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
        help="Lower = catch more fraud but more false alarms. "
             "Higher = fewer false alarms but more missed fraud.")
    st.caption("Lower the threshold when missing fraud is costly. "
               "Raise it when false alarms annoy customers.")
    st.divider()
    st.subheader("Active model")
    st.write(f"**{type(model).__name__}**")
    st.write(f"Input features: **{len(FEATURES)}**")
    st.write(f"Demo transactions: **{len(demo)}**")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔎 Single Transaction", "📂 Batch Upload", "📊 Model Performance", "ℹ️ About"])

# ================= TAB 1: single =================
with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        view = st.radio("Show transactions", ["All", "Actual fraud only", "Actual normal only"])
    pool = demo
    if view == "Actual fraud only":
        pool = demo[demo.Class == 1]
    elif view == "Actual normal only":
        pool = demo[demo.Class == 0]
    with c2:
        idx = st.selectbox("Select a transaction", pool.index,
            format_func=lambda i: f"Transaction #{i}  |  Amount: {demo.loc[i, 'Amount']:.2f}")

    row = demo.loc[[idx]]
    prob = float(score(row)[0])
    level, css, msg = risk_level(prob, threshold)
    actual = int(row["Class"].iloc[0])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fraud probability", f"{prob:.1%}")
    m2.metric("Risk level", level)
    m3.metric("Amount", f"{row['Amount'].iloc[0]:,.2f}")
    m4.metric("Threshold", f"{threshold:.0%}")

    st.progress(min(prob, 1.0))
    st.markdown(f'<div class="verdict {css}">{msg}</div>', unsafe_allow_html=True)
    st.caption(f"Actual label in the dataset: **{'FRAUD' if actual else 'Normal'}**")

    with st.expander("Show all feature values"):
        st.dataframe(row[FEATURES].T.rename(columns={idx: "value"}), use_container_width=True)

# ================= TAB 2: batch =================
with tab2:
    st.subheader("Screen a file of transactions")
    st.write("Upload a CSV with these columns: `Time`, `V1` ... `V28`, `Amount`. "
             "An optional `Class` column (0/1) lets the app measure its own accuracy.")

    sample = demo.drop(columns=["Class"]).head(50).to_csv(index=False).encode()
    st.download_button("⬇️ Download a sample file", sample, "sample_transactions.csv", "text/csv")

    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception:
            st.error("Could not read that file as a CSV.")
            st.stop()
        data, err = validate(raw)
        if err:
            st.error(err)
            st.info("This model only understands the ULB credit card dataset format "
                    "(PCA features V1-V28). Data from another source needs a retrained model.")
        else:
            probs = score(data)
            out = data.copy()
            out["Fraud_probability"] = probs
            out["Flagged"] = probs >= threshold

            k1, k2, k3 = st.columns(3)
            k1.metric("Transactions scanned", f"{len(out):,}")
            k2.metric("Flagged for review", f"{int(out.Flagged.sum()):,}")
            k3.metric("Flag rate", f"{out.Flagged.mean():.2%}")

            st.markdown("**Distribution of fraud probabilities**")
            hist, edges = np.histogram(probs, bins=20, range=(0, 1))
            st.bar_chart(pd.DataFrame({"Transactions": hist},
                         index=[f"{e:.2f}" for e in edges[:-1]]))

            st.markdown("**Highest-risk transactions**")
            top = out.sort_values("Fraud_probability", ascending=False).head(50)
            show_cols = ["Fraud_probability", "Flagged", "Amount", "Time"] + \
                        (["Class"] if "Class" in out.columns else [])
            st.dataframe(top[show_cols], use_container_width=True,
                column_config={"Fraud_probability": st.column_config.ProgressColumn(
                    "Fraud probability", min_value=0.0, max_value=1.0, format="%.3f")})

            st.download_button("⬇️ Download flagged transactions",
                out[out.Flagged].to_csv(index=False).encode(), "flagged_transactions.csv", "text/csv")

            if "Class" in out.columns and out["Class"].isin([0, 1]).all():
                st.markdown("**Accuracy against the labels in your file**")
                y, p = out["Class"].astype(int), out["Flagged"].astype(int)
                a1, a2, a3 = st.columns(3)
                a1.metric("Precision", f"{precision_score(y, p, zero_division=0):.3f}")
                a2.metric("Recall", f"{recall_score(y, p, zero_division=0):.3f}")
                a3.metric("F1-score", f"{f1_score(y, p, zero_division=0):.3f}")
                cm = confusion_matrix(y, p, labels=[0, 1])
                st.dataframe(pd.DataFrame(cm, index=["Actually Normal", "Actually Fraud"],
                             columns=["Predicted Normal", "Predicted Fraud"]))
                st.caption("Only meaningful if these rows were NOT in the training data.")

# ================= TAB 3: performance =================
with tab3:
    st.subheader("Model comparison on the held-out test set")
    comp = BASE / "model_comparison.csv"
    if comp.exists():
        st.dataframe(pd.read_csv(comp).round(4), use_container_width=True, hide_index=True)
    else:
        st.info("Add model_comparison.csv to this folder to show the results table.")

    imgs = [("confusion_matrices.png", "Confusion matrices"),
            ("pr_curves.png", "Precision-recall curves"),
            ("feature_importance.png", "Top features (Random Forest)"),
            ("class_distribution.png", "Class distribution")]
    for i in range(0, len(imgs), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, imgs[i:i + 2]):
            if (BASE / f).exists():
                col.image(str(BASE / f), caption=cap, use_container_width=True)

# ================= TAB 4: about =================
with tab4:
    st.subheader("About this project")
    st.markdown("""
**Goal:** flag potentially fraudulent card transactions while keeping false alarms low.

**Data:** ULB Credit Card Fraud Detection dataset, 284,807 transactions, 492 fraud (0.17%).

**Pipeline:** stratified 80/20 split → scale `Time` and `Amount` (fitted on training data only)
→ balanced class weights → Logistic Regression baseline vs Random Forest → evaluate with
precision, recall, F1 and PR-AUC.

**Limitations**
- Features V1-V28 are anonymised, so individual features cannot be interpreted.
- Data covers two days in 2013 from European cardholders.
- No customer or card identifiers, so per-customer behaviour is not modelled.
- Works only on data in this dataset's format.

**Team:** Manahil Qaiser | Supervisor: Dr. Aamer Nadeem
""")