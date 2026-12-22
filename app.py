import json
import os
import re
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# 1. Page Config & Dark-Mode SaaS Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title= "Churn Analytics System",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B0F19;
        color: #E2E8F0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    }
    .block-container {
        padding-top: 4.2rem;
        padding-bottom: 2.2rem;
        max-width: 1420px;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1F2937;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem;
    }

    /* Native widget accent alignment (#FC8019) */
    div[data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #1F2937;
    }
    button[data-baseweb="tab"] {
        background-color: transparent !important;
        color: #94A3B8 !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 10px 18px !important;
        font-weight: 600 !important;
        border: none !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #FFFFFF !important;
        background-color: #131B2E !important;
        border-bottom: 2px solid #FC8019 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #FC8019 !important;
    }
    div.stButton > button {
        background: linear-gradient(135deg, #FC8019 0%, #EA580C 100%);
        color: #FFFFFF;
        border: none;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.48rem 1rem;
    }
    div.stButton > button:hover {
        opacity: 0.92;
        color: #FFFFFF;
    }
    div.stDownloadButton > button {
        background-color: #1E293B;
        color: #F8FAFC;
        border: 1px solid #334155;
        font-weight: 600;
        border-radius: 8px;
    }
    div.stDownloadButton > button:hover {
        border-color: #FC8019;
        color: #FFFFFF;
    }

    /* Command Center Components */
    .hero-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 1.92rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .hero-sub {
        font-size: 0.90rem;
        color: #94A3B8;
        margin-top: 3px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 999px;
        padding: 7px 14px;
        font-size: 0.80rem;
        color: #CBD5E1;
        font-weight: 600;
    }
    .live-dot {
        width: 8px;
        height: 8px;
        background-color: #22C55E;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 8px #22C55E;
    }
    .kpi-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-top: 2px solid #FC8019;
        border-radius: 10px;
        padding: 12px 14px;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.72rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .kpi-sub {
        font-size: 0.74rem;
        color: #64748B;
        margin-top: 2px;
    }
    .panel-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.76rem;
        letter-spacing: 0.04em;
        margin-top: 6px;
        margin-right: 6px;
    }
    .gauge-wrap {
        position: relative;
        padding-top: 32px;
        padding-bottom: 12px;
        margin-top: 6px;
    }
    .gauge-track {
        position: relative;
        height: 16px;
        border-radius: 999px;
        display: flex;
        border: 1px solid #1F2937;
    }
    .gauge-pin {
        position: absolute;
        top: -5px;
        width: 26px;
        height: 26px;
        border-radius: 50%;
        background-color: #FFFFFF;
        transform: translateX(-50%);
        z-index: 5;
        box-shadow: 0 0 12px rgba(255,255,255,0.45);
    }
    .gauge-pin-label {
        position: absolute;
        top: 0;
        transform: translateX(-50%);
        font-size: 0.76rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 6px;
        white-space: nowrap;
        z-index: 6;
    }
    .gauge-tick {
        position: absolute;
        top: -4px;
        height: 24px;
        width: 2px;
        transform: translateX(-50%);
        z-index: 3;
    }
    .gauge-tick-lbl {
        position: absolute;
        top: 23px;
        transform: translateX(-50%);
        font-size: 0.70rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .fin-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-top: 16px;
    }
    .fin-box {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 10px 12px;
    }
    .fin-title {
        font-size: 0.70rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .fin-num {
        font-size: 1.15rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 3px;
    }
    .sim-compare {
        background: linear-gradient(135deg, #131B2E 0%, #0F172A 100%);
        border: 1px solid #263248;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .sim-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        flex-wrap: wrap;
    }
    .cm-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin-top: 10px;
    }
    .cm-cell {
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        border: 1px solid #1F2937;
    }
    .cm-lbl {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #CBD5E1;
    }
    .cm-val {
        font-size: 1.60rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 2px 0;
    }
    .cm-sub {
        font-size: 0.76rem;
        color: #94A3B8;
    }
    .mini-note {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 6px;
    }
    div[data-testid="stExpander"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_html(html: str):
    """Strip leading indentation so Markdown never wraps HTML lines as code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip() != "")
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Load Saved Artifacts Safely (Supports Exact & Renamed Filenames)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def resolve_file(expected_name: str, fallback_keywords=None):
    """Locate a repo file by exact name, case/space-insensitive match, or keywords."""
    direct = os.path.join(BASE_DIR, expected_name)
    if os.path.exists(direct):
        return direct
    if os.path.exists(expected_name):
        return expected_name

    try:
        entries = os.listdir(BASE_DIR)
    except OSError:
        entries = os.listdir(".")

    target_norm = _norm_name(expected_name)
    for fname in entries:
        if _norm_name(fname) == target_norm:
            return os.path.join(BASE_DIR, fname)

    if fallback_keywords:
        ext = os.path.splitext(expected_name)[1].lower()
        for fname in entries:
            low = fname.lower()
            if low.endswith(ext) and all(kw in low for kw in fallback_keywords):
                return os.path.join(BASE_DIR, fname)
    return None


REQUIRED_FILES = [
    "churn_model.pkl",
    "scaler.pkl",
    "feature_names.pkl",
    "model_metadata.json",
]


@st.cache_resource
def load_artifacts(model_path, scaler_path, feat_path, meta_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(feat_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, scaler, feature_names, metadata


@st.cache_data
def load_optional_data(comp_path, clean_path):
    comp_df = pd.read_csv(comp_path) if comp_path and os.path.exists(comp_path) else None
    clean_df = pd.read_csv(clean_path) if clean_path and os.path.exists(clean_path) else None
    return comp_df, clean_df


resolved_required = {f: resolve_file(f) for f in REQUIRED_FILES}
missing = [f for f, p in resolved_required.items() if p is None]
if missing:
    st.error(
        f"Missing required artifact file(s): {', '.join(missing)}. "
        "Upload these files to the root folder alongside `app.py`."
    )
    st.stop()

model, scaler, feature_names, metadata = load_artifacts(
    resolved_required["churn_model.pkl"],
    resolved_required["scaler.pkl"],
    resolved_required["feature_names.pkl"],
    resolved_required["model_metadata.json"],
)
comp_path = resolve_file("model_comparison.csv", fallback_keywords=("comparison",))
clean_path = resolve_file("telco_cleaned.csv", fallback_keywords=("cleaned",))
comp_df, clean_df = load_optional_data(comp_path, clean_path)
NUM_COLS = metadata.get("num_cols", ["tenure", "MonthlyCharges", "TotalCharges"])
BASELINE_CHURN = (
    float((clean_df["Churn"] == "Yes").mean())
    if clean_df is not None and "Churn" in clean_df.columns
    else 0.2658
)


# ---------------------------------------------------------------------------
# 3. Encoding, Prediction & Simulation Helpers
# ---------------------------------------------------------------------------
def build_feature_row(inputs: dict, feature_list: list, fitted_scaler) -> pd.DataFrame:
    """Encode raw UI inputs into the exact 23-column scaled DataFrame."""
    row = pd.DataFrame(0.0, index=[0], columns=feature_list)
    row["tenure"] = float(inputs["tenure"])
    row["MonthlyCharges"] = float(inputs["MonthlyCharges"])
    row["TotalCharges"] = float(inputs["TotalCharges"])

    if str(inputs["SeniorCitizen"]) in ("Yes", "1", "1.0"):
        row["SeniorCitizen"] = 1.0
    if inputs["gender"] == "Male":
        row["gender_Male"] = 1.0
    if inputs["Partner"] == "Yes":
        row["Partner_Yes"] = 1.0
    if inputs["Dependents"] == "Yes":
        row["Dependents_Yes"] = 1.0

    if inputs["PhoneService"] == "Yes":
        row["PhoneService_Yes"] = 1.0
        if inputs["MultipleLines"] == "Yes":
            row["MultipleLines_Yes"] = 1.0

    internet = inputs["InternetService"]
    if internet == "Fiber optic":
        row["InternetService_Fiber optic"] = 1.0
    elif internet == "No":
        row["InternetService_No"] = 1.0

    if internet != "No":
        for svc in [
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies",
        ]:
            if inputs[svc] == "Yes":
                row[f"{svc}_Yes"] = 1.0

    if inputs["Contract"] == "One year":
        row["Contract_One year"] = 1.0
    elif inputs["Contract"] == "Two year":
        row["Contract_Two year"] = 1.0

    if inputs["PaperlessBilling"] == "Yes":
        row["PaperlessBilling_Yes"] = 1.0

    pm = inputs["PaymentMethod"]
    if pm == "Credit card (automatic)":
        row["PaymentMethod_Credit card (automatic)"] = 1.0
    elif pm == "Electronic check":
        row["PaymentMethod_Electronic check"] = 1.0
    elif pm == "Mailed check":
        row["PaymentMethod_Mailed check"] = 1.0

    row[NUM_COLS] = fitted_scaler.transform(row[NUM_COLS])
    return row


def encode_batch_dataframe(raw_df: pd.DataFrame, feature_list: list, fitted_scaler):
    """Clean & vector-encode an uploaded CSV matching the Telco schema."""
    df = raw_df.copy()
    notes = []

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    id_series = (
        df["customerID"].copy()
        if "customerID" in df.columns
        else pd.Series([f"ROW-{i+1:04d}" for i in range(len(df))], index=df.index)
    )

    required_cols = [
        "tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService",
        "PaymentMethod", "PaperlessBilling", "gender", "SeniorCitizen", "Partner",
        "Dependents", "PhoneService", "MultipleLines", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {', '.join(missing_cols)}")

    for ncol in NUM_COLS:
        df[ncol] = pd.to_numeric(df[ncol], errors="coerce")
    bad_tc = int(df["TotalCharges"].isna().sum())
    if bad_tc > 0:
        df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
        notes.append(f"Imputed {bad_tc} blank TotalCharges value(s) using tenure × MonthlyCharges.")

    for col in [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]:
        df[col] = df[col].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
    df["SeniorCitizen"] = df["SeniorCitizen"].replace({"Yes": 1, "No": 0}).astype(float)

    clean_features = df[required_cols].copy()
    encoded = pd.get_dummies(clean_features, drop_first=False).astype(float)
    X_batch = pd.DataFrame(0.0, index=df.index, columns=feature_list)
    for col in feature_list:
        if col in encoded.columns:
            X_batch[col] = encoded[col].values
        elif col in clean_features.columns:
            X_batch[col] = clean_features[col].astype(float).values

    X_batch.loc[clean_features["PhoneService"] == "No", "MultipleLines_Yes"] = 0.0
    no_net_mask = clean_features["InternetService"] == "No"
    for svc in [
        "OnlineSecurity_Yes", "OnlineBackup_Yes", "DeviceProtection_Yes",
        "TechSupport_Yes", "StreamingTV_Yes", "StreamingMovies_Yes",
    ]:
        if svc in X_batch.columns:
            X_batch.loc[no_net_mask, svc] = 0.0

    X_batch[NUM_COLS] = fitted_scaler.transform(X_batch[NUM_COLS])
    return X_batch, clean_features, id_series, notes


def get_risk_tier(prob: float, threshold: float = 0.50):
    moderate_cut = min(0.30, max(0.15, threshold * 0.60))
    if prob >= threshold:
        return "HIGH RISK", "#EF4444", f"Exceeds {threshold*100:.0f}% decision cutoff — prioritize outreach"
    elif prob >= moderate_cut:
        return "MODERATE RISK", "#F59E0B", "Above healthy baseline — schedule proactive check-in"
    return "LOW RISK", "#22C55E", "Healthy retention profile — maintain standard care"


def get_cohort_rate(col: str, val) -> float:
    if clean_df is None or col not in clean_df.columns:
        return BASELINE_CHURN * 100
    sub = clean_df.loc[clean_df[col] == val, "Churn"]
    return float((sub == "Yes").mean() * 100) if len(sub) > 0 else BASELINE_CHURN * 100


def top_action_label(row: pd.Series) -> str:
    if row["Contract"] == "Month-to-month" and row["PaymentMethod"] == "Electronic check":
        return "Contract Upgrade + Auto-Pay"
    if row["Contract"] == "Month-to-month":
        return "Offer 1-Yr / 2-Yr Renewal"
    if row["InternetService"] == "Fiber optic" and (
        row["TechSupport"] == "No" or row["OnlineSecurity"] == "No"
    ):
        return "Bundle Support & Security"
    if row["PaymentMethod"] == "Electronic check":
        return "Auto-Pay Migration Incentive"
    if float(row["tenure"]) <= 6:
        return "Early Onboarding Check-In"
    return "Loyalty Maintenance"


def build_independent_levers(inputs: dict) -> list:
    """Actionable non-contract levers not already active on this profile."""
    levers = []
    if inputs["PaymentMethod"] == "Electronic check":
        levers.append({
            "id": "autopay",
            "label": "Migrate → Credit Card (Auto-Pay)",
            "desc": "Eliminates manual check payment friction every cycle.",
            "changes": {"PaymentMethod": "Credit card (automatic)"},
        })
    if inputs["InternetService"] != "No" and inputs["TechSupport"] == "No":
        levers.append({
            "id": "tech_sup",
            "label": "Add Tech Support Bundle",
            "desc": "Offer priority technical support trial.",
            "changes": {"TechSupport": "Yes"},
        })
    if inputs["InternetService"] != "No" and inputs["OnlineSecurity"] == "No":
        levers.append({
            "id": "online_sec",
            "label": "Add Online Security Add-On",
            "desc": "Security protection tends to increase account stickiness.",
            "changes": {"OnlineSecurity": "Yes"},
        })
    if inputs["MonthlyCharges"] >= 50:
        discounted = round(max(18.25, inputs["MonthlyCharges"] * 0.90), 2)
        levers.append({
            "id": "discount_10",
            "label": f"Apply 10% Bill Discount (${discounted:.2f}/mo)",
            "desc": "Targeted monthly rate reduction for price-sensitive accounts.",
            "changes": {"MonthlyCharges": discounted},
        })
    if inputs["PaperlessBilling"] == "Yes":
        levers.append({
            "id": "paper_bill",
            "label": "Offer Printed Bill Statement Option",
            "desc": "Addresses preference gap for customers avoiding e-statements.",
            "changes": {"PaperlessBilling": "No"},
        })
    return levers


def compute_sensitivity(inputs: dict, base_prob: float) -> pd.DataFrame:
    """Measure exact model probability delta when flipping one factor at a time."""
    flips = []
    if inputs["Contract"] != "Two year":
        flips.append(("Contract → Two year", {"Contract": "Two year"}))
    if inputs["Contract"] != "Month-to-month":
        flips.append(("Contract → Month-to-month", {"Contract": "Month-to-month"}))
    if inputs["PaymentMethod"] != "Credit card (automatic)":
        flips.append(("Payment → Credit card (auto)", {"PaymentMethod": "Credit card (automatic)"}))
    if inputs["PaymentMethod"] != "Electronic check":
        flips.append(("Payment → Electronic check", {"PaymentMethod": "Electronic check"}))
    if inputs["InternetService"] == "Fiber optic":
        flips.append(("Internet → DSL", {"InternetService": "DSL"}))
    elif inputs["InternetService"] == "DSL":
        flips.append(("Internet → Fiber optic", {"InternetService": "Fiber optic"}))
    if inputs["InternetService"] != "No":
        flips.append(
            ("Add Tech Support", {"TechSupport": "Yes"})
            if inputs["TechSupport"] == "No"
            else ("Drop Tech Support", {"TechSupport": "No"})
        )
        flips.append(
            ("Add Online Security", {"OnlineSecurity": "Yes"})
            if inputs["OnlineSecurity"] == "No"
            else ("Drop Online Security", {"OnlineSecurity": "No"})
        )
    if inputs["tenure"] < 24:
        flips.append(("Tenure → 24 mo", {"tenure": 24, "TotalCharges": round(24 * inputs["MonthlyCharges"], 2)}))
    else:
        flips.append(("Tenure → 3 mo (New)", {"tenure": 3, "TotalCharges": round(3 * inputs["MonthlyCharges"], 2)}))
    flips.append(
        ("Paperless Billing → No", {"PaperlessBilling": "No"})
        if inputs["PaperlessBilling"] == "Yes"
        else ("Paperless Billing → Yes", {"PaperlessBilling": "Yes"})
    )

    rows = []
    for _, ch in flips:
        mod = dict(inputs)
        mod.update(ch)
        rows.append(build_feature_row(mod, feature_names, scaler))
    probs = model.predict_proba(pd.concat(rows, ignore_index=True))[:, 1]

    records = []
    for (label, _), p in zip(flips, probs):
        delta_pp = round((float(p) - base_prob) * 100, 2)
        records.append({
            "Change": label,
            "NewProbPct": round(float(p) * 100, 2),
            "DeltaPP": delta_pp,
            "Direction": "Lowers Risk" if delta_pp < 0 else "Raises Risk",
        })
    return pd.DataFrame(records).sort_values("DeltaPP")


def risk_track_html(prob: float, baseline: float, threshold: float) -> str:
    """Crisp CSS segmented risk gauge with live pin, baseline, and cutoff ticks."""
    mod_cut = min(30.0, max(15.0, threshold * 60.0))
    thr_pct = threshold * 100.0
    p_pct = min(98.0, max(2.0, prob * 100.0))
    base_pct = baseline * 100.0
    _, pin_color, _ = get_risk_tier(prob, threshold)

    low_w = mod_cut
    mod_w = max(0.0, thr_pct - mod_cut)
    high_w = max(0.0, 100.0 - thr_pct)
    # Prevent Avg and Cutoff bottom labels from overlapping when very close
    thr_top = 40 if abs(thr_pct - base_pct) < 16 else 23

    return f"""
    <div class='gauge-wrap'>
        <div class='gauge-pin-label' style='left:{p_pct:.1f}%; background:{pin_color}22; color:{pin_color}; border:1px solid {pin_color};'>
            {prob*100:.1f}%
        </div>
        <div class='gauge-track'>
            <div style='width:{low_w:.1f}%; background:#14532D; border-radius:999px 0 0 999px;'></div>
            <div style='width:{mod_w:.1f}%; background:#78350F;'></div>
            <div style='width:{high_w:.1f}%; background:#7F1D1D; border-radius:0 999px 999px 0;'></div>
            <div class='gauge-tick' style='left:{base_pct:.1f}%; background:#FC8019;'></div>
            <div class='gauge-tick-lbl' style='left:{base_pct:.1f}%; color:#FC8019;'>Avg {base_pct:.1f}%</div>
            <div class='gauge-tick' style='left:{thr_pct:.1f}%; background:#F8FAFC;'></div>
            <div class='gauge-tick-lbl' style='left:{thr_pct:.1f}%; color:#E2E8F0; top:{thr_top}px;'>Cutoff {thr_pct:.0f}%</div>
            <div class='gauge-pin' style='left:{p_pct:.1f}%; border:4px solid {pin_color};'></div>
        </div>
        <div style='display:flex; justify-content:space-between; font-size:0.70rem; color:#64748B; margin-top:{46 if thr_top > 30 else 30}px;'>
            <span>0% (Low)</span>
            <span>50%</span>
            <span>100% (High)</span>
        </div>
    </div>
    """


@st.cache_data
def get_test_split_eval(_model, _scaler, _feature_names, _clean_df):
    """Evaluate active model on the stratified 20% test split (seed=42)."""
    X = pd.get_dummies(_clean_df.drop(columns=["Churn"]), drop_first=True).astype(float)
    y = _clean_df["Churn"].map({"No": 0, "Yes": 1})
    X = X.reindex(columns=_feature_names, fill_value=0.0)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_test = X_test.copy()
    X_test[NUM_COLS] = _scaler.transform(X_test[NUM_COLS])
    probs = _model.predict_proba(X_test)[:, 1]
    return y_test.values, probs


def style_altair(chart):
    return (
        chart.configure(background="#111827")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#CBD5E1",
            titleColor="#94A3B8",
            gridColor="#1E293B",
            domainColor="#334155",
            tickColor="#334155",
        )
        .configure_legend(labelColor="#CBD5E1", titleColor="#E2E8F0", orient="top")
    )


# ---------------------------------------------------------------------------
# 4. Presets & Session State Initialization
# ---------------------------------------------------------------------------
PRESETS = {
    "Mid-Tenure E-Check": {
        "w_tenure": 49, "w_contract": "Month-to-month", "w_monthly": 60.0,
        "w_total": 2940.0, "w_paperless": "Yes", "w_payment": "Electronic check",
        "w_gender": "Female", "w_senior": "No", "w_partner": "No", "w_dependents": "No",
        "w_phone": "Yes", "w_multi": "No", "w_internet": "Fiber optic",
        "w_sec": "No", "w_bkp": "No", "w_dev": "No", "w_sup": "No",
        "w_tv": "No", "w_mov": "No",
    },
    "New Fiber At-Risk": {
        "w_tenure": 2, "w_contract": "Month-to-month", "w_monthly": 89.5,
        "w_total": 179.0, "w_paperless": "Yes", "w_payment": "Electronic check",
        "w_gender": "Male", "w_senior": "Yes", "w_partner": "No", "w_dependents": "No",
        "w_phone": "Yes", "w_multi": "Yes", "w_internet": "Fiber optic",
        "w_sec": "No", "w_bkp": "No", "w_dev": "No", "w_sup": "No",
        "w_tv": "Yes", "w_mov": "Yes",
    },
    "Loyal Two-Year Account": {
        "w_tenure": 64, "w_contract": "Two year", "w_monthly": 62.5,
        "w_total": 4000.0, "w_paperless": "No", "w_payment": "Credit card (automatic)",
        "w_gender": "Female", "w_senior": "No", "w_partner": "Yes", "w_dependents": "Yes",
        "w_phone": "Yes", "w_multi": "No", "w_internet": "DSL",
        "w_sec": "Yes", "w_bkp": "Yes", "w_dev": "Yes", "w_sup": "Yes",
        "w_tv": "No", "w_mov": "No",
    },
    "Budget Phone-Only": {
        "w_tenure": 28, "w_contract": "One year", "w_monthly": 20.5,
        "w_total": 574.0, "w_paperless": "No", "w_payment": "Bank transfer (automatic)",
        "w_gender": "Male", "w_senior": "No", "w_partner": "Yes", "w_dependents": "No",
        "w_phone": "Yes", "w_multi": "No", "w_internet": "No",
        "w_sec": "No", "w_bkp": "No", "w_dev": "No", "w_sup": "No",
        "w_tv": "No", "w_mov": "No",
    },
}

DEFAULT_STATE = dict(PRESETS["Mid-Tenure E-Check"])
DEFAULT_STATE.update({
    "w_auto_total": True,
    "w_threshold": 0.50,
    "w_offer_cost": 120.0,
    "active_badge": "Preset: Mid-Tenure E-Check",
    "actual_outcome": None,
    "sim_contract_choice": "Keep Current",
})
for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_sim_callback():
    st.session_state["sim_contract_choice"] = "Keep Current"
    for k in list(st.session_state.keys()):
        if k.startswith("sim_chk_"):
            st.session_state[k] = False


def apply_preset_callback():
    chosen = st.session_state.get("preset_selector")
    if chosen in PRESETS:
        for key, val in PRESETS[chosen].items():
            st.session_state[key] = val
        st.session_state["w_auto_total"] = True
        st.session_state["active_badge"] = f"Preset: {chosen}"
        st.session_state["actual_outcome"] = None
        reset_sim_callback()


def load_random_customer_callback():
    if clean_df is None or len(clean_df) == 0:
        return
    idx = int(np.random.randint(0, len(clean_df)))
    row = clean_df.iloc[idx]
    st.session_state["w_tenure"] = int(row["tenure"])
    st.session_state["w_contract"] = str(row["Contract"])
    st.session_state["w_monthly"] = float(row["MonthlyCharges"])
    st.session_state["w_total"] = float(row["TotalCharges"])
    st.session_state["w_auto_total"] = False
    st.session_state["w_paperless"] = str(row["PaperlessBilling"])
    st.session_state["w_payment"] = str(row["PaymentMethod"])
    st.session_state["w_gender"] = str(row["gender"])
    st.session_state["w_senior"] = "Yes" if int(row["SeniorCitizen"]) == 1 else "No"
    st.session_state["w_partner"] = str(row["Partner"])
    st.session_state["w_dependents"] = str(row["Dependents"])
    st.session_state["w_phone"] = str(row["PhoneService"])
    st.session_state["w_multi"] = str(row["MultipleLines"])
    st.session_state["w_internet"] = str(row["InternetService"])
    st.session_state["w_sec"] = str(row["OnlineSecurity"])
    st.session_state["w_bkp"] = str(row["OnlineBackup"])
    st.session_state["w_dev"] = str(row["DeviceProtection"])
    st.session_state["w_sup"] = str(row["TechSupport"])
    st.session_state["w_tv"] = str(row["StreamingTV"])
    st.session_state["w_mov"] = str(row["StreamingMovies"])
    st.session_state["active_badge"] = f"Real Customer Row #{idx}"
    st.session_state["actual_outcome"] = str(row["Churn"])
    reset_sim_callback()


def apply_simulation_callback(changes: dict):
    field_to_key = {
        "Contract": "w_contract",
        "PaymentMethod": "w_payment",
        "TechSupport": "w_sup",
        "OnlineSecurity": "w_sec",
        "MonthlyCharges": "w_monthly",
        "PaperlessBilling": "w_paperless",
    }
    for f, v in changes.items():
        if f in field_to_key:
            st.session_state[field_to_key[f]] = v
    st.session_state["active_badge"] = "Updated via What-If Simulator"
    reset_sim_callback()


# ---------------------------------------------------------------------------
# 5. Sidebar — Workspace, Scoring Controls & Collapsible Form
# ---------------------------------------------------------------------------
with st.sidebar:
    render_html(
        "<div style='font-size:1.15rem; font-weight:800; color:#F8FAFC; margin-bottom:2px;'>Customer Workspace</div>"
        "<div style='font-size:0.78rem; color:#94A3B8; margin-bottom:10px;'>Load a scenario or tweak account attributes live.</div>"
    )

    st.selectbox(
        "Quick-Load Scenario",
        list(PRESETS.keys()),
        key="preset_selector",
        on_change=apply_preset_callback,
    )
    if clean_df is not None:
        st.button(
            "🎲 Load Random Real Customer",
            on_click=load_random_customer_callback,
            use_container_width=True,
        )

    st.divider()
    st.markdown("**Scoring Controls**")
    threshold = st.slider(
        "Decision Threshold",
        min_value=0.20,
        max_value=0.80,
        step=0.05,
        key="w_threshold",
        help="Cutoff above which an account is flagged High Risk across all tabs.",
    )
    offer_cost = st.number_input(
        "Avg Retention Offer Cost ($/yr)",
        min_value=0.0,
        max_value=1000.0,
        step=10.0,
        key="w_offer_cost",
        help="Used in Simulator & Threshold Lab economics.",
    )

    st.divider()
    with st.expander("Contract & Billing", expanded=True):
        st.slider("Tenure (months)", 1, 72, step=1, key="w_tenure")
        st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"], key="w_contract")
        st.slider("Monthly Charges ($)", 18.25, 118.75, step=0.25, key="w_monthly")
        auto_calc = st.checkbox("Auto-calc Total = Tenure × Monthly", key="w_auto_total")
        if auto_calc:
            total_charges_val = round(st.session_state["w_tenure"] * st.session_state["w_monthly"], 2)
            st.caption(f"Total Charges: **${total_charges_val:,.2f}**")
        else:
            st.number_input("Total Charges ($)", 0.0, 10000.0, step=10.0, key="w_total")
            total_charges_val = float(st.session_state["w_total"])
        st.radio("Paperless Billing", ["Yes", "No"], horizontal=True, key="w_paperless")
        st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            key="w_payment",
        )

    with st.expander("Demographics", expanded=False):
        d1, d2 = st.columns(2)
        with d1:
            st.radio("Gender", ["Female", "Male"], horizontal=True, key="w_gender")
            st.radio("Partner", ["No", "Yes"], horizontal=True, key="w_partner")
        with d2:
            st.radio("Senior Citizen", ["No", "Yes"], horizontal=True, key="w_senior")
            st.radio("Dependents", ["No", "Yes"], horizontal=True, key="w_dependents")

    with st.expander("Phone & Internet Services", expanded=False):
        st.radio("Phone Service", ["Yes", "No"], horizontal=True, key="w_phone")
        if st.session_state["w_phone"] == "Yes":
            st.radio("Multiple Lines", ["No", "Yes"], horizontal=True, key="w_multi")
            multi_val = st.session_state["w_multi"]
        else:
            st.caption("Multiple Lines locked to **No** (no phone service).")
            multi_val = "No"

        st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], key="w_internet")
        if st.session_state["w_internet"] != "No":
            s1, s2 = st.columns(2)
            with s1:
                st.radio("Online Security", ["No", "Yes"], horizontal=True, key="w_sec")
                st.radio("Device Protection", ["No", "Yes"], horizontal=True, key="w_dev")
                st.radio("Streaming TV", ["No", "Yes"], horizontal=True, key="w_tv")
            with s2:
                st.radio("Online Backup", ["No", "Yes"], horizontal=True, key="w_bkp")
                st.radio("Tech Support", ["No", "Yes"], horizontal=True, key="w_sup")
                st.radio("Streaming Movies", ["No", "Yes"], horizontal=True, key="w_mov")
            sec_val, bkp_val, dev_val = st.session_state["w_sec"], st.session_state["w_bkp"], st.session_state["w_dev"]
            sup_val, tv_val, mov_val = st.session_state["w_sup"], st.session_state["w_tv"], st.session_state["w_mov"]
        else:
            st.caption("Internet add-ons locked to **No** (no internet service).")
            sec_val = bkp_val = dev_val = sup_val = tv_val = mov_val = "No"

inputs = {
    "tenure": int(st.session_state["w_tenure"]),
    "MonthlyCharges": float(st.session_state["w_monthly"]),
    "TotalCharges": float(total_charges_val),
    "Contract": st.session_state["w_contract"],
    "PaperlessBilling": st.session_state["w_paperless"],
    "PaymentMethod": st.session_state["w_payment"],
    "gender": st.session_state["w_gender"],
    "SeniorCitizen": st.session_state["w_senior"],
    "Partner": st.session_state["w_partner"],
    "Dependents": st.session_state["w_dependents"],
    "PhoneService": st.session_state["w_phone"],
    "MultipleLines": multi_val,
    "InternetService": st.session_state["w_internet"],
    "OnlineSecurity": sec_val,
    "OnlineBackup": bkp_val,
    "DeviceProtection": dev_val,
    "TechSupport": sup_val,
    "StreamingTV": tv_val,
    "StreamingMovies": mov_val,
}


# ---------------------------------------------------------------------------
# 6. Command Center Header & Dynamic KPI Bar
# ---------------------------------------------------------------------------
active_model_name = metadata.get("selected_model", "Model")
render_html(
    f"""
    <div class='hero-header'>
        <div>
            <div class='hero-title' style='border-left:4px solid #FC8019; padding-left:12px;'>Churn Analytics System</div>
<div class='hero-sub'>Telecom Customer Risk Scoring, Retention Simulation &amp; Batch Operations</div>
        </div>
        <div class='status-pill'>
            <span class='live-dot'></span>
            <span>{active_model_name} Live</span>
            <span style='color:#475569;'>|</span>
            <span>Cutoff {threshold*100:.0f}%</span>
            <span style='color:#475569;'>|</span>
            <span>Baseline {BASELINE_CHURN*100:.1f}%</span>
        </div>
    </div>
    """
)

m = metadata.get("metrics", {})
k1, k2, k3, k4, k5 = st.columns(5)
kpis = [
    (k1, "Active Model", active_model_name, metadata.get("selection_criterion", "Best F1").split("(")[0].strip()),
    (k2, "ROC-AUC", f"{m.get('ROC-AUC', 0):.4f}", "Held-out ranking"),
    (k3, "F1-Score", f"{m.get('F1-Score', 0):.4f}", "@ 50% default cutoff"),
    (k4, "Recall", f"{m.get('Recall', 0):.4f}", "Churners captured"),
    (k5, "Test Rows", f"{metadata.get('test_rows', 0):,}", f"{len(feature_names)} model features"),
]
for col, label, value, sub in kpis:
    with col:
        render_html(
            f"<div class='kpi-card'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div>"
            f"<div class='kpi-sub'>{sub}</div></div>"
        )

st.write("")


# ---------------------------------------------------------------------------
# 7. Four Interactive Tabs
# ---------------------------------------------------------------------------
tab_live, tab_thr, tab_batch, tab_insights = st.tabs([
    "🎯 Live Risk & Simulator",
    "🧪 Threshold Lab",
    "📂 Batch CSV Scorer",
    "📊 Insights & Reports",
])

# ========================== TAB 1: LIVE PREDICTION ==========================
with tab_live:
    input_df = build_feature_row(inputs, feature_names, scaler)
    churn_prob = float(model.predict_proba(input_df)[0, 1])
    pred_flag = churn_prob >= threshold
    pred_label = "Churn (Yes)" if pred_flag else "Retain (No)"
    tier, tier_color, tier_msg = get_risk_tier(churn_prob, threshold)
    delta_pp = (churn_prob - BASELINE_CHURN) * 100

    monthly_risk = inputs["MonthlyCharges"] * churn_prob
    annual_risk = inputs["MonthlyCharges"] * 12.0 * churn_prob
    projected_ltv = inputs["TotalCharges"] + inputs["MonthlyCharges"] * 12.0 * (1.0 - churn_prob)

    actual_html = ""
    if st.session_state.get("actual_outcome") is not None:
        act = st.session_state["actual_outcome"]
        matched = (act == "Yes" and pred_flag) or (act == "No" and not pred_flag)
        acol = "#22C55E" if matched else "#F59E0B"
        albl = "✓ Model Matched" if matched else "✗ Misclassified"
        actual_html = (
            f"<span class='badge' style='background:{acol}22; color:{acol}; border:1px solid {acol};'>"
            f"Actual: {act} ({albl})</span>"
        )

    left, right = st.columns([1.12, 1.0], gap="large")

    with left:
        render_html(
            f"""
            <div class='panel-card' style='border-left:4px solid {tier_color};'>
                <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;'>
                    <span style='color:#94A3B8; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.06em;'>
                        Predicted Churn Probability
                    </span>
                    <span style='color:#64748B; font-size:0.78rem; font-weight:600;'>
                        {st.session_state['active_badge']}
                    </span>
                </div>
                <div style='font-size:3.15rem; font-weight:800; color:{tier_color}; line-height:1.1; margin-top:4px;'>
                    {churn_prob*100:.2f}%
                </div>
                <div>
                    <span class='badge' style='background:{tier_color}22; color:{tier_color}; border:1px solid {tier_color};'>
                        {tier}
                    </span>
                    {actual_html}
                </div>
                <div style='margin-top:10px; color:#CBD5E1; font-size:0.90rem; line-height:1.45;'>
                    {tier_msg}<br>
                    Decision (@ {threshold*100:.0f}%): <b>{pred_label}</b>
                    &nbsp;·&nbsp; vs. Dataset Avg ({BASELINE_CHURN*100:.1f}%): <b>{delta_pp:+.1f} pp</b>
                </div>
                {risk_track_html(churn_prob, BASELINE_CHURN, threshold)}
                <div class='fin-grid'>
                    <div class='fin-box'>
                        <div class='fin-title'>Monthly at Risk</div>
                        <div class='fin-num' style='color:#FCA5A5;'>${monthly_risk:,.2f}</div>
                    </div>
                    <div class='fin-box'>
                        <div class='fin-title'>12-Mo Rev at Risk</div>
                        <div class='fin-num' style='color:#FDBA74;'>${annual_risk:,.0f}</div>
                    </div>
                    <div class='fin-box'>
                        <div class='fin-title'>Proj. 12-Mo LTV*</div>
                        <div class='fin-num' style='color:#86EFAC;'>${projected_ltv:,.0f}</div>
                    </div>
                </div>
                <div class='mini-note'>*Simple expected value: Total billed + 12 mo × Monthly × (1 − Churn Prob).</div>
            </div>
            """
        )

        if clean_df is not None:
            st.markdown("##### Historical Cohort Rates (Dataset Reference)")
            b1, b2, b3 = st.columns(3)
            c_rate = get_cohort_rate("Contract", inputs["Contract"])
            i_rate = get_cohort_rate("InternetService", inputs["InternetService"])
            p_rate = get_cohort_rate("PaymentMethod", inputs["PaymentMethod"])
            b1.metric(f"Contract: {inputs['Contract']}", f"{c_rate:.1f}%", f"{c_rate - BASELINE_CHURN*100:+.1f} pp", delta_color="inverse")
            b2.metric(f"Internet: {inputs['InternetService']}", f"{i_rate:.1f}%", f"{i_rate - BASELINE_CHURN*100:+.1f} pp", delta_color="inverse")
            b3.metric(f"Pay: {inputs['PaymentMethod'].split(' ')[0]}", f"{p_rate:.1f}%", f"{p_rate - BASELINE_CHURN*100:+.1f} pp", delta_color="inverse")

    with right:
        st.markdown("#### What-If Retention Simulator")
        contract_options = ["Keep Current"]
        if inputs["Contract"] == "Month-to-month":
            contract_options.extend(["One year", "Two year"])
        elif inputs["Contract"] == "One year":
            contract_options.append("Two year")
        if st.session_state["sim_contract_choice"] not in contract_options:
            st.session_state["sim_contract_choice"] = "Keep Current"

        levers = build_independent_levers(inputs)

        if len(contract_options) == 1 and not levers:
            render_html(
                """
                <div class='panel-card' style='border-left:4px solid #22C55E;'>
                    <b style='color:#86EFAC;'>Retention profile already maximized.</b><br>
                    <span style='color:#CBD5E1; font-size:0.88rem;'>
                        This account already holds a 2-year term, auto-pay, security/support add-ons, and standard billing.
                        Focus on smooth service quality and referral perks rather than discounting.
                    </span>
                </div>
                """
            )
        else:
            # Compute selected changes first for Before -> After banner
            selected_changes = {}
            if st.session_state["sim_contract_choice"] != "Keep Current":
                selected_changes["Contract"] = st.session_state["sim_contract_choice"]
            for lv in levers:
                if st.session_state.get(f"sim_chk_{lv['id']}", False):
                    selected_changes.update(lv["changes"])

            if selected_changes:
                sim_profile = dict(inputs)
                sim_profile.update(selected_changes)
                sim_prob = float(model.predict_proba(build_feature_row(sim_profile, feature_names, scaler))[0, 1])
            else:
                sim_prob = churn_prob

            sim_delta_pp = (sim_prob - churn_prob) * 100
            sim_monthly = float(selected_changes.get("MonthlyCharges", inputs["MonthlyCharges"]))
            rev_saved_yr = max(0.0, inputs["MonthlyCharges"] * 12.0 * churn_prob - sim_monthly * 12.0 * sim_prob)
            net_roi = rev_saved_yr - offer_cost if selected_changes else 0.0
            _, sim_col, _ = get_risk_tier(sim_prob, threshold)
            delta_col = "#22C55E" if sim_delta_pp < -0.05 else ("#EF4444" if sim_delta_pp > 0.05 else "#94A3B8")

            render_html(
                f"""
                <div class='sim-compare'>
                    <div class='sim-row'>
                        <div>
                            <div class='fin-title'>Current Risk</div>
                            <div style='font-size:1.55rem; font-weight:800; color:{tier_color};'>{churn_prob*100:.1f}%</div>
                        </div>
                        <div style='font-size:1.3rem; color:#64748B;'>→</div>
                        <div>
                            <div class='fin-title'>Simulated Risk</div>
                            <div style='font-size:1.55rem; font-weight:800; color:{sim_col};'>{sim_prob*100:.1f}%</div>
                        </div>
                        <div style='text-align:right;'>
                            <div class='fin-title'>Impact</div>
                            <div style='font-size:1.25rem; font-weight:800; color:{delta_col};'>{sim_delta_pp:+.1f} pp</div>
                        </div>
                    </div>
                    <div style='border-top:1px solid #1E293B; margin-top:10px; padding-top:8px; display:flex; justify-content:space-between; font-size:0.82rem; color:#CBD5E1; flex-wrap:wrap; gap:8px;'>
                        <span>12-Mo Rev Saved: <b style='color:#86EFAC;'>${rev_saved_yr:,.0f}</b></span>
                        <span>Est. Net Value (−${offer_cost:,.0f} offer): <b style='color:{"#86EFAC" if net_roi >= 0 else "#FCA5A5"};'>${net_roi:+,.0f}</b></span>
                    </div>
                </div>
                """
            )

            # Mutually exclusive Contract Upgrade radio (no double-check ambiguity)
            if len(contract_options) > 1:
                c_opts_deltas = {}
                c_rows = []
                for opt in contract_options[1:]:
                    mod = dict(inputs)
                    mod["Contract"] = opt
                    c_rows.append(build_feature_row(mod, feature_names, scaler))
                c_probs = model.predict_proba(pd.concat(c_rows, ignore_index=True))[:, 1]
                for opt, p_new in zip(contract_options[1:], c_probs):
                    c_opts_deltas[opt] = (float(p_new) - churn_prob) * 100

                st.radio(
                    "Contract Renewal Offer",
                    contract_options,
                    horizontal=True,
                    key="sim_contract_choice",
                    format_func=lambda x: x if x == "Keep Current" else f"{x} ({c_opts_deltas[x]:+.1f} pp)",
                )

            # Independent addon / billing levers with exact single-change delta pills
            if levers:
                st.caption("Stack additional retention offers (each badge shows its standalone model impact):")
                lever_rows = []
                for lv in levers:
                    mod = dict(inputs)
                    mod.update(lv["changes"])
                    lever_rows.append(build_feature_row(mod, feature_names, scaler))
                single_probs = model.predict_proba(pd.concat(lever_rows, ignore_index=True))[:, 1]

                for lv, p_new in zip(levers, single_probs):
                    d_pp = (float(p_new) - churn_prob) * 100
                    badge_color = "#22C55E" if d_pp < -0.5 else ("#EF4444" if d_pp > 0.5 else "#94A3B8")
                    c_chk, c_tag = st.columns([4.0, 1.35])
                    with c_chk:
                        st.checkbox(lv["label"], key=f"sim_chk_{lv['id']}", help=lv["desc"])
                    with c_tag:
                        render_html(
                            f"<div style='text-align:right; padding-top:6px;'>"
                            f"<span class='badge' style='margin:0; background:{badge_color}20; color:{badge_color}; border:1px solid {badge_color};'>"
                            f"{d_pp:+.1f} pp</span></div>"
                        )

            if selected_changes:
                b_apply, b_reset = st.columns([2.0, 1.0])
                with b_apply:
                    st.button(
                        "Apply Changes to Profile",
                        on_click=apply_simulation_callback,
                        args=(selected_changes,),
                        use_container_width=True,
                    )
                with b_reset:
                    st.button(
                        "Reset",
                        on_click=reset_sim_callback,
                        use_container_width=True,
                    )

    st.divider()
    st.markdown("#### Local Driver Sensitivity — What Moves This Customer's Risk?")
    st.caption(
        "Exact change in predicted churn probability (percentage points) when flipping one factor from the current account."
    )
    sens_df = compute_sensitivity(inputs, churn_prob)
    sens_chart = (
        alt.Chart(alt.Data(values=sens_df.to_dict(orient="records")))
        .mark_bar(cornerRadiusEnd=4, height=18)
        .encode(
            y=alt.Y("Change:N", sort=alt.EncodingSortField(field="DeltaPP", order="ascending"), title=None),
            x=alt.X("DeltaPP:Q", title="Change in Churn Probability (percentage points)"),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=["Lowers Risk", "Raises Risk"], range=["#22C55E", "#EF4444"]),
                legend=alt.Legend(title=None),
            ),
            tooltip=[
                alt.Tooltip("Change:N", title="Factor Flip"),
                alt.Tooltip("NewProbPct:Q", title="New Risk (%)", format=".2f"),
                alt.Tooltip("DeltaPP:Q", title="Delta (pp)", format="+.2f"),
            ],
        )
        .properties(height=max(260, len(sens_df) * 30))
    )
    zero_rule = alt.Chart(alt.Data(values=[{"x": 0}])).mark_rule(color="#94A3B8", strokeWidth=1.5).encode(x="x:Q")
    st.altair_chart(style_altair(sens_chart + zero_rule), use_container_width=True)

    with st.expander("Inspect Encoded & Scaled Feature Vector (23 Columns)"):
        st.dataframe(input_df.T.rename(columns={0: "Model Input Value"}), use_container_width=True, height=320)


# ============================ TAB 2: THRESHOLD LAB ==========================
with tab_thr:
    st.markdown("#### Decision Threshold Optimization Lab")
    if clean_df is None:
        st.info("Place `telco_cleaned.csv` in this folder to unlock live threshold optimization.")
    else:
        st.caption(
            f"Evaluates `{active_model_name}` across cutoffs on the stratified 20% holdout split "
            "(`test_size=0.2, random_state=42, stratify=y`, n = 1,407). Drag **Decision Threshold** in the sidebar to see live updates."
        )
        y_true_t, y_prob_t = get_test_split_eval(model, scaler, feature_names, clean_df)

        sweep_rows = []
        for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
            yp = (y_prob_t >= t).astype(int)
            sweep_rows.extend([
                {"Threshold": float(t), "Metric": "Precision", "Score": round(precision_score(y_true_t, yp, zero_division=0), 4)},
                {"Threshold": float(t), "Metric": "Recall", "Score": round(recall_score(y_true_t, yp, zero_division=0), 4)},
                {"Threshold": float(t), "Metric": "F1-Score", "Score": round(f1_score(y_true_t, yp, zero_division=0), 4)},
                {"Threshold": float(t), "Metric": "Accuracy", "Score": round(accuracy_score(y_true_t, yp), 4)},
            ])

        yp_cur = (y_prob_t >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_t, yp_cur).ravel()
        t1, t2, t3, t4, t5 = st.columns(5)
        t1.metric("Cutoff", f"{threshold*100:.0f}%")
        t2.metric("Accuracy", f"{accuracy_score(y_true_t, yp_cur):.4f}")
        t3.metric("Precision", f"{precision_score(y_true_t, yp_cur, zero_division=0):.4f}")
        t4.metric("Recall", f"{recall_score(y_true_t, yp_cur, zero_division=0):.4f}")
        t5.metric("F1-Score", f"{f1_score(y_true_t, yp_cur, zero_division=0):.4f}")

        c_curve, c_cm = st.columns([1.4, 1.0], gap="large")
        with c_curve:
            line_chart = (
                alt.Chart(alt.Data(values=sweep_rows))
                .mark_line(point=True, strokeWidth=2.5)
                .encode(
                    x=alt.X("Threshold:Q", title="Decision Threshold", scale=alt.Scale(domain=[0.1, 0.9])),
                    y=alt.Y("Score:Q", title="Metric Score", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(
                            domain=["Accuracy", "Precision", "Recall", "F1-Score"],
                            range=["#3B82F6", "#F59E0B", "#22C55E", "#FC8019"],
                        ),
                    ),
                    tooltip=["Threshold:Q", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=320)
            )
            thr_rule = alt.Chart(alt.Data(values=[{"x": float(threshold)}])).mark_rule(
                color="#F8FAFC", strokeDash=[5, 4], strokeWidth=2
            ).encode(x="x:Q")
            st.altair_chart(style_altair(line_chart + thr_rule), use_container_width=True)

        with c_cm:
            total_t = len(y_true_t)
            st.markdown(f"##### Confusion Matrix (n = {total_t:,})")
            render_html(
                f"""
                <div class='cm-grid'>
                    <div class='cm-cell' style='background:#0F2A1E; border-color:#166534;'>
                        <div class='cm-lbl'>True Negative (TN)</div>
                        <div class='cm-val'>{tn:,}</div>
                        <div class='cm-sub'>{tn/total_t*100:.1f}% · Correctly Retained</div>
                    </div>
                    <div class='cm-cell' style='background:#33240B; border-color:#92400E;'>
                        <div class='cm-lbl'>False Positive (FP)</div>
                        <div class='cm-val'>{fp:,}</div>
                        <div class='cm-sub'>{fp/total_t*100:.1f}% · Unnecessary Offer</div>
                    </div>
                    <div class='cm-cell' style='background:#3A1616; border-color:#991B1B;'>
                        <div class='cm-lbl'>False Negative (FN)</div>
                        <div class='cm-val'>{fn:,}</div>
                        <div class='cm-sub'>{fn/total_t*100:.1f}% · Missed Churner</div>
                    </div>
                    <div class='cm-cell' style='background:#132B45; border-color:#1D4ED8;'>
                        <div class='cm-lbl'>True Positive (TP)</div>
                        <div class='cm-val'>{tp:,}</div>
                        <div class='cm-sub'>{tp/total_t*100:.1f}% · Caught Churner</div>
                    </div>
                </div>
                """
            )
            st.write("")
            save_rate = st.slider("Assumed Offer Save Rate (%)", 10, 80, 30, 5) / 100.0
            avg_annual_bill = float(clean_df["MonthlyCharges"].mean() * 12.0)
            total_flagged = int(tp + fp)
            est_saved_rev = tp * save_rate * avg_annual_bill
            est_campaign_cost = total_flagged * offer_cost
            est_net = est_saved_rev - est_campaign_cost
            render_html(
                f"""
                <div class='panel-card' style='margin-top:8px; padding:12px 14px;'>
                    <div class='fin-title'>Simulated Campaign Economics</div>
                    <div style='font-size:0.85rem; color:#CBD5E1; margin-top:6px; line-height:1.6;'>
                        Accounts Flagged: <b>{total_flagged:,}</b> ({total_flagged/total_t*100:.1f}% of test base)<br>
                        Est. Revenue Saved ({save_rate*100:.0f}% × ${avg_annual_bill:,.0f}/yr): <b style='color:#86EFAC;'>${est_saved_rev:,.0f}</b><br>
                        Campaign Spend ({total_flagged:,} × ${offer_cost:,.0f}): <b style='color:#FCA5A5;'>−${est_campaign_cost:,.0f}</b><br>
                        Estimated Net Impact: <b style='color:{"#86EFAC" if est_net >= 0 else "#FCA5A5"};'>${est_net:+,.0f}</b>
                    </div>
                </div>
                """
            )


# ============================ TAB 3: BATCH SCORER ===========================
with tab_batch:
    st.markdown("#### Batch Customer Risk Scoring")
    st.caption(
        "Upload a CSV matching the Telco schema to score multiple accounts at once and download a prioritized outreach queue."
    )

    col_up, col_demo = st.columns([2.2, 1.0])
    with col_up:
        uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    with col_demo:
        st.write("")
        run_demo = st.button("Score 50 Sample Customers", use_container_width=True)
        if clean_df is not None:
            sample_csv = clean_df.drop(columns=["Churn"]).head(50).copy()
            sample_csv.insert(0, "customerID", [f"TEL-{1000+i}" for i in range(len(sample_csv))])
            st.download_button(
                "Download Sample CSV",
                data=sample_csv.to_csv(index=False).encode("utf-8"),
                file_name="sample_telco_customers.csv",
                mime="text/csv",
                use_container_width=True,
            )

    batch_source = None
    if uploaded is not None:
        batch_source = pd.read_csv(uploaded)
    elif run_demo and clean_df is not None:
        demo = clean_df.drop(columns=["Churn"]).sample(min(50, len(clean_df)), random_state=42).reset_index(drop=True)
        demo.insert(0, "customerID", [f"TEL-{2000+i}" for i in range(len(demo))])
        batch_source = demo

    if batch_source is not None:
        try:
            X_b, clean_b, ids_b, b_notes = encode_batch_dataframe(batch_source, feature_names, scaler)
            for note in b_notes:
                st.warning(note)
            probs_b = model.predict_proba(X_b)[:, 1]

            scored = pd.DataFrame({
                "customerID": ids_b.values,
                "tenure": clean_b["tenure"].astype(int).values,
                "Contract": clean_b["Contract"].values,
                "InternetService": clean_b["InternetService"].values,
                "PaymentMethod": clean_b["PaymentMethod"].values,
                "MonthlyCharges": clean_b["MonthlyCharges"].round(2).values,
                "Churn_Prob_%": (probs_b * 100).round(2),
                "Annual_Rev_at_Risk": (clean_b["MonthlyCharges"].values * 12.0 * probs_b).round(2),
                "Risk_Tier": [get_risk_tier(p, threshold)[0] for p in probs_b],
                "Recommended_Action": [top_action_label(clean_b.iloc[i]) for i in range(len(clean_b))],
            }).sort_values("Churn_Prob_%", ascending=False).reset_index(drop=True)

            high_cnt = int((scored["Risk_Tier"] == "HIGH RISK").sum())
            bk1, bk2, bk3, bk4 = st.columns(4)
            bk1.metric("Customers Scored", f"{len(scored):,}")
            bk2.metric("High Risk Flagged", f"{high_cnt:,}", f"{high_cnt/len(scored)*100:.1f}%")
            bk3.metric("Avg Churn Prob", f"{scored['Churn_Prob_%'].mean():.1f}%")
            bk4.metric("Total 12-Mo Rev at Risk", f"${scored['Annual_Rev_at_Risk'].sum():,.0f}")

            bins = np.arange(0, 101, 10)
            hist_counts, _ = np.histogram(scored["Churn_Prob_%"].values, bins=bins)
            hist_rows = []
            for i, cnt in enumerate(hist_counts):
                mid = (bins[i] + bins[i + 1]) / 200.0
                hist_rows.append({
                    "Band": f"{bins[i]}–{bins[i+1]}%",
                    "Order": int(i),
                    "Customers": int(cnt),
                    "Risk_Tier": get_risk_tier(mid, threshold)[0],
                })
            hist_chart = (
                alt.Chart(alt.Data(values=hist_rows))
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Band:N", sort=alt.EncodingSortField(field="Order"), title="Predicted Churn Probability Band"),
                    y=alt.Y("Customers:Q", title="Number of Customers"),
                    color=alt.Color(
                        "Risk_Tier:N",
                        scale=alt.Scale(
                            domain=["LOW RISK", "MODERATE RISK", "HIGH RISK"],
                            range=["#22C55E", "#F59E0B", "#EF4444"],
                        ),
                        legend=alt.Legend(title=None),
                    ),
                    tooltip=["Band:N", "Customers:Q", "Risk_Tier:N"],
                )
                .properties(height=250)
            )
            st.altair_chart(style_altair(hist_chart), use_container_width=True)

            tier_filter = st.radio(
                "Filter Outreach Queue",
                ["ALL", "HIGH RISK", "MODERATE RISK", "LOW RISK"],
                horizontal=True,
            )
            view_df = scored if tier_filter == "ALL" else scored[scored["Risk_Tier"] == tier_filter]
            st.dataframe(view_df, use_container_width=True, hide_index=True, height=340)

            st.download_button(
                "Download Scored Outreach CSV",
                data=view_df.to_csv(index=False).encode("utf-8"),
                file_name="telco_churn_scored_batch.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Could not score CSV: {e}")


# ========================== TAB 4: INSIGHTS & REPORTS =======================
with tab_insights:
    c_mod, c_coh = st.columns([1.0, 1.15], gap="large")

    with c_mod:
        st.markdown("#### Model Performance Comparison")
        if comp_df is not None:
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"] if c in comp_df.columns]
            melted = comp_df.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")
            comp_chart = (
                alt.Chart(alt.Data(values=melted.to_dict(orient="records")))
                .mark_line(point=alt.OverlayMarkDef(size=75), strokeWidth=2.6)
                .encode(
                    x=alt.X("Metric:N", sort=metric_cols, title=None),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.35, 0.95]), title="Score"),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(range=["#FC8019", "#3B82F6", "#22C55E", "#A855F7"]),
                        legend=alt.Legend(title=None),
                    ),
                    tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=280)
            )
            st.altair_chart(style_altair(comp_chart), use_container_width=True)
        else:
            st.info("Place `model_comparison.csv` in this folder to view model metrics.")

    with c_coh:
        st.markdown("#### Interactive Cohort Churn Explorer")
        if clean_df is not None:
            cat_options = [c for c in clean_df.columns if c not in ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
            selected_cat = st.selectbox(
                "Inspect Churn Rate By",
                cat_options,
                index=cat_options.index("Contract") if "Contract" in cat_options else 0,
            )
            cdf = clean_df.copy()
            if selected_cat == "SeniorCitizen":
                cdf[selected_cat] = cdf[selected_cat].map({0: "No", 1: "Yes"})
            ct = pd.crosstab(cdf[selected_cat], cdf["Churn"])
            ct["Total"] = ct.get("No", 0) + ct.get("Yes", 0)
            ct["Churned"] = ct.get("Yes", 0)
            ct["ChurnRatePct"] = (ct["Churned"] / ct["Total"] * 100).round(2)
            ct = ct.reset_index().rename(columns={selected_cat: "Category"}).sort_values("ChurnRatePct", ascending=False)

            coh_bar = (
                alt.Chart(alt.Data(values=ct[["Category", "Total", "Churned", "ChurnRatePct"]].to_dict(orient="records")))
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Category:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-15)),
                    y=alt.Y("ChurnRatePct:Q", title="Churn Rate (%)"),
                    color=alt.condition(
                        alt.datum.ChurnRatePct >= BASELINE_CHURN * 100,
                        alt.value("#EF4444"),
                        alt.value("#22C55E"),
                    ),
                    tooltip=[
                        "Category:N",
                        alt.Tooltip("Total:Q", format=","),
                        alt.Tooltip("Churned:Q", format=","),
                        alt.Tooltip("ChurnRatePct:Q", title="Churn Rate (%)", format=".2f"),
                    ],
                )
                .properties(height=280)
            )
            avg_rule = alt.Chart(alt.Data(values=[{"y": round(BASELINE_CHURN * 100, 2)}])).mark_rule(
                color="#FC8019", strokeDash=[5, 4], strokeWidth=2
            ).encode(y="y:Q")
            st.altair_chart(style_altair(coh_bar + avg_rule), use_container_width=True)
            st.dataframe(
                ct[["Category", "Total", "Churned", "ChurnRatePct"]].rename(columns={"ChurnRatePct": "Churn Rate (%)"}),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Place `telco_cleaned.csv` in this folder to unlock cohort exploration.")

    st.divider()
    st.markdown("#### Saved Report Figures")
    chart_files = [
        ("Target Variable Distribution (Step 8)", "eda_churn_distribution.png"),
        ("Numeric Distributions vs. Churn (Step 9)", "eda_numeric_vs_churn.png"),
        ("Top 6 Categorical Features vs. Churn (Step 10)", "eda_categorical_vs_churn.png"),
        ("Correlation Heatmap (Step 11)", "eda_correlation_heatmap.png"),
        ("Class Balancing Check (Step 13)", "class_balancing_check.png"),
        ("ROC Curve Comparison (Step 15)", "eval_roc_curves.png"),
        ("Confusion Matrices (Step 15)", "eval_confusion_matrices.png"),
        ("Feature Importance (Step 16)", "explain_feature_importance.png"),
    ]
    existing_charts = [(t, resolve_file(f)) for t, f in chart_files]
    existing_charts = [(t, p) for t, p in existing_charts if p is not None]
    if existing_charts:
        g1, g2 = st.columns(2)
        for i, (title, fname) in enumerate(existing_charts):
            with (g1 if i % 2 == 0 else g2):
                with st.expander(title):
                    st.image(fname, use_container_width=True)
    else:
        st.info("No saved report PNGs detected in the current working directory.")
