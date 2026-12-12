"""
Kidney Waitlist Risk & Allocation Interactive Demo
Break Through Tech AI Studio · Healthcare 1C · MediMate Foundation
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & Page Config
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
EVAL_OUTPUT_DIR = ROOT_DIR / "evaluations" / "evaluation_outputs"
MODEL_DIR = ROOT_DIR / "models"

st.set_page_config(
    page_title="Kidney Waitlist Triage Demo | Healthcare 1C",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 1.5rem; max-width: 1220px; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #D5E3E8;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 1px 3px rgba(22, 50, 79, 0.05);
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #4A6572;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #16324F;
        line-height: 1.2;
    }
    .kpi-delta {
        font-size: 0.80rem;
        color: #00897B;
        margin-top: 0.2rem;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_artifacts() -> dict:
    """Load compact precomputed curves, thresholds, and fairness slices."""
    with open(EVAL_OUTPUT_DIR / "streamlit_bundle.json", encoding="utf-8") as f:
        bundle = json.load(f)
    fairness_df = pd.read_csv(EVAL_OUTPUT_DIR / "subgroup_fairness_audit_results.csv")
    return {"bundle": bundle, "fairness_df": fairness_df}


@st.cache_resource(show_spinner=False)
def load_models() -> dict:
    """Load trained Random Forest B & Logistic Regression B pipelines."""
    with open(MODEL_DIR / "random_forest_baseline_b_metadata.json", encoding="utf-8") as f:
        meta_rfb = json.load(f)
    with open(MODEL_DIR / "random_forest_baseline_b_best.pkl", "rb") as f:
        rf_b = pickle.load(f)

    with open(MODEL_DIR / "logistic_regression_baseline_b_metadata.json", encoding="utf-8") as f:
        meta_lrb = json.load(f)
    with open(MODEL_DIR / "logistic_regression_baseline_b_best.pkl", "rb") as f:
        lr_b = pickle.load(f)
    step = lr_b.named_steps.get("logistic") if hasattr(lr_b, "named_steps") else None
    if step is not None and not hasattr(step, "multi_class"):
        step.multi_class = "auto"

    return {"rf_b": rf_b, "meta_rfb": meta_rfb, "lr_b": lr_b, "meta_lrb": meta_lrb}


def render_kpi(label: str, value: str, delta: str = "", value_color: str = "#16324F") -> None:
    """Render a compact styled KPI card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color: {value_color};">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def map_func_status_ordinal(pct: float, edges: list[float]) -> float:
    """Map raw functional status percent (40-100) to ordinal 0-6."""
    clipped = float(np.clip(pct, 40.0, 100.0))
    for idx in range(len(edges) - 1):
        if clipped <= edges[idx + 1]:
            return float(idx)
    return 6.0


def build_feature_vector(
    bundle: dict,
    feature_columns: list[str],
    *,
    age_years: float,
    bmi: float,
    on_dialysis: bool,
    dialysis_years: float,
    func_status_pct: float,
    cpra_bucket: int,
    abo: str,
    init_stat: str,
    gender: str,
    ethcat: str,
    region: str,
) -> pd.DataFrame:
    """Construct an exact 51-feature standardized vector matching Healthcare1C preprocessing."""
    sp = bundle["scaler_params"]
    row = {col: 0.0 for col in feature_columns}

    age_clipped = float(np.clip(age_years, sp["INIT_AGE_MIN"], sp["INIT_AGE_MAX"]))
    age_log = float(np.log(sp["INIT_AGE_K"] - age_clipped))
    row["INIT_AGE"] = (age_log - sp["INIT_AGE_LOG_MEAN"]) / sp["INIT_AGE_LOG_STD"]

    bmi_clipped = float(np.clip(bmi, sp["BMI_MIN"], sp["BMI_MAX"]))
    row["BMI_TCR_CLEAN"] = (bmi_clipped - sp["BMI_MEAN"]) / sp["BMI_STD"]

    dial_val = float(np.clip(dialysis_years if on_dialysis else 0.0, 0.0, sp["DIAL_MAX"]))
    row["dialysis_at_listing"] = 1.0 if on_dialysis else 0.0
    row["dialysis_years_at_listing"] = (float(np.log1p(dial_val)) - sp["DIAL_LOG_MEAN"]) / sp["DIAL_LOG_STD"]

    row["INIT_CPRA_CLEAN_MAPPED"] = float(cpra_bucket)
    row["FUNC_STATUS_PERCENT_MAPPED"] = map_func_status_ordinal(func_status_pct, sp["FUNC_BIN_EDGES"])
    row["FUNC_STATUS_SCALE_adult_karnofsky"] = 1.0

    if f"ABO_{abo}" in row:
        row[f"ABO_{abo}"] = 1.0
    if f"INIT_STAT_{init_stat}" in row:
        row[f"INIT_STAT_{init_stat}"] = 1.0

    if abo in {"B", "O"}:
        row["A2A2B_STATUS_not_eligible"] = 1.0
    else:
        row["A2A2B_STATUS_not_applicable"] = 1.0

    if f"GENDER_{gender}" in row:
        row[f"GENDER_{gender}"] = 1.0
    if f"ETHCAT_{ethcat}" in row:
        row[f"ETHCAT_{ethcat}"] = 1.0
    if f"REGION_{region}" in row:
        row[f"REGION_{region}"] = 1.0

    return pd.DataFrame([row], columns=feature_columns)


# ---------------------------------------------------------------------------
# App Header & Tabs
# ---------------------------------------------------------------------------
data = load_artifacts()
bundle = data["bundle"]
fairness_df = data["fairness_df"]

st.title("🫀 Kidney Waitlist Triage Demo")
st.caption("Random Forest Baseline B (ROC-AUC 0.7001) + Cox PH Survival (C-Index 0.6731) · Research Decision-Support Prototype")

tab_sim, tab_thresh, tab_fair = st.tabs(
    ["Live Candidate Triage", "Threshold Explorer", "Fairness Check"]
)

# ---------------------------------------------------------------------------
# TAB 1: Live Candidate Triage Demo
# ---------------------------------------------------------------------------
with tab_sim:
    models = load_models()
    rf_b = models["rf_b"]
    lr_b = models["lr_b"]
    feature_cols = models["meta_rfb"]["feature_columns"]

    # Sample patient presets for instant demo switching
    presets = {
        "Low Risk": dict(age=34, bmi=24.0, on_dial=False, dial_yrs=0.0, func=95, cpra=0, abo="A", stat="4010"),
        "Yellow Alert (Moderate)": dict(age=58, bmi=29.5, on_dial=True, dial_yrs=2.0, func=70, cpra=1, abo="O", stat="4010"),
        "Red Alert (High Risk)": dict(age=72, bmi=34.0, on_dial=True, dial_yrs=4.5, func=50, cpra=3, abo="O", stat="4099"),
    }

    if "sim_age" not in st.session_state:
        d = presets["Yellow Alert (Moderate)"]
        st.session_state.update(
            sim_age=d["age"],
            sim_bmi=d["bmi"],
            sim_on_dial=d["on_dial"],
            sim_dial_yrs=d["dial_yrs"],
            sim_func=d["func"],
            sim_cpra=d["cpra"],
            sim_abo=d["abo"],
            sim_stat=d["stat"],
        )

    p_cols = st.columns([1.2, 1, 1, 1])
    p_cols[0].markdown("**Try a sample candidate:**")
    for idx, (pname, pvals) in enumerate(presets.items(), start=1):
        if p_cols[idx].button(pname, width="stretch"):
            st.session_state.update(
                sim_age=pvals["age"],
                sim_bmi=pvals["bmi"],
                sim_on_dial=pvals["on_dial"],
                sim_dial_yrs=pvals["dial_yrs"],
                sim_func=pvals["func"],
                sim_cpra=pvals["cpra"],
                sim_abo=pvals["abo"],
                sim_stat=pvals["stat"],
            )

    col_in, col_out = st.columns([1.0, 1.45], gap="large")

    with col_in:
        age_years = st.slider("Age at Listing (Years)", 18, 85, key="sim_age")
        c_a, c_b = st.columns(2)
        with c_a:
            bmi = st.slider("BMI (kg/m²)", 15.0, 45.0, step=0.5, key="sim_bmi")
            on_dialysis = st.checkbox("On Dialysis", key="sim_on_dial")
        with c_b:
            func_pct = st.slider("Functional Status (%)", 40, 100, step=5, key="sim_func")
            dialysis_years = st.slider(
                "Dialysis Years", 0.0, 6.0, step=0.25, key="sim_dial_yrs", disabled=not on_dialysis
            )

        c_c, c_d = st.columns(2)
        with c_c:
            cpra_bucket = st.selectbox(
                "cPRA Sensitization",
                [0, 1, 2, 3],
                format_func=lambda x: {0: "0% (Zero)", 1: "1–20% (Moderate)", 2: "21–80% (High)", 3: "81–100% (Very High)"}[x],
                key="sim_cpra",
            )
            abo = st.selectbox("Blood Type", ["O", "A", "A1", "A2", "B", "AB", "A1B", "A2B"], key="sim_abo")
        with c_d:
            init_stat = st.selectbox("Status Code", ["4010", "4020", "4050", "4060", "4099"], key="sim_stat")
            with st.expander("Demographics (Optional)"):
                gender = st.selectbox("Gender", ["M", "F"])
                eth_map = {"White": "1", "Black": "2", "Hispanic": "4", "Asian": "5", "Other": "9"}
                eth_label = st.selectbox("Ethnicity", list(eth_map.keys()))
                region = st.selectbox("OPTN Region", [str(i) for i in range(1, 12)], index=4)

    X_sim = build_feature_vector(
        bundle,
        feature_cols,
        age_years=age_years,
        bmi=bmi,
        on_dialysis=on_dialysis,
        dialysis_years=dialysis_years,
        func_status_pct=func_pct,
        cpra_bucket=cpra_bucket,
        abo=abo,
        init_stat=init_stat,
        gender=gender,
        ethcat=eth_map[eth_label],
        region=region,
    )

    p_rf = float(rf_b.predict_proba(X_sim[models["meta_rfb"]["feature_columns"]])[0, 1])
    p_lr = float(lr_b.predict_proba(X_sim[models["meta_lrb"]["feature_columns"]])[0, 1])

    if p_rf >= 0.08:
        tier_badge, tier_color, tier_sub = "RED ALERT", "#DC2626", "Tier 2 (≥ 8.0%): Expedited surgical review"
    elif p_rf >= 0.04:
        tier_badge, tier_color, tier_sub = "YELLOW ALERT", "#D97706", "Tier 1 (4.0–7.9%): Proactive care outreach"
    else:
        tier_badge, tier_color, tier_sub = "GREEN", "#00897B", "Routine (< 4.0%): Standard follow-up"

    cox = bundle["cox_model"]
    lp = sum(cox["coefs"][feat] * (float(X_sim[feat].iloc[0]) - cox["means"][feat]) for feat in cox["features"])
    hr = float(np.exp(lp))
    s_pred = np.array(cox["baseline_survival"]) ** hr
    t_grid = np.array(cox["time_grid"])
    s_3yr = float(np.interp(1095, t_grid, s_pred))
    s_5yr = float(np.interp(1825, t_grid, s_pred))

    with col_out:
        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi("1-Yr Adverse Risk", f"{p_rf:.2%}", f"LogReg: {p_lr:.2%} | Base: 4.00%")
        with m2:
            render_kpi("Triage Tier", tier_badge, tier_sub, value_color=tier_color)
        with m3:
            render_kpi("3-Yr Survival", f"{s_3yr:.1%}", f"5-Yr: {s_5yr:.1%} | Hazard: {hr:.2f}×")

        fig_sim = go.Figure()
        km_colors = {
            "Low Risk (<33rd pct)": "rgba(22, 163, 74, 0.35)",
            "Moderate Risk (33rd-66th pct)": "rgba(234, 88, 12, 0.35)",
            "High Risk (>66th pct)": "rgba(220, 38, 38, 0.35)",
        }
        for tname, kdata in bundle["km_curves"].items():
            fig_sim.add_trace(
                go.Scatter(
                    x=kdata["days"],
                    y=kdata["survival"],
                    name=tname,
                    line=dict(color=km_colors[tname], width=2, dash="dash"),
                )
            )
        fig_sim.add_trace(
            go.Scatter(
                x=t_grid,
                y=s_pred,
                name="This Candidate",
                line=dict(color="#16324F", width=4),
            )
        )
        fig_sim.update_layout(
            title="Projected Waitlist Survival Trajectory (Cox PH)",
            xaxis_title="Days on Waitlist",
            yaxis_title="Survival Probability",
            yaxis_range=[0.45, 1.02],
            height=360,
            margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_sim, width="stretch")


# ---------------------------------------------------------------------------
# TAB 2: Threshold Explorer
# ---------------------------------------------------------------------------
with tab_thresh:
    rf_sweep = pd.DataFrame(bundle["threshold_sweep"]["RF Baseline B"])
    available_thresholds = rf_sweep["threshold"].tolist()

    if "selected_thresh" not in st.session_state:
        st.session_state.selected_thresh = 0.04

    pcols = st.columns(4)
    for col, (label, val) in zip(
        pcols,
        [
            ("Screening (0.04)", 0.04),
            ("LogReg F1 (0.07)", 0.07),
            ("RF Escalation (0.08)", 0.08),
            ("Default Cutoff (0.50)", 0.50),
        ],
    ):
        if col.button(label, width="stretch"):
            st.session_state.selected_thresh = val

    chosen_t = st.select_slider(
        "Decision Threshold (τ) — Evaluated on 87,978 Held-Out Candidates",
        options=available_thresholds,
        value=min(available_thresholds, key=lambda x: abs(x - st.session_state.selected_thresh)),
    )
    st.session_state.selected_thresh = chosen_t
    row = rf_sweep.loc[rf_sweep["threshold"] == chosen_t].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Caught (TP)", f"{int(row['tp']):,} / 3,517", f"Recall: {row['recall']:.1%}")
    with k2:
        render_kpi("Missed Deaths (FN)", f"{int(row['fn']):,}", f"FNR: {row['fnr']:.1%}")
    with k3:
        render_kpi("False Alarms (FP)", f"{int(row['fp']):,}", f"FPR: {row['fpr']:.1%}")
    with k4:
        render_kpi("Precision / F1", f"{row['precision']:.1%}", f"F1: {row['f1']:.4f}")

    c_cm, c_tr = st.columns([1.0, 1.4])
    with c_cm:
        cm_z = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
        cm_text = [
            [f"TN<br><b>{int(row['tn']):,}</b>", f"FP<br><b>{int(row['fp']):,}</b>"],
            [f"FN<br><b>{int(row['fn']):,}</b>", f"TP<br><b>{int(row['tp']):,}</b>"],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_z,
                x=["Pred Stable", "Pred Adverse"],
                y=["Actual Stable", "Actual Adverse"],
                text=cm_text,
                texttemplate="%{text}",
                colorscale="Teal",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            title=f"RF Baseline B Matrix (τ = {chosen_t:.3f})",
            yaxis_autorange="reversed",
            height=350,
            margin=dict(l=10, r=10, t=45, b=10),
        )
        st.plotly_chart(fig_cm, width="stretch")

    with c_tr:
        fig_sw = go.Figure()
        fig_sw.add_trace(go.Scatter(x=rf_sweep["threshold"], y=rf_sweep["recall"] * 100, name="Recall (%)", line=dict(color="#00897B", width=3)))
        fig_sw.add_trace(go.Scatter(x=rf_sweep["threshold"], y=rf_sweep["precision"] * 100, name="Precision (%)", line=dict(color="#2563EB", width=2.5)))
        fig_sw.add_trace(go.Scatter(x=rf_sweep["threshold"], y=rf_sweep["fpr"] * 100, name="False Alarm Rate (%)", line=dict(color="#E11D48", width=2, dash="dash")))
        fig_sw.add_vline(x=chosen_t, line_color="#16324F", line_width=2, line_dash="dot")
        fig_sw.update_layout(
            title="Sensitivity vs. False-Alarm Trade-Off",
            xaxis_title="Threshold (τ)",
            yaxis_title="Rate (%)",
            height=350,
            margin=dict(l=10, r=10, t=45, b=10),
        )
        st.plotly_chart(fig_sw, width="stretch")


# ---------------------------------------------------------------------------
# TAB 3: Fairness Check
# ---------------------------------------------------------------------------
with tab_fair:
    selected_cat = st.selectbox(
        "Subgroup Dimension (RF Baseline B at τ = 0.04)",
        ["All Categories"] + fairness_df["Category"].unique().tolist(),
    )
    view_df = fairness_df if selected_cat == "All Categories" else fairness_df[fairness_df["Category"] == selected_cat]

    col_a, col_b = st.columns(2)
    with col_a:
        fig_auc = px.bar(
            view_df,
            x="Subgroup",
            y="ROC-AUC",
            color="Category",
            title="ROC-AUC Parity (±0.05 Target Band)",
            text=view_df["ROC-AUC"].map(lambda v: f"{v:.3f}"),
        )
        fig_auc.add_hrect(y0=0.6501, y1=0.7501, fillcolor="#22C55E", opacity=0.14, line_width=0)
        fig_auc.add_hline(y=0.7001, line_color="#00897B", line_width=2)
        fig_auc.update_layout(yaxis_range=[0.55, 0.80], height=390, xaxis_tickangle=-25, showlegend=False)
        st.plotly_chart(fig_auc, width="stretch")

    with col_b:
        err_melt = view_df.melt(
            id_vars=["Category", "Subgroup"],
            value_vars=["FPR (False Alarm)", "FNR (Missed Sick)"],
            var_name="Error Type",
            value_name="Rate",
        )
        err_melt["Rate (%)"] = err_melt["Rate"] * 100
        fig_err = px.bar(
            err_melt,
            x="Subgroup",
            y="Rate (%)",
            color="Error Type",
            barmode="group",
            color_discrete_map={"FPR (False Alarm)": "#EC4899", "FNR (Missed Sick)": "#6366F1"},
            title="False Alarm (FPR) vs. Missed Sick (FNR)",
        )
        fig_err.update_layout(height=390, xaxis_tickangle=-25)
        st.plotly_chart(fig_err, width="stretch")
