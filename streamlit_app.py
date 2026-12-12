"""
Kidney Transplant Waitlist Outcomes & Allocation Risk Engine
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
    page_title="Kidney Waitlist Risk & Allocation Engine | Healthcare 1C",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom CSS for crisp KPI cards & clinical alerts
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-delta {
        font-size: 0.82rem;
        color: #0F766E;
        margin-top: 0.25rem;
        font-weight: 500;
    }
    .banner-note {
        background: #F0FDFA;
        border-left: 4px solid #0F766E;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        color: #134E4A;
        margin-bottom: 1rem;
    }
    .banner-warn {
        background: #FFFBEB;
        border-left: 4px solid #D97706;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        color: #78350F;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_artifacts() -> dict:
    """Load precomputed evaluation metrics, fairness audit, and curve data."""
    with open(EVAL_OUTPUT_DIR / "streamlit_bundle.json", encoding="utf-8") as f:
        bundle = json.load(f)
    benchmark_df = pd.read_csv(EVAL_OUTPUT_DIR / "master_model_comparison_benchmark.csv")
    fairness_df = pd.read_csv(EVAL_OUTPUT_DIR / "subgroup_fairness_audit_results.csv")
    return {
        "bundle": bundle,
        "benchmark_df": benchmark_df,
        "fairness_df": fairness_df,
    }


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

    return {
        "rf_b": rf_b,
        "meta_rfb": meta_rfb,
        "lr_b": lr_b,
        "meta_lrb": meta_lrb,
    }


def render_kpi(label: str, value: str, delta: str = "") -> None:
    """Render a compact styled KPI card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def map_func_status_ordinal(pct: float, edges: list[float]) -> float:
    """Map raw Karnofsky/Lansky functional status percent (40-100) to ordinal 0-6."""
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
    func_scale: str,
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

    # 1. Continuous & reflect-log transforms (exact match to Healthcare1C.ipynb)
    age_clipped = float(np.clip(age_years, sp["INIT_AGE_MIN"], sp["INIT_AGE_MAX"]))
    age_log = float(np.log(sp["INIT_AGE_K"] - age_clipped))
    row["INIT_AGE"] = (age_log - sp["INIT_AGE_LOG_MEAN"]) / sp["INIT_AGE_LOG_STD"]

    bmi_clipped = float(np.clip(bmi, sp["BMI_MIN"], sp["BMI_MAX"]))
    row["BMI_TCR_CLEAN"] = (bmi_clipped - sp["BMI_MEAN"]) / sp["BMI_STD"]

    dial_val = float(np.clip(dialysis_years if on_dialysis else 0.0, 0.0, sp["DIAL_MAX"]))
    dial_log = float(np.log1p(dial_val))
    row["dialysis_at_listing"] = 1.0 if on_dialysis else 0.0
    row["dialysis_years_at_listing"] = (dial_log - sp["DIAL_LOG_MEAN"]) / sp["DIAL_LOG_STD"]

    # 2. Ordinal clinical scores
    row["INIT_CPRA_CLEAN_MAPPED"] = float(cpra_bucket)
    row["FUNC_STATUS_PERCENT_MAPPED"] = map_func_status_ordinal(func_status_pct, sp["FUNC_BIN_EDGES"])

    # 3. One-hot clinical & demographic indicators
    if f"ABO_{abo}" in row:
        row[f"ABO_{abo}"] = 1.0
    if f"INIT_STAT_{init_stat}" in row:
        row[f"INIT_STAT_{init_stat}"] = 1.0

    # A2/A2B eligibility default aligned with blood type
    if abo in {"B", "O"}:
        row["A2A2B_STATUS_not_eligible"] = 1.0
    else:
        row["A2A2B_STATUS_not_applicable"] = 1.0

    if f"FUNC_STATUS_SCALE_{func_scale}" in row:
        row[f"FUNC_STATUS_SCALE_{func_scale}"] = 1.0
    if f"GENDER_{gender}" in row:
        row[f"GENDER_{gender}"] = 1.0
    if f"ETHCAT_{ethcat}" in row:
        row[f"ETHCAT_{ethcat}"] = 1.0
    if f"REGION_{region}" in row:
        row[f"REGION_{region}"] = 1.0

    return pd.DataFrame([row], columns=feature_columns)


# ---------------------------------------------------------------------------
# App Header & Sidebar Navigation
# ---------------------------------------------------------------------------
data = load_artifacts()
bundle = data["bundle"]
benchmark_df = data["benchmark_df"]
fairness_df = data["fairness_df"]

with st.sidebar:
    st.markdown("### 🫀 Healthcare 1C")
    st.caption("Organ Transplant Waitlist Outcomes & Allocation Decision Support")
    page = st.radio(
        "Navigate Dashboard",
        [
            "Executive Overview",
            "Model Comparison & Curves",
            "Interactive Threshold Lab",
            "Subgroup Fairness Audit",
            "Candidate Risk Simulator",
        ],
    )
    st.divider()
    st.markdown(
        """
        **Cohort Scope**
        - Total records: `439,887`
        - Held-out test: `87,978` (20%)
        - 1-yr adverse rate: `4.00%` (`3,517`)

        **Winning Architecture**
        - Primary Triage: **RF Baseline B** (`AUC 0.7001`)
        - Survival Navigator: **Cox PH** (`C-Index 0.6731`)
        """
    )
    st.caption("Research prototype — not cleared for standalone clinical allocation.")


# ---------------------------------------------------------------------------
# PAGE 1: Executive Overview
# ---------------------------------------------------------------------------
if page == "Executive Overview":
    st.title("Organ Transplant Waitlist Risk & Allocation Engine")
    st.markdown(
        "**Model Comparison, Algorithmic Fairness Audit & Winning Model Decision** · "
        "Break Through Tech AI Studio / MediMate Foundation"
    )

    st.markdown(
        """
        <div class="banner-note">
        <strong>Winning Decision:</strong> We select <strong>Random Forest Baseline B</strong>
        (51 clinical + demographic features, calibrated at a two-tier <strong>0.04 / 0.08</strong> cutoff)
        as the primary 1-year adverse event triage classifier, paired with a
        <strong>Cox Proportional Hazards</strong> model for longitudinal waitlist survival trajectories.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Winning ROC-AUC", "0.7001", "RF Baseline B (+0.0167 vs LogReg)")
    with c2:
        render_kpi("Winning PR-AUC", "0.1070", "+25.1% vs LogReg (2.7× baseline)")
    with c3:
        render_kpi("Calibration (Brier)", "0.0373", "PASSED (Target ≤ 0.1800)")
    with c4:
        render_kpi("Survival C-Index", "0.6731", "Cox PH (handles right-censoring)")

    st.markdown("### Side-by-Side Master Model Comparison")
    st.dataframe(benchmark_df, width='stretch', hide_index=True)

    st.markdown("### Two-Tier Clinical Decision Architecture")
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown(
            """
            **Tier 1 — Primary Early-Warning Triage (Random Forest Baseline B)**
            - **Green (`p < 0.04`):** Routine annual surveillance (~60.5% of waitlist).
            - **Yellow Alert (`0.04 ≤ p < 0.08`):** Prevalence-matched early screening. At `τ = 0.04`, catches **`67.4%` (2,371 of 3,517)** of deteriorating candidates with 326 fewer false alarms than Logistic Regression.
            - **Red Alert (`p ≥ 0.08`):** Train-locked F1 peak escalation (`F1 = 0.1626`). Precision doubles to **`12.91%`** while cutting false alarms by **`84%`**.
            """
        )
    with col_right:
        st.markdown(
            """
            **Tier 2 — Longitudinal Survival Navigator (Cox PH)**
            - Accounts for **right-censoring** (candidates still waiting) and **competing transplant events** beyond the fixed 365-day binary cutoff.
            - Stratifies test candidates into distinct risk trajectories over 2,000+ days (`>90%` vs `~80%` vs `<65%` 3-year survival).
            - Empowers nephrologists and candidates during living-donor counseling and marginal organ offer reviews.
            """
        )

    st.markdown(
        """
        <div class="banner-warn">
        <strong>Clinical & Equity Guardrail:</strong> Because `ROC-AUC` (`0.7001`) and `PR-AUC` (`0.1070`) remain below stretch targets
        (`≥ 0.78` / `≥ 0.65`) and subgroup error rates vary by age and race, this system must operate strictly as an
        <strong>inclusionary care-coordination alert</strong> — never as an exclusionary gate to deny or deprioritize transplant access.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 2: Model Comparison & Curves
# ---------------------------------------------------------------------------
elif page == "Model Comparison & Curves":
    st.title("Comparative Performance & Survival Trajectories")
    st.caption("Interactive evaluation across all 87,978 held-out test candidates (3,517 adverse events / 4.00% prevalence).")

    colors = {
        "LogReg Baseline A": "#93C5FD",
        "LogReg Baseline B": "#1D4ED8",
        "RF Baseline A": "#86EFAC",
        "RF Baseline B (Winner)": "#0F766E",
    }
    dashes = {
        "LogReg Baseline A": "dash",
        "LogReg Baseline B": "solid",
        "RF Baseline A": "dashdot",
        "RF Baseline B (Winner)": "solid",
    }

    tab_curves, tab_km, tab_cal = st.tabs(
        ["ROC & Precision-Recall Curves", "Kaplan-Meier Survival Tiers", "Calibration & Top Risk Factors"]
    )

    with tab_curves:
        col1, col2 = st.columns(2)
        with col1:
            fig_roc = go.Figure()
            for name, cdata in bundle["curves"].items():
                auc_val = {
                    "LogReg Baseline A": 0.6779,
                    "LogReg Baseline B": 0.6834,
                    "RF Baseline A": 0.6910,
                    "RF Baseline B (Winner)": 0.7001,
                }[name]
                fig_roc.add_trace(
                    go.Scatter(
                        x=cdata["roc_fpr"],
                        y=cdata["roc_tpr"],
                        name=f"{name} (AUC = {auc_val:.4f})",
                        line=dict(
                            color=colors[name],
                            dash=dashes[name],
                            width=3.2 if "Winner" in name else 2,
                        ),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    name="Chance (AUC = 0.5000)",
                    line=dict(color="#94A3B8", dash="dot", width=1.5),
                )
            )
            fig_roc.add_hline(y=0.78, line_dash="dot", line_color="#D97706", annotation_text="Target ≥ 0.78")
            fig_roc.update_layout(
                title="Overlaid ROC Curves",
                xaxis_title="False Positive Rate (1 - Specificity)",
                yaxis_title="True Positive Rate (Recall)",
                height=440,
                legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_roc, width='stretch')

        with col2:
            fig_pr = go.Figure()
            for name, cdata in bundle["curves"].items():
                pr_val = {
                    "LogReg Baseline A": 0.0809,
                    "LogReg Baseline B": 0.0855,
                    "RF Baseline A": 0.1005,
                    "RF Baseline B (Winner)": 0.1070,
                }[name]
                fig_pr.add_trace(
                    go.Scatter(
                        x=cdata["pr_rec"],
                        y=cdata["pr_prec"],
                        name=f"{name} (PR-AUC = {pr_val:.4f})",
                        line=dict(
                            color=colors[name],
                            dash=dashes[name],
                            width=3.2 if "Winner" in name else 2,
                        ),
                    )
                )
            fig_pr.add_hline(
                y=0.04,
                line_dash="dot",
                line_color="#94A3B8",
                annotation_text="No-Skill Prevalence (4.0%)",
            )
            fig_pr.update_layout(
                title="Overlaid Precision-Recall Curves",
                xaxis_title="Recall (Sensitivity)",
                yaxis_title="Precision (PPV)",
                yaxis_range=[0, 0.45],
                height=440,
                legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98),
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_pr, width='stretch')

    with tab_km:
        fig_km = go.Figure()
        km_colors = {
            "Low Risk (<33rd pct)": "#16A34A",
            "Moderate Risk (33rd-66th pct)": "#EA580C",
            "High Risk (>66th pct)": "#DC2626",
        }
        km_rows = []
        for tier, kdata in bundle["km_curves"].items():
            fig_km.add_trace(
                go.Scatter(
                    x=kdata["days"],
                    y=kdata["survival"],
                    name=tier,
                    line=dict(color=km_colors[tier], width=3),
                )
            )
            km_rows.append(
                {
                    "Risk Tier": tier,
                    "Test Candidates (N)": kdata["n"],
                    "Total Adverse Events": kdata["events"],
                    "1-Year Survival (365d)": f"{kdata['s_365']:.1%}",
                    "3-Year Survival (1095d)": f"{kdata['s_1095']:.1%}",
                    "5-Year Survival (1825d)": f"{kdata['s_1825']:.1%}",
                }
            )
        fig_km.update_layout(
            title=f"Kaplan-Meier Waitlist Survival by Cox PH Risk Tier (Test C-Index = {bundle['cohort_summary']['c_index']:.4f})",
            xaxis_title="Days Since Waitlist Registration",
            yaxis_title="Estimated Adverse-Free Survival Probability",
            yaxis_range=[0.48, 1.02],
            height=430,
        )
        st.plotly_chart(fig_km, width='stretch')
        st.dataframe(pd.DataFrame(km_rows), width='stretch', hide_index=True)

    with tab_cal:
        col1, col2 = st.columns(2)
        with col1:
            df_dec_rf = pd.DataFrame(bundle["deciles"]["RF Baseline B"])
            df_dec_lr = pd.DataFrame(bundle["deciles"]["LogReg Baseline B"])
            fig_dec = go.Figure()
            fig_dec.add_trace(
                go.Bar(
                    x=df_dec_rf["decile"],
                    y=df_dec_rf["obs_rate"] * 100,
                    name="RF Baseline B Observed Rate (%)",
                    marker_color="#0F766E",
                )
            )
            fig_dec.add_trace(
                go.Scatter(
                    x=df_dec_rf["decile"],
                    y=df_dec_rf["mean_pred"] * 100,
                    name="RF Baseline B Mean Predicted (%)",
                    line=dict(color="#F59E0B", width=3),
                    mode="lines+markers",
                )
            )
            fig_dec.add_trace(
                go.Scatter(
                    x=df_dec_lr["decile"],
                    y=df_dec_lr["obs_rate"] * 100,
                    name="LogReg Baseline B Observed Rate (%)",
                    line=dict(color="#1D4ED8", dash="dash", width=2),
                    mode="lines+markers",
                )
            )
            fig_dec.update_layout(
                title="Risk Decile Calibration & Lift (Held-Out Test Set)",
                xaxis_title="Predicted Risk Decile (D1 = Lowest, D10 = Highest)",
                yaxis_title="1-Year Adverse Event Rate (%)",
                height=420,
            )
            st.plotly_chart(fig_dec, width='stretch')

        with col2:
            df_imp = pd.DataFrame(bundle["top_rf_importances"]).iloc[::-1]
            fig_imp = px.bar(
                df_imp,
                x="importance",
                y="feature",
                orientation="h",
                title="Top 15 Predictors — Random Forest Baseline B",
                labels={"importance": "Gini Feature Importance", "feature": "Feature"},
                color_discrete_sequence=["#0F766E"],
            )
            fig_imp.update_layout(height=420, margin=dict(l=10, r=20, t=50, b=20))
            st.plotly_chart(fig_imp, width='stretch')


# ---------------------------------------------------------------------------
# PAGE 3: Interactive Threshold Lab
# ---------------------------------------------------------------------------
elif page == "Interactive Threshold Lab":
    st.title("Interactive Decision Threshold Lab")
    st.markdown(
        "Explore why a `0.50` default cutoff fails under a `4.0%` base rate—and inspect the live trade-off between "
        "**missed dying candidates (False Negatives)** and **clinical false alarms (False Positives)**."
    )

    rf_sweep = pd.DataFrame(bundle["threshold_sweep"]["RF Baseline B"])
    lr_sweep = pd.DataFrame(bundle["threshold_sweep"]["LogReg Baseline B"])
    available_thresholds = rf_sweep["threshold"].tolist()

    if "selected_thresh" not in st.session_state:
        st.session_state.selected_thresh = 0.04

    pcols = st.columns(4)
    presets = [
        ("Prevalence Screening (0.04)", 0.04),
        ("LogReg Train-Locked F1 (0.07)", 0.07),
        ("RF Train-Locked F1 (0.08)", 0.08),
        ("Default Failure Mode (0.50)", 0.50),
    ]
    for col, (label, val) in zip(pcols, presets):
        if col.button(label, width='stretch'):
            st.session_state.selected_thresh = val

    chosen_t = st.select_slider(
        "Select Decision Cutoff (Probability Threshold τ)",
        options=available_thresholds,
        value=min(available_thresholds, key=lambda x: abs(x - st.session_state.selected_thresh)),
    )
    st.session_state.selected_thresh = chosen_t

    row_rf = rf_sweep.loc[rf_sweep["threshold"] == chosen_t].iloc[0]
    row_lr = lr_sweep.loc[lr_sweep["threshold"] == chosen_t].iloc[0]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("RF Recall (Caught)", f"{row_rf['recall']:.1%}", f"{int(row_rf['tp']):,} / 3,517 caught")
    with k2:
        render_kpi("RF Missed (FN)", f"{int(row_rf['fn']):,}", f"FNR: {row_rf['fnr']:.1%}")
    with k3:
        render_kpi("RF False Alarms (FP)", f"{int(row_rf['fp']):,}", f"FPR: {row_rf['fpr']:.1%}")
    with k4:
        render_kpi("RF Precision (PPV)", f"{row_rf['precision']:.1%}", f"{row_rf['precision']/0.04:.1f}× base rate")
    with k5:
        render_kpi("RF F1-Score", f"{row_rf['f1']:.4f}", f"Flagged: {int(row_rf['flagged']):,}")

    col_cm, col_curve = st.columns([1.0, 1.35])
    with col_cm:
        cm_z = [[int(row_rf["tn"]), int(row_rf["fp"])], [int(row_rf["fn"]), int(row_rf["tp"])]]
        cm_text = [
            [f"True Neg (TN)<br><b>{int(row_rf['tn']):,}</b>", f"False Pos (FP)<br><b>{int(row_rf['fp']):,}</b>"],
            [f"False Neg (FN)<br><b>{int(row_rf['fn']):,}</b>", f"True Pos (TP)<br><b>{int(row_rf['tp']):,}</b>"],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_z,
                x=["Predicted Stable (0)", "Predicted Adverse (1)"],
                y=["Actual Stable (0)", "Actual Adverse (1)"],
                text=cm_text,
                texttemplate="%{text}",
                colorscale="Teal",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            title=f"RF Baseline B Confusion Matrix (τ = {chosen_t:.3f})",
            yaxis_autorange="reversed",
            height=380,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_cm, width='stretch')

    with col_curve:
        fig_sw = go.Figure()
        fig_sw.add_trace(go.Scatter(x=rf_sweep["threshold"], y=rf_sweep["recall"] * 100, name="Recall / Sensitivity (%)", line=dict(color="#0F766E", width=3)))
        fig_sw.add_trace(go.Scatter(x=rf_sweep["threshold"], y=rf_sweep["precision"] * 100, name="Precision / PPV (%)", line=dict(color="#2563EB", width=2.5)))
        fig_sw.add_trace(go.Scatter(x=rf_sweep["threshold"], y=rf_sweep["fpr"] * 100, name="False Alarm Rate / FPR (%)", line=dict(color="#E11D48", width=2, dash="dash")))
        fig_sw.add_trace(go.Scatter(x=rf_sweep["threshold"], y=rf_sweep["f1"] * 100, name="F1-Score (×100)", line=dict(color="#D97706", width=2.5)))
        fig_sw.add_vline(x=chosen_t, line_color="#0F172A", line_width=2, line_dash="dot", annotation_text=f"τ = {chosen_t:.3f}")
        fig_sw.update_layout(
            title="RF Baseline B Threshold Trade-Off Curve",
            xaxis_title="Decision Threshold (τ)",
            yaxis_title="Percentage / Score (×100)",
            height=380,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_sw, width='stretch')

    st.markdown(f"### Head-to-Head Comparison at Threshold `τ = {chosen_t:.3f}`")
    comp_df = pd.DataFrame(
        [
            {
                "Model": "Random Forest Baseline B (Winner)",
                "Caught (TP)": int(row_rf["tp"]),
                "Missed (FN)": int(row_rf["fn"]),
                "False Alarms (FP)": int(row_rf["fp"]),
                "Recall": f"{row_rf['recall']:.2%}",
                "Precision": f"{row_rf['precision']:.2%}",
                "F1-Score": f"{row_rf['f1']:.4f}",
                "Balanced Acc": f"{row_rf['balanced_acc']:.2%}",
            },
            {
                "Model": "Logistic Regression Baseline B",
                "Caught (TP)": int(row_lr["tp"]),
                "Missed (FN)": int(row_lr["fn"]),
                "False Alarms (FP)": int(row_lr["fp"]),
                "Recall": f"{row_lr['recall']:.2%}",
                "Precision": f"{row_lr['precision']:.2%}",
                "F1-Score": f"{row_lr['f1']:.4f}",
                "Balanced Acc": f"{row_lr['balanced_acc']:.2%}",
            },
        ]
    )
    st.dataframe(comp_df, width='stretch', hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 4: Subgroup Fairness Audit
# ---------------------------------------------------------------------------
elif page == "Subgroup Fairness Audit":
    st.title("Subgroup Algorithmic Fairness & Equity Audit")
    st.markdown("Auditing **Random Forest Baseline B** at `τ = 0.04` across 15 demographic and clinical slices.")

    categories = ["All Categories"] + fairness_df["Category"].unique().tolist()
    selected_cat = st.selectbox("Filter Subgroup Dimension", categories)

    view_df = fairness_df if selected_cat == "All Categories" else fairness_df[fairness_df["Category"] == selected_cat]

    col_auc, col_err = st.columns(2)
    with col_auc:
        mean_auc = 0.7001
        fig_auc = px.bar(
            view_df,
            x="Subgroup",
            y="ROC-AUC",
            color="Category",
            title="Subgroup ROC-AUC vs. Fairness Parity Band (±0.05)",
            text=view_df["ROC-AUC"].map(lambda v: f"{v:.3f}"),
        )
        fig_auc.add_hrect(y0=mean_auc - 0.05, y1=mean_auc + 0.05, fillcolor="#22C55E", opacity=0.14, line_width=0)
        fig_auc.add_hline(y=mean_auc, line_color="#0F766E", line_width=2, annotation_text="Cohort Mean (0.7001)")
        fig_auc.update_layout(yaxis_range=[0.55, 0.80], height=430, xaxis_tickangle=-25)
        st.plotly_chart(fig_auc, width='stretch')

    with col_err:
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
            color_discrete_map={
                "FPR (False Alarm)": "#EC4899",
                "FNR (Missed Sick)": "#6366F1",
            },
            title="False Alarm Rate (FPR) vs. Missed Sick Rate (FNR)",
        )
        fig_err.update_layout(height=430, xaxis_tickangle=-25)
        st.plotly_chart(fig_err, width='stretch')

    st.markdown("### Detailed Subgroup Audit Table")
    display_fair = view_df.copy()
    display_fair["ROC-AUC"] = display_fair["ROC-AUC"].map(lambda x: f"{x:.4f}")
    display_fair["PR-AUC"] = display_fair["PR-AUC"].map(lambda x: f"{x:.4f}")
    display_fair["FPR (False Alarm)"] = display_fair["FPR (False Alarm)"].map(lambda x: f"{x:.2%}")
    display_fair["FNR (Missed Sick)"] = display_fair["FNR (Missed Sick)"].map(lambda x: f"{x:.2%}")
    display_fair["Recall (Sensitivity)"] = display_fair["Recall (Sensitivity)"].map(lambda x: f"{x:.2%}")
    st.dataframe(display_fair, width='stretch', hide_index=True)

    st.info(
        "**Key Fairness Takeaway:** Blood Type parity **passes** cleanly across O, A, B, and AB (`0.6815–0.7172` AUC, well within ±0.05). "
        "At a uniform `0.04` threshold, Black candidates have a higher FNR (`43.5%` vs `23.9%` in White candidates), underscoring why this tool "
        "must only trigger **affirmative care coordination**, never automated waitlist removal."
    )


# ---------------------------------------------------------------------------
# PAGE 5: Candidate Risk Simulator (Live Inference)
# ---------------------------------------------------------------------------
elif page == "Candidate Risk Simulator":
    st.title("Interactive Candidate Risk & Survival Simulator")
    st.markdown(
        "Simulate how clinical acuity and demographic variables drive 1-year adverse risk (**Random Forest Baseline B** & **LogReg B**) "
        "and longitudinal 5-year waitlist survival (**Cox PH**)."
    )

    models = load_models()
    rf_b = models["rf_b"]
    lr_b = models["lr_b"]
    feature_cols = models["meta_rfb"]["feature_columns"]

    with st.form("candidate_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age_years = st.slider("Candidate Age at Listing (Years)", 18, 85, 56)
            bmi = st.slider("BMI (kg/m²)", 15.0, 45.0, 28.5, step=0.5)
            func_pct = st.slider("Functional Status Score (%)", 40, 100, 80, step=10)
            func_scale = st.selectbox(
                "Functional Status Scale",
                ["adult_karnofsky", "pediatric_lansky", "not_applicable", "unknown", "missing"],
                index=0,
            )

        with col2:
            on_dialysis = st.checkbox("On Dialysis at Listing", value=True)
            dialysis_years = st.slider("Years on Dialysis Prior to Listing", 0.0, 6.0, 2.0, step=0.25, disabled=not on_dialysis)
            cpra_label = st.selectbox(
                "cPRA Sensitization Bracket",
                [(0, "0% (Zero)"), (1, "1–20% (Moderate)"), (2, "21–80% (High)"), (3, "81–100% (Very High)")],
                format_func=lambda x: x[1],
            )
            abo = st.selectbox("Blood Type (ABO)", ["O", "A", "A1", "A2", "B", "AB", "A1B", "A2B"], index=0)

        with col3:
            init_stat = st.selectbox(
                "Initial UNOS Status Code",
                ["4010", "4020", "4050", "4060", "4099"],
                help="4010 = Active status; 4099 = Inactive at initial listing",
            )
            gender = st.selectbox("Gender", ["M", "F"])
            eth_map = {
                "White (ETHCAT_1)": "1",
                "Black (ETHCAT_2)": "2",
                "Hispanic (ETHCAT_4)": "4",
                "Asian (ETHCAT_5)": "5",
                "Other / Multiracial (ETHCAT_9)": "9",
            }
            eth_label = st.selectbox("Race / Ethnicity", list(eth_map.keys()))
            region = st.selectbox("OPTN Region (1–11)", [str(i) for i in range(1, 12)], index=4)

        st.form_submit_button("Compute Risk & Survival Projection", type="primary")

    X_sim = build_feature_vector(
        bundle,
        feature_cols,
        age_years=age_years,
        bmi=bmi,
        on_dialysis=on_dialysis,
        dialysis_years=dialysis_years,
        func_status_pct=func_pct,
        func_scale=func_scale,
        cpra_bucket=cpra_label[0],
        abo=abo,
        init_stat=init_stat,
        gender=gender,
        ethcat=eth_map[eth_label],
        region=region,
    )

    p_rf = float(rf_b.predict_proba(X_sim[models["meta_rfb"]["feature_columns"]])[0, 1])
    p_lr = float(lr_b.predict_proba(X_sim[models["meta_lrb"]["feature_columns"]])[0, 1])

    if p_rf >= 0.08:
        tier_label, tier_color = "Tier 2: RED ALERT (≥ 8.0%)", "#DC2626"
        action_text = "High-urgency surgical review, living-donor acceleration, and intensive monitoring."
    elif p_rf >= 0.04:
        tier_label, tier_color = "Tier 1: YELLOW ALERT (4.0%–7.9%)", "#D97706"
        action_text = "Elevated waitlist risk: schedule proactive telehealth, lab review, and hemodialysis optimization."
    else:
        tier_label, tier_color = "GREEN: Routine Surveillance (< 4.0%)", "#0F766E"
        action_text = "Below 4.0% waitlist prevalence average: continue standard annual recertification monitoring."

    # Compute exact Cox PH Survival Trajectory: S(t | x) = S0(t) ** exp(sum(beta * (x - mean)))
    cox = bundle["cox_model"]
    lp = sum(cox["coefs"][feat] * (float(X_sim[feat].iloc[0]) - cox["means"][feat]) for feat in cox["features"])
    hr = float(np.exp(lp))
    s0 = np.array(cox["baseline_survival"])
    s_pred = s0 ** hr
    t_grid = np.array(cox["time_grid"])
    s_1yr = float(np.interp(365, t_grid, s_pred))
    s_3yr = float(np.interp(1095, t_grid, s_pred))
    s_5yr = float(np.interp(1825, t_grid, s_pred))

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi("RF 1-Yr Risk (Winner)", f"{p_rf:.2%}", f"{p_rf/0.04:.2f}× cohort average")
    with m2:
        render_kpi("LogReg 1-Yr Risk", f"{p_lr:.2%}", "Linear comparison")
    with m3:
        render_kpi("Triage Status", tier_label.split(":")[0], tier_label)
    with m4:
        render_kpi("Cox 3-Yr Survival", f"{s_3yr:.1%}", f"1-Yr: {s_1yr:.1%} | 5-Yr: {s_5yr:.1%}")

    st.markdown(
        f'<div style="border-left:4px solid {tier_color}; padding:0.75rem 1rem; background:#FFFFFF; border-radius:6px; margin:0.75rem 0;">'
        f'<strong>Recommended Triage Action ({tier_label}):</strong> {action_text}</div>',
        unsafe_allow_html=True,
    )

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
                name=f"Cohort Reference: {tname}",
                line=dict(color=km_colors[tname], width=2, dash="dash"),
            )
        )
    fig_sim.add_trace(
        go.Scatter(
            x=t_grid,
            y=s_pred,
            name="Simulated Candidate (Cox PH Trajectory)",
            line=dict(color="#0F172A", width=4),
        )
    )
    fig_sim.update_layout(
        title=f"Projected Waitlist Survival Curve (Relative Hazard Ratio = {hr:.2f}×)",
        xaxis_title="Days on Waitlist",
        yaxis_title="Estimated Adverse-Free Survival Probability",
        yaxis_range=[0.45, 1.02],
        height=410,
    )
    st.plotly_chart(fig_sim, width='stretch')
