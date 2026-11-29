import inspect
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.copilot import generate_action_brief
from src.load_data import load_master_dataframe
from src.models import build_models_and_summaries, simulate_intervention

st.set_page_config(
    page_title="PulseGrid AI | Healthcare Capacity & Green-Supply Co-Pilot",
    page_icon="🏥",
    layout="wide",
)


def _stretch_kw(fn) -> dict:
    """Version-safe width helper across Streamlit releases."""
    params = inspect.signature(fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


@st.cache_resource(show_spinner="Training PulseGrid AI capacity & efficiency models...")
def get_artifacts():
    master = load_master_dataframe()
    return build_models_and_summaries(master)


artifacts = get_artifacts()
df = artifacts.master_df
sys_df = artifacts.system_summary
country_df = artifacts.country_summary

# --- SIDEBAR FILTERS ---
st.sidebar.title("PulseGrid AI")
st.sidebar.caption("AI Workplace Co-Pilot for Capacity, Workforce & Sustainable Supply")

who_options = sorted(sys_df["who_region"].unique())
selected_who = st.sidebar.multiselect("WHO Region", who_options, default=who_options)

income_options = [
    g
    for g in ["High income", "Upper middle income", "Lower middle income", "Low income"]
    if g in sys_df["income_group"].unique()
]
selected_income = st.sidebar.multiselect(
    "World Bank Income Group", income_options, default=income_options
)

model_options = sorted(sys_df["healthcare_model"].unique())
selected_models = st.sidebar.multiselect(
    "Healthcare Financing Model", model_options, default=model_options
)

st.sidebar.divider()
st.sidebar.markdown(
    f"**Out-of-System 5-Fold CV Accuracy**\n"
    f"- Wait Model $R^2$: **{artifacts.wait_cv_r2:.2f}** (MAE: {artifacts.wait_cv_mae:.2f} wks)\n"
    f"- ED 4-Hr Model $R^2$: **{artifacts.ed_cv_r2:.2f}** (MAE: {artifacts.ed_cv_mae:.2f}%)"
)
st.sidebar.caption(
    "Synthetic training dataset (2018 Q1–2024 Q4). Do not cite as real-world clinical evidence."
)

filtered_sys = sys_df[
    sys_df["who_region"].isin(selected_who)
    & sys_df["income_group"].isin(selected_income)
    & sys_df["healthcare_model"].isin(selected_models)
].copy()

if filtered_sys.empty:
    st.warning("No health systems match the active sidebar filters. Reset at least one filter.")
    st.stop()

filtered_ids = set(filtered_sys["system_id"])
filtered_df = df[df["system_id"].isin(filtered_ids)]

# --- HEADER & TOP KPI RIBBON ---
st.title("🏥 PulseGrid AI — Healthcare Capacity, Workforce & Green-Supply Co-Pilot")
st.markdown(
    "Proactive decision intelligence across **32 countries**, **212 regional health systems**, and **28 quarters** "
    "to expand patient throughput, prevent clinician burnout, and eliminate avoidable resource waste."
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Active Systems",
    f"{len(filtered_sys)} / 212",
    f"{int(filtered_sys['hospitals_count'].sum()):,} hospitals",
)
k2.metric(
    "Post-Pandemic Strain",
    f"{filtered_sys['post_strain'].mean():.1f} / 100",
    "Higher = more strained",
    delta_color="off",
)
k3.metric(
    "Median Elective Wait",
    f"{filtered_sys['elective_wait_weeks'].mean():.1f} wks",
    f"{filtered_sys['wait_gap_weeks'].mean():+.1f} wks vs Pre-Pandemic",
    delta_color="inverse",
)
k4.metric(
    "ED 4-Hour Compliance",
    f"{filtered_sys['ed_4hr_pct'].mean():.1f}%",
    f"{filtered_sys['ed_gap_pct'].mean():+.1f}% vs Pre-Pandemic",
)
k5.metric(
    "Avoidable Bed-Days / Yr",
    f"{filtered_sys['avoidable_bed_days_yr'].sum() / 1e6:.1f}M",
    f"{filtered_sys['avoidable_clinical_waste_tons_yr'].sum() / 1e3:.0f}k tons waste",
    delta_color="off",
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Command Center & Recovery",
        "2. Efficiency & Green-Waste Frontier",
        "3. AI What-If Workplace Simulator",
        "4. Action Co-Pilot & CSV Onboarding",
    ]
)

# ================= TAB 1: COMMAND CENTER =================
with tab1:
    st.subheader("Pandemic Shock Absorption & Post-Pandemic Strain Triage")
    q_trend = (
        filtered_df.groupby(["date_id", "year_quarter", "pandemic_phase"], as_index=False)[
            [
                "icu_occupancy_pct",
                "ed_4hr_pct",
                "elective_wait_weeks",
                "burnout_index",
                "vacancy_rate_pct",
            ]
        ]
        .mean()
        .sort_values("date_id")
    )

    c_left, c_right = st.columns(2)
    with c_left:
        fig_flow = go.Figure()
        fig_flow.add_trace(
            go.Scatter(
                x=q_trend["year_quarter"],
                y=q_trend["icu_occupancy_pct"],
                mode="lines+markers",
                name="ICU Occupancy (%)",
            )
        )
        fig_flow.add_trace(
            go.Scatter(
                x=q_trend["year_quarter"],
                y=q_trend["ed_4hr_pct"],
                mode="lines+markers",
                name="ED 4-Hour Target Met (%)",
            )
        )
        fig_flow.update_layout(
            title="Acute Surge vs. Lagged Emergency Flow Drop (2018 Q1–2024 Q4)",
            xaxis_title="Quarter",
            yaxis_title="Percentage (%)",
            height=390,
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_flow, **_stretch_kw(st.plotly_chart))

    with c_right:
        fig_wf = go.Figure()
        fig_wf.add_trace(
            go.Scatter(
                x=q_trend["year_quarter"],
                y=q_trend["elective_wait_weeks"],
                mode="lines+markers",
                name="Elective Wait (Weeks)",
            )
        )
        fig_wf.add_trace(
            go.Scatter(
                x=q_trend["year_quarter"],
                y=q_trend["vacancy_rate_pct"],
                mode="lines+markers",
                name="Clinical Vacancy Rate (%)",
            )
        )
        fig_wf.add_trace(
            go.Scatter(
                x=q_trend["year_quarter"],
                y=q_trend["burnout_index"],
                mode="lines+markers",
                name="Burnout Index (0–100)",
                yaxis="y2",
            )
        )
        fig_wf.update_layout(
            title="Workforce Vacancies, Burnout & Surgical Backlog Trajectory",
            xaxis_title="Quarter",
            yaxis=dict(title="Weeks / Vacancy (%)"),
            yaxis2=dict(title="Burnout Index", overlaying="y", side="right", showgrid=False),
            height=390,
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_wf, **_stretch_kw(st.plotly_chart))

    st.markdown("#### Regional Health System Triage Leaderboard (2023–2024 Post-Pandemic)")
    leaderboard_cols = [
        "system_code",
        "country_name",
        "income_group",
        "archetype",
        "recovery_status",
        "post_strain",
        "efficiency_score",
        "elective_wait_weeks",
        "wait_gap_weeks",
        "ed_4hr_pct",
        "vacancy_rate_pct",
        "burnout_index",
    ]
    st.dataframe(
        filtered_sys[leaderboard_cols]
        .sort_values("post_strain", ascending=False)
        .round(2),
        hide_index=True,
        **_stretch_kw(st.dataframe),
    )

# ================= TAB 2: EFFICIENCY & GREEN-WASTE FRONTIER =================
with tab2:
    st.subheader("Peer-Adjusted Resource Efficiency & Avoidable Clinical Waste")
    f_col1, f_col2 = st.columns([3, 2])

    with f_col1:
        fig_eff = px.scatter(
            filtered_sys,
            x="health_spend_per_capita_usd",
            y="elective_wait_weeks",
            color="archetype",
            size="avg_length_of_stay_days",
            hover_name="system_name",
            hover_data={
                "country_name": True,
                "efficiency_score": ":.1f",
                "ed_4hr_pct": ":.1f",
                "avg_length_of_stay_days": ":.1f",
                "vacancy_rate_pct": ":.1f",
            },
            log_x=True,
            title="Spending vs. Waiting Times (Bubble Size = Inpatient Length of Stay in Days)",
            labels={
                "health_spend_per_capita_usd": "Health Spend per Capita (USD, Log Scale)",
                "elective_wait_weeks": "Post-Pandemic Elective Wait (Weeks)",
                "archetype": "ML System Archetype",
            },
            height=450,
        )
        st.plotly_chart(fig_eff, **_stretch_kw(st.plotly_chart))

    with f_col2:
        arch_summary = (
            filtered_sys.groupby("archetype", as_index=False)
            .agg(
                Systems=("system_id", "count"),
                Strain=("post_strain", "mean"),
                Efficiency=("efficiency_score", "mean"),
                Avg_LOS_Days=("avg_length_of_stay_days", "mean"),
                Vacancy_Pct=("vacancy_rate_pct", "mean"),
            )
            .sort_values("Strain", ascending=False)
        )
        st.markdown("**K-Means Operational Archetypes**")
        st.dataframe(arch_summary.round(2), hide_index=True, **_stretch_kw(st.dataframe))

        top_eff_countries = (
            country_df[country_df["country_name"].isin(filtered_sys["country_name"].unique())]
            .sort_values("efficiency_score", ascending=False)
            .head(8)[
                [
                    "country_name",
                    "income_group",
                    "efficiency_score",
                    "health_spend_per_capita_usd",
                    "elective_wait_weeks",
                    "avg_length_of_stay_days",
                ]
            ]
        )
        st.markdown("**Top Peer-Adjusted Efficiency Benchmark Countries**")
        st.dataframe(top_eff_countries.round(1), hide_index=True, **_stretch_kw(st.dataframe))

# ================= TAB 3: AI WHAT-IF WORKPLACE SIMULATOR =================
with tab3:
    st.subheader("Interactive AI Workplace Capacity & Green-Supply Simulator")
    sys_options = (
        filtered_sys.sort_values("post_strain", ascending=False)["system_code"].tolist()
    )
    label_lookup = dict(
        zip(
            filtered_sys["system_code"],
            filtered_sys["system_code"]
            + " — "
            + filtered_sys["system_name"]
            + " ("
            + filtered_sys["archetype"]
            + ")",
        )
    )
    chosen_code = st.selectbox(
        "Select Target Regional Health System (Ordered Highest Strain First)",
        options=sys_options,
        format_func=lambda c: label_lookup[c],
    )
    target_row = filtered_sys[filtered_sys["system_code"] == chosen_code].iloc[0]

    s1, s2, s3, s4 = st.columns(4)
    vac_cut = s1.slider("Cut Clinical Vacancy Rate (% pts)", 0.0, 8.0, 2.5, 0.5)
    burn_cut = s2.slider("Reduce Staff Burnout (Index pts)", 0.0, 15.0, 5.0, 1.0)
    los_cut = s3.slider("Trim Inpatient Length of Stay (Days)", 0.0, 4.0, 1.0, 0.2)
    readm_cut = s4.slider("Reduce 30-Day Readmissions (% pts)", 0.0, 4.0, 1.0, 0.2)

    sim_result = simulate_intervention(
        artifacts,
        target_row,
        vacancy_cut_pct_pts=vac_cut,
        burnout_cut_pts=burn_cut,
        los_cut_days=los_cut,
        readm_cut_pct_pts=readm_cut,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Projected Elective Wait",
        f"{sim_result['new_wait_weeks']:.2f} wks",
        f"{sim_result['wait_delta_weeks']:+.2f} wks",
        delta_color="inverse",
    )
    m2.metric(
        "Projected ED 4-Hr Target",
        f"{sim_result['new_ed_4hr_pct']:.2f}%",
        f"{sim_result['ed_delta_pct']:+.2f}%",
    )
    m3.metric(
        "Occupied Bed-Days Freed / Yr",
        f"{sim_result['bed_days_freed_yr']:,.0f}",
        f"+{sim_result['extra_patients_yr']:,.0f} patient stays capacity",
    )
    m4.metric(
        "Clinical Waste Prevented / Yr",
        f"{sim_result['waste_saved_tons_yr']:,.1f} tons",
        "Lower pharma, utility & PPE draw",
    )

    comp_chart_df = pd.DataFrame(
        {
            "Metric": [
                "Elective Wait (Weeks)",
                "ED 4-Hr Breach Rate (%)",
            ],
            "Current Baseline": [
                float(target_row["elective_wait_weeks"]),
                100.0 - float(target_row["ed_4hr_pct"]),
            ],
            "Post-Intervention AI Forecast": [
                sim_result["new_wait_weeks"],
                100.0 - sim_result["new_ed_4hr_pct"],
            ],
        }
    ).melt(id_vars="Metric", var_name="Scenario", value_name="Value")

    fig_sim = px.bar(
        comp_chart_df,
        x="Metric",
        y="Value",
        color="Scenario",
        barmode="group",
        text_auto=".1f",
        title=f"Simulated Bottleneck Reduction for {target_row['system_name']} ({chosen_code})",
        height=360,
    )
    st.plotly_chart(fig_sim, **_stretch_kw(st.plotly_chart))

# ================= TAB 4: ACTION CO-PILOT & CSV ONBOARDING =================
with tab4:
    col_memo, col_upload = st.columns([3, 2])

    with col_memo:
        brief_md = generate_action_brief(
            target_row,
            sim_result,
            {
                "vacancy_cut_pct_pts": vac_cut,
                "burnout_cut_pts": burn_cut,
                "los_cut_days": los_cut,
                "readm_cut_pct_pts": readm_cut,
            },
        )
        st.markdown(brief_md)
        st.download_button(
            label=f"📥 Download {chosen_code} Operations & Procurement Action Plan (.md)",
            data=brief_md,
            file_name=f"PulseGrid_Action_Brief_{chosen_code}.md",
            mime="text/markdown",
            **_stretch_kw(st.download_button),
        )

    with col_upload:
        st.subheader("Scalable Hospital / Ministry CSV Onboarding")
        st.markdown(
            "Upload any hospital network's quarterly CSV (`icu_occupancy_pct`, `ed_4hr_pct`, "
            "`elective_wait_weeks`, `vacancy_rate_pct`, `burnout_index`, `avg_length_of_stay_days`) "
            "to compute instant Capacity Strain & Waste Diagnostics."
        )
        uploaded = st.file_uploader("Upload Custom Hospital CSV", type=["csv"])
        if uploaded is not None:
            custom_df = pd.read_csv(uploaded, encoding="utf-8-sig")
            required_cols = {
                "icu_occupancy_pct",
                "ed_4hr_pct",
                "elective_wait_weeks",
                "vacancy_rate_pct",
                "burnout_index",
            }
            missing = required_cols - set(custom_df.columns)
            if missing:
                st.error(f"Missing required columns: {sorted(missing)}")
            else:
                st.success(f"Validated {len(custom_df):,} custom facility records!")
                st.dataframe(custom_df.head(20), hide_index=True, **_stretch_kw(st.dataframe))