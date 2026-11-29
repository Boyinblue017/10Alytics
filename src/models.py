from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler


@dataclass
class PulseGridArtifacts:
    master_df: pd.DataFrame
    system_summary: pd.DataFrame
    country_summary: pd.DataFrame
    wait_model: HistGradientBoostingRegressor
    ed_model: HistGradientBoostingRegressor
    wait_cv_r2: float
    wait_cv_mae: float
    ed_cv_r2: float
    ed_cv_mae: float
    income_los_p25: dict[str, float]
    income_readm_p25: dict[str, float]


def build_models_and_summaries(master_df: pd.DataFrame) -> PulseGridArtifacts:
    """Compute Strain Index, Archetypes, Efficiency Frontier, Waste & ML Simulator."""
    df = master_df.copy()

    # 1. Quarterly Capacity Strain Index (0 to 100)
    strain_features = pd.DataFrame(
        {
            "icu": df["icu_occupancy_pct"],
            "wait": df["elective_wait_weeks"],
            "ed_breach": 100.0 - df["ed_4hr_pct"],
            "vacancy": df["vacancy_rate_pct"],
            "burnout": df["burnout_index"],
        }
    )
    z_scores = StandardScaler().fit_transform(strain_features)
    df["strain_index"] = np.clip(50.0 + 15.0 * z_scores.mean(axis=1), 0.0, 100.0)

    # 2. Pre-Pandemic, Crisis Peak & Post-Pandemic Aggregations (212 Systems)
    pre_sys = (
        df[df["pandemic_phase"] == "Pre-Pandemic"]
        .groupby("system_id")
        .agg(
            pre_strain=("strain_index", "mean"),
            pre_wait=("elective_wait_weeks", "mean"),
            pre_ed=("ed_4hr_pct", "mean"),
            pre_icu=("icu_occupancy_pct", "mean"),
            pre_burnout=("burnout_index", "mean"),
            pre_vacancy=("vacancy_rate_pct", "mean"),
        )
    )

    crisis_sys = (
        df[df["pandemic_phase"].isin(["Acute Pandemic", "Recovery"])]
        .groupby("system_id")
        .agg(
            peak_strain=("strain_index", "max"),
            peak_wait=("elective_wait_weeks", "max"),
            min_ed=("ed_4hr_pct", "min"),
            peak_excess_mort=("excess_mortality_per_100k", "max"),
        )
    )

    group_cols = [
        "system_id",
        "system_code",
        "system_name",
        "area_type",
        "population_thousands",
        "hospitals_count",
        "country_id",
        "iso3",
        "country_name",
        "who_region",
        "income_group",
        "healthcare_model",
    ]
    post_sys = (
        df[df["pandemic_phase"] == "Post-Pandemic"]
        .groupby(group_cols, as_index=False)
        .agg(
            post_strain=("strain_index", "mean"),
            elective_wait_weeks=("elective_wait_weeks", "mean"),
            ed_4hr_pct=("ed_4hr_pct", "mean"),
            icu_occupancy_pct=("icu_occupancy_pct", "mean"),
            beds_per_1000=("beds_per_1000", "mean"),
            avg_length_of_stay_days=("avg_length_of_stay_days", "mean"),
            readmission_30d_pct=("readmission_30d_pct", "mean"),
            health_spend_per_capita_usd=("health_spend_per_capita_usd", "mean"),
            doctors_per_1000=("doctors_per_1000", "mean"),
            nurses_per_1000=("nurses_per_1000", "mean"),
            vacancy_rate_pct=("vacancy_rate_pct", "mean"),
            burnout_index=("burnout_index", "mean"),
            international_recruit_pct=("international_recruit_pct", "mean"),
            excess_mortality_per_100k=("excess_mortality_per_100k", "mean"),
        )
    )

    sys_sum = post_sys.merge(pre_sys, on="system_id").merge(crisis_sys, on="system_id")
    sys_sum["wait_gap_weeks"] = sys_sum["elective_wait_weeks"] - sys_sum["pre_wait"]
    sys_sum["ed_gap_pct"] = sys_sum["ed_4hr_pct"] - sys_sum["pre_ed"]
    sys_sum["shock_amplitude"] = np.maximum(
        sys_sum["peak_strain"] - sys_sum["pre_strain"], 1.0
    )
    sys_sum["recovery_pct"] = np.clip(
        (sys_sum["peak_strain"] - sys_sum["post_strain"])
        / sys_sum["shock_amplitude"]
        * 100.0,
        0.0,
        100.0,
    )
    sys_sum["recovery_status"] = np.select(
        [
            (sys_sum["recovery_pct"] >= 80.0) & (sys_sum["wait_gap_weeks"] <= 1.5),
            sys_sum["recovery_pct"] >= 55.0,
        ],
        ["Recovered", "Partial Recovery"],
        default="Persistent Strain",
    )

    # 3. K-Means Operational Archetype Clustering (Deterministic Labels)
    x_clust = np.column_stack(
        [
            StandardScaler().fit_transform(sys_sum[["post_strain"]])[:, 0],
            StandardScaler().fit_transform(sys_sum[["vacancy_rate_pct"]])[:, 0],
            StandardScaler().fit_transform(sys_sum[["avg_length_of_stay_days"]])[:, 0],
            StandardScaler().fit_transform(
                np.log1p(sys_sum[["health_spend_per_capita_usd"]])
            )[:, 0],
        ]
    )
    km = KMeans(n_clusters=4, random_state=42, n_init=20)
    sys_sum["_raw_cluster"] = km.fit_predict(x_clust)

    centroids = sys_sum.groupby("_raw_cluster")[
        [
            "post_strain",
            "vacancy_rate_pct",
            "avg_length_of_stay_days",
            "health_spend_per_capita_usd",
        ]
    ].mean()

    rem = set(centroids.index)
    c_under = centroids.loc[list(rem), "health_spend_per_capita_usd"].idxmin()
    rem.remove(c_under)
    c_los = centroids.loc[list(rem), "avg_length_of_stay_days"].idxmax()
    rem.remove(c_los)
    c_strain = centroids.loc[list(rem), "post_strain"].idxmax()
    rem.remove(c_strain)
    c_resilient = list(rem)[0]

    archetype_map = {
        c_resilient: "Resilient High-Performers",
        c_strain: "Workforce & Backlog Spiral",
        c_los: "Discharge-Bottlenecked (Long LOS)",
        c_under: "Structurally Under-Resourced",
    }
    sys_sum["archetype"] = sys_sum["_raw_cluster"].map(archetype_map)
    sys_sum = sys_sum.drop(columns=["_raw_cluster"])

    # 4. Peer-Adjusted Resource Efficiency Frontier & Green-Supply Waste Audit
    x_eff = StandardScaler().fit_transform(
        np.column_stack(
            [
                np.log1p(sys_sum["health_spend_per_capita_usd"]),
                sys_sum["doctors_per_1000"],
                sys_sum["nurses_per_1000"],
                sys_sum["beds_per_1000"],
            ]
        )
    )
    y_eff = (
        StandardScaler().fit_transform(sys_sum[["ed_4hr_pct"]])[:, 0]
        - StandardScaler().fit_transform(sys_sum[["elective_wait_weeks"]])[:, 0]
        - 0.5 * StandardScaler().fit_transform(sys_sum[["readmission_30d_pct"]])[:, 0]
        - 0.5
        * StandardScaler().fit_transform(sys_sum[["avg_length_of_stay_days"]])[:, 0]
    )
    ridge = Ridge(alpha=2.0).fit(x_eff, y_eff)
    resid = y_eff - ridge.predict(x_eff)
    sys_sum["efficiency_score"] = np.clip(
        50.0 + 18.0 * (resid / resid.std()), 5.0, 98.0
    )

    # Income-group top-quartile (25th percentile) benchmarks for LOS & Readmissions
    income_los_p25 = (
        sys_sum.groupby("income_group")["avg_length_of_stay_days"]
        .quantile(0.25)
        .to_dict()
    )
    income_readm_p25 = (
        sys_sum.groupby("income_group")["readmission_30d_pct"]
        .quantile(0.25)
        .to_dict()
    )

    sys_sum["peer_los_benchmark"] = sys_sum["income_group"].map(income_los_p25)
    sys_sum["peer_readm_benchmark"] = sys_sum["income_group"].map(income_readm_p25)
    sys_sum["excess_los_days"] = np.maximum(
        0.0, sys_sum["avg_length_of_stay_days"] - sys_sum["peer_los_benchmark"]
    )
    sys_sum["excess_readm_pct"] = np.maximum(
        0.0, sys_sum["readmission_30d_pct"] - sys_sum["peer_readm_benchmark"]
    )

    sys_sum["total_beds"] = (
        sys_sum["beds_per_1000"] * sys_sum["population_thousands"]
    )
    sys_sum["annual_occupied_bed_days"] = (
        sys_sum["total_beds"] * 365.0 * (sys_sum["icu_occupancy_pct"] / 100.0)
    )
    los_waste_share = (
        sys_sum["excess_los_days"] / sys_sum["avg_length_of_stay_days"]
    )
    readm_waste_share = (sys_sum["excess_readm_pct"] / 100.0) * 0.5
    sys_sum["avoidable_bed_days_yr"] = sys_sum["annual_occupied_bed_days"] * np.clip(
        los_waste_share + readm_waste_share, 0.0, 0.65
    )
    # Operational clinical waste proxy (~3.2 kg hospital waste per occupied bed-day)
    sys_sum["avoidable_clinical_waste_tons_yr"] = (
        sys_sum["avoidable_bed_days_yr"] * 3.2 / 1000.0
    )

    # 5. Country-Level Summary (Population-Weighted Across Regions)
    weighted_cols = [
        "post_strain",
        "efficiency_score",
        "recovery_pct",
        "elective_wait_weeks",
        "wait_gap_weeks",
        "ed_4hr_pct",
        "icu_occupancy_pct",
        "avg_length_of_stay_days",
        "vacancy_rate_pct",
        "burnout_index",
        "health_spend_per_capita_usd",
    ]
    tmp_c = sys_sum.copy()
    for col in weighted_cols:
        tmp_c[f"_w_{col}"] = tmp_c[col] * tmp_c["population_thousands"]

    c_keys = [
        "country_id",
        "iso3",
        "country_name",
        "who_region",
        "income_group",
        "healthcare_model",
    ]
    agg_dict = {
        "system_id": "count",
        "hospitals_count": "sum",
        "population_thousands": "sum",
        "avoidable_bed_days_yr": "sum",
        "avoidable_clinical_waste_tons_yr": "sum",
    }
    for col in weighted_cols:
        agg_dict[f"_w_{col}"] = "sum"

    country_sum = tmp_c.groupby(c_keys, as_index=False).agg(agg_dict)
    country_sum = country_sum.rename(columns={"system_id": "regions_count"})
    country_sum["population_millions"] = (
        country_sum["population_thousands"] / 1000.0
    ).round(1)
    for col in weighted_cols:
        country_sum[col] = (
            country_sum[f"_w_{col}"] / country_sum["population_thousands"]
        )
        country_sum = country_sum.drop(columns=[f"_w_{col}"])

    # 6. Longitudinal What-If ML Simulator (Monotonic HistGradientBoosting)
    base_cols = (
        df[df["pandemic_phase"] == "Pre-Pandemic"]
        .groupby("system_id")[
            [
                "elective_wait_weeks",
                "ed_4hr_pct",
                "vacancy_rate_pct",
                "burnout_index",
                "icu_occupancy_pct",
                "beds_per_1000",
                "nurses_per_1000",
                "health_spend_per_capita_usd",
            ]
        ]
        .mean()
        .rename(columns=lambda c: f"base_{c}")
    )
    sim_df = df.merge(base_cols, on="system_id", how="left")
    sim_df["d_vacancy"] = sim_df["vacancy_rate_pct"] - sim_df["base_vacancy_rate_pct"]
    sim_df["d_burnout"] = sim_df["burnout_index"] - sim_df["base_burnout_index"]
    sim_df["d_icu"] = sim_df["icu_occupancy_pct"] - sim_df["base_icu_occupancy_pct"]
    sim_df["log_spend"] = np.log1p(sim_df["base_health_spend_per_capita_usd"])

    feat_cols = [
        "d_vacancy",
        "d_burnout",
        "d_icu",
        "log_spend",
        "base_beds_per_1000",
        "base_nurses_per_1000",
    ]
    x_sim = sim_df[feat_cols].values
    y_d_wait = (
        sim_df["elective_wait_weeks"] - sim_df["base_elective_wait_weeks"]
    ).values
    y_d_ed = (sim_df["ed_4hr_pct"] - sim_df["base_ed_4hr_pct"]).values

    wait_model = HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=4,
        learning_rate=0.06,
        monotonic_cst=[1, 1, 1, 0, 0, 0],
        random_state=42,
    )
    ed_model = HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=4,
        learning_rate=0.06,
        monotonic_cst=[-1, -1, -1, 0, 0, 0],
        random_state=42,
    )

    gkf = GroupKFold(n_splits=5)
    cv_wait = (
        sim_df["base_elective_wait_weeks"].values
        + cross_val_predict(
            wait_model, x_sim, y_d_wait, cv=gkf, groups=sim_df["system_id"]
        )
    )
    cv_ed = (
        sim_df["base_ed_4hr_pct"].values
        + cross_val_predict(
            ed_model, x_sim, y_d_ed, cv=gkf, groups=sim_df["system_id"]
        )
    )

    wait_model.fit(x_sim, y_d_wait)
    ed_model.fit(x_sim, y_d_ed)

    return PulseGridArtifacts(
        master_df=df,
        system_summary=sys_sum,
        country_summary=country_sum,
        wait_model=wait_model,
        ed_model=ed_model,
        wait_cv_r2=float(r2_score(sim_df["elective_wait_weeks"], cv_wait)),
        wait_cv_mae=float(mean_absolute_error(sim_df["elective_wait_weeks"], cv_wait)),
        ed_cv_r2=float(r2_score(sim_df["ed_4hr_pct"], cv_ed)),
        ed_cv_mae=float(mean_absolute_error(sim_df["ed_4hr_pct"], cv_ed)),
        income_los_p25=income_los_p25,
        income_readm_p25=income_readm_p25,
    )


def simulate_intervention(
    artifacts: PulseGridArtifacts,
    sys_row: pd.Series,
    vacancy_cut_pct_pts: float,
    burnout_cut_pts: float,
    los_cut_days: float,
    readm_cut_pct_pts: float,
) -> dict[str, float]:
    """Predict post-intervention wait times, ED compliance, bed-days freed & waste avoided."""
    new_vacancy = max(2.0, float(sys_row["vacancy_rate_pct"]) - vacancy_cut_pct_pts)
    new_burnout = max(40.0, float(sys_row["burnout_index"]) - burnout_cut_pts)
    new_los = max(2.5, float(sys_row["avg_length_of_stay_days"]) - los_cut_days)
    new_readm = max(5.0, float(sys_row["readmission_30d_pct"]) - readm_cut_pct_pts)

    los_rel_drop = (float(sys_row["avg_length_of_stay_days"]) - new_los) / float(
        sys_row["avg_length_of_stay_days"]
    )
    readm_drop = float(sys_row["readmission_30d_pct"]) - new_readm
    effective_icu = max(
        45.0,
        float(sys_row["icu_occupancy_pct"]) - (los_rel_drop * 18.0 + readm_drop * 0.6),
    )

    x_curr = np.array(
        [
            [
                float(sys_row["vacancy_rate_pct"]) - float(sys_row["pre_vacancy"]),
                float(sys_row["burnout_index"]) - float(sys_row["pre_burnout"]),
                float(sys_row["icu_occupancy_pct"]) - float(sys_row["pre_icu"]),
                np.log1p(float(sys_row["health_spend_per_capita_usd"])),
                float(sys_row["beds_per_1000"]),
                float(sys_row["nurses_per_1000"]),
            ]
        ]
    )
    x_new = np.array(
        [
            [
                new_vacancy - float(sys_row["pre_vacancy"]),
                new_burnout - float(sys_row["pre_burnout"]),
                effective_icu - float(sys_row["pre_icu"]),
                np.log1p(float(sys_row["health_spend_per_capita_usd"])),
                float(sys_row["beds_per_1000"]),
                float(sys_row["nurses_per_1000"]),
            ]
        ]
    )

    wait_shift = float(
        artifacts.wait_model.predict(x_new)[0] - artifacts.wait_model.predict(x_curr)[0]
    )
    ed_shift = float(
        artifacts.ed_model.predict(x_new)[0] - artifacts.ed_model.predict(x_curr)[0]
    )

    throughput_wait_gain = los_rel_drop * float(sys_row["elective_wait_weeks"]) * 0.28
    pred_wait = max(
        3.5, float(sys_row["elective_wait_weeks"]) + wait_shift - throughput_wait_gain
    )
    pred_ed = float(
        np.clip(
            float(sys_row["ed_4hr_pct"]) + ed_shift + los_rel_drop * 6.0, 35.0, 96.0
        )
    )

    annual_occ_days = float(sys_row["annual_occupied_bed_days"])
    bed_days_freed = annual_occ_days * np.clip(
        los_rel_drop + (readm_drop / 100.0) * 0.5, 0.0, 0.55
    )
    clinical_waste_saved_tons = bed_days_freed * 3.2 / 1000.0
    extra_patients_capacity = bed_days_freed / new_los

    return {
        "new_wait_weeks": round(pred_wait, 2),
        "wait_delta_weeks": round(pred_wait - float(sys_row["elective_wait_weeks"]), 2),
        "new_ed_4hr_pct": round(pred_ed, 2),
        "ed_delta_pct": round(pred_ed - float(sys_row["ed_4hr_pct"]), 2),
        "bed_days_freed_yr": round(bed_days_freed, 0),
        "extra_patients_yr": round(extra_patients_capacity, 0),
        "waste_saved_tons_yr": round(clinical_waste_saved_tons, 1),
    }