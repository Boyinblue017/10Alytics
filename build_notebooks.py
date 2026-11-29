"""Generate and pre-execute Jupyter notebooks + processed outputs for GitHub."""
import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _to_source_lines(text: str) -> list[str]:
    lines = text.strip().splitlines(keepends=True)
    return lines if lines else [""]


def build_executed_notebook(cells_spec: list[tuple[str, str]], out_path: Path) -> None:
    """Execute code cells, capture stdout + matplotlib PNGs, and write .ipynb v4 JSON."""
    env: dict = {"__name__": "__main__"}
    nb_cells = []
    exec_count = 1

    for idx, (cell_type, content) in enumerate(cells_spec):
        cell_id = f"cell-{idx:02d}"
        if cell_type == "markdown":
            nb_cells.append(
                {
                    "cell_type": "markdown",
                    "id": cell_id,
                    "metadata": {},
                    "source": _to_source_lines(content),
                }
            )
            continue

        plt.close("all")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(content, f"<{out_path.name}:{cell_id}>", "exec"), env)

        outputs = []
        stdout_text = buf.getvalue()
        if stdout_text:
            outputs.append(
                {
                    "name": "stdout",
                    "output_type": "stream",
                    "text": stdout_text.splitlines(keepends=True),
                }
            )

        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", dpi=140, bbox_inches="tight")
            b64_png = base64.b64encode(img_buf.getvalue()).decode("ascii")
            outputs.append(
                {
                    "data": {
                        "image/png": b64_png,
                        "text/plain": ["<Figure>"],
                    },
                    "metadata": {},
                    "output_type": "display_data",
                }
            )
        plt.close("all")

        nb_cells.append(
            {
                "cell_type": "code",
                "execution_count": exec_count,
                "id": cell_id,
                "metadata": {},
                "outputs": outputs,
                "source": _to_source_lines(content),
            }
        )
        exec_count += 1

    notebook_json = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.write_text(json.dumps(notebook_json, indent=2), encoding="utf-8")
    print(f"Created pre-executed notebook: {out_path}")


NB1_CELLS = [
    (
        "markdown",
        """# 01 — Data Integrity Audit & Pandemic Shock Exploratory Analysis
**PulseGrid AI Hackathon Audit Trail**

> *Disclaimer: Synthetic training dataset (2018 Q1–2024 Q4) across 32 countries and 212 regional health systems. Do not cite as real-world clinical evidence.*

### Objectives of This Notebook
1. Verify relational integrity, missing values, and duplicate counts across all 5 star-schema CSV tables.
2. Align quarterly hospital performance (`5,936 rows`) with annual Q4 workforce surveys (`1,484 rows`) without losing Q1–Q3 observations.
3. Quantify the **Two-Wave Pandemic Shock** (Acute clinical surge vs. Recovery staffing & emergency department collapse).
4. Expose longitudinal **within-system workforce burnout drivers** vs. cross-sectional Simpson's Paradox.""",
    ),
    (
        "code",
        """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.load_data import load_raw_tables, load_master_dataframe

sns.set_theme(style="whitegrid", context="notebook")
tables = load_raw_tables()
for name, tbl in tables.items():
    print(f"{name:15s} | rows={len(tbl):5d}, cols={tbl.shape[1]:2d} | nulls={int(tbl.isnull().sum().sum())} | duplicates={int(tbl.duplicated().sum())}")""",
    ),
    (
        "markdown",
        """### 1. Merged Analytical Table & Summary Statistics
Joining `fact_health_performance.csv` to `workforce.csv` on `(system_id, year == survey_year)` preserves all **5,936 region-quarter observations** with zero nulls.""",
    ),
    (
        "code",
        """df = load_master_dataframe()
(ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
df.to_csv(ROOT / "data" / "processed" / "master_health_data.csv", index=False)
print(f"Master analytical dataset shape: {df.shape} | Total nulls: {int(df.isnull().sum().sum())}")
print("-" * 72)

key_metrics = [
    "beds_per_1000", "icu_occupancy_pct", "ed_4hr_pct", "elective_wait_weeks",
    "excess_mortality_per_100k", "readmission_30d_pct", "avg_length_of_stay_days",
    "health_spend_per_capita_usd", "doctors_per_1000", "nurses_per_1000",
    "vacancy_rate_pct", "burnout_index",
]
summary_stats = df[key_metrics].agg(["count", "mean", "median", "std", "min", "max"]).T
print(summary_stats.round(2).to_string())""",
    ),
    (
        "markdown",
        """### 2. The Two-Wave Pandemic Shock Across 28 Quarters
ICU occupancy peaked during **Acute Pandemic (2020 Q2–2021 Q3)** at **81.81%**, whereas clinical vacancies (**10.80%**), staff burnout (**71.64**), and emergency 4-hour breaches hit their worst levels during **Recovery (2021 Q4–2022 Q4)**.""",
    ),
    (
        "code",
        """phase_order = ["Pre-Pandemic", "Acute Pandemic", "Recovery", "Post-Pandemic"]
phase_table = (
    df.groupby("pandemic_phase")[
        ["icu_occupancy_pct", "ed_4hr_pct", "elective_wait_weeks",
         "excess_mortality_per_100k", "burnout_index", "vacancy_rate_pct"]
    ]
    .mean()
    .loc[phase_order]
)
print(phase_table.round(2).to_string())

q_trend = (
    df.groupby(["date_id", "year_quarter"], as_index=False)[
        ["icu_occupancy_pct", "ed_4hr_pct", "elective_wait_weeks", "burnout_index", "vacancy_rate_pct"]
    ]
    .mean()
    .sort_values("date_id")
)

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
x = np.arange(len(q_trend))
axes[0].plot(x, q_trend["icu_occupancy_pct"], marker="o", lw=2.2, color="#d32f2f", label="ICU Occupancy (%)")
axes[0].plot(x, q_trend["ed_4hr_pct"], marker="s", lw=2.2, color="#1976d2", label="ED 4-Hour Target Met (%)")
axes[0].set_ylabel("Percentage (%)")
axes[0].set_title("Global Health System Shock & Lagged Emergency Flow Drop (2018 Q1–2024 Q4)", fontweight="bold")
axes[0].legend(loc="lower left")

ax2 = axes[1]
ax2_r = ax2.twinx()
l1 = ax2.plot(x, q_trend["elective_wait_weeks"], marker="^", lw=2.2, color="#6a1b9a", label="Elective Wait (Weeks)")
l2 = ax2.plot(x, q_trend["vacancy_rate_pct"], marker="d", lw=2.2, ls="--", color="#ef6c00", label="Vacancy Rate (%)")
l3 = ax2_r.plot(x, q_trend["burnout_index"], marker="o", lw=2.2, color="#2e7d32", label="Burnout Index (0–100)")
ax2_r.grid(False)
ax2.set_ylabel("Weeks / Vacancy (%)")
ax2_r.set_ylabel("Burnout Index (0–100)", color="#2e7d32")
ax2.set_xticks(x[::2])
ax2.set_xticklabels(q_trend["year_quarter"].iloc[::2], rotation=45, ha="right")
lines = l1 + l2 + l3
ax2.legend(lines, [l.get_label() for l in lines], loc="upper left")
plt.tight_layout()
(ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / "outputs" / "figures" / "01_two_wave_pandemic_timeline.png", dpi=150, bbox_inches="tight")""",
    ),
    (
        "markdown",
        """### 3. Longitudinal Within-System Workforce Drivers vs. Bed Supply Paradox
Demeaning each health system across its 28 quarters removes cross-country confounding and exposes strong operational couplings between vacancies, burnout, emergency flow, and surgical backlogs.""",
    ),
    (
        "code",
        """demeaned = df[["system_id", "icu_occupancy_pct", "ed_4hr_pct", "elective_wait_weeks", "burnout_index", "vacancy_rate_pct"]].copy()
for col in demeaned.columns[1:]:
    demeaned[col] = demeaned[col] - demeaned.groupby("system_id")[col].transform("mean")

print("Within-System Demeaned Longitudinal Correlations (28 Quarters):")
print(demeaned.drop(columns="system_id").corr().round(3).to_string())

post_sys = df[df["pandemic_phase"] == "Post-Pandemic"].groupby("system_id")[["beds_per_1000", "avg_length_of_stay_days", "elective_wait_weeks"]].mean()
print("-" * 72)
print(f"Post-Pandemic Cross-System r(beds_per_1000, avg_length_of_stay_days) = {post_sys['beds_per_1000'].corr(post_sys['avg_length_of_stay_days']):.2f}")
print(f"Post-Pandemic Cross-System r(beds_per_1000, elective_wait_weeks)     = {post_sys['beds_per_1000'].corr(post_sys['elective_wait_weeks']):.2f}")""",
    ),
]


NB2_CELLS = [
    (
        "markdown",
        """# 02 — Capacity Strain Archetypes, Efficiency Frontier & ML Simulator Validation
**PulseGrid AI Modeling & Validation Notebook**

### Models Validated in This Notebook
1. **Composite Capacity Strain Index & K-Means Clustering (`k=4`)** across 212 regional health systems.
2. **Peer-Adjusted Resource Efficiency Frontier & Avoidable Bed-Days Waste Calculator** benchmarked within World Bank income tiers.
3. **Out-of-System 5-Fold `GroupKFold` Validation** of the monotonic `HistGradientBoostingRegressor` What-If Simulator.""",
    ),
    (
        "code",
        """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.load_data import load_master_dataframe
from src.models import build_models_and_summaries, simulate_intervention

sns.set_theme(style="whitegrid", context="notebook")
master = load_master_dataframe()
artifacts = build_models_and_summaries(master)
sys_df = artifacts.system_summary
country_df = artifacts.country_summary

(ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
sys_df.to_csv(ROOT / "data" / "processed" / "system_summary_post_pandemic.csv", index=False)
print(f"Out-of-System 5-Fold GroupKFold Wait Model: R2 = {artifacts.wait_cv_r2:.3f} | MAE = {artifacts.wait_cv_mae:.2f} weeks")
print(f"Out-of-System 5-Fold GroupKFold ED Model:   R2 = {artifacts.ed_cv_r2:.3f} | MAE = {artifacts.ed_cv_mae:.2f} pct pts")""",
    ),
    (
        "markdown",
        """### 1. K-Means Operational Archetype Profiles & Country Efficiency Benchmarks""",
    ),
    (
        "code",
        """arch_table = (
    sys_df.groupby("archetype")
    .agg(
        systems=("system_id", "count"),
        strain_index=("post_strain", "mean"),
        efficiency_score=("efficiency_score", "mean"),
        wait_weeks=("elective_wait_weeks", "mean"),
        ed_4hr_pct=("ed_4hr_pct", "mean"),
        vacancy_pct=("vacancy_rate_pct", "mean"),
        avg_los_days=("avg_length_of_stay_days", "mean"),
    )
    .sort_values("strain_index", ascending=False)
)
print("Operational Archetypes (212 Regional Health Systems):")
print(arch_table.round(2).to_string())
print("-" * 72)
print("Top 8 Peer-Adjusted Resource Efficiency Countries (Population-Weighted):")
top_c = country_df.sort_values("efficiency_score", ascending=False).head(8)[
    ["country_name", "income_group", "efficiency_score", "health_spend_per_capita_usd", "elective_wait_weeks", "ed_4hr_pct", "avg_length_of_stay_days"]
]
print(top_c.round(2).to_string(index=False))""",
    ),
    (
        "markdown",
        """### 2. Visualizing the Post-Pandemic Efficiency Frontier & Archetype Separation""",
    ),
    (
        "code",
        """fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
palette = {
    "Resilient High-Performers": "#1e88e5",
    "Workforce & Backlog Spiral": "#e53935",
    "Discharge-Bottlenecked (Long LOS)": "#fb8c00",
    "Structurally Under-Resourced": "#8e24aa",
}
for arch, sub in sys_df.groupby("archetype"):
    axes[0].scatter(
        sub["vacancy_rate_pct"], sub["post_strain"],
        s=sub["avg_length_of_stay_days"] * 18, color=palette[arch],
        alpha=0.75, edgecolors="black", lw=0.6, label=f"{arch} ({len(sub)})"
    )
axes[0].set_xlabel("Clinical Vacancy Rate (%)")
axes[0].set_ylabel("Capacity Strain Index (0–100)")
axes[0].set_title("K-Means Operational Archetypes", fontweight="bold")
axes[0].legend(fontsize=8.5, loc="lower right")

for arch, sub in sys_df.groupby("archetype"):
    axes[1].scatter(
        sub["health_spend_per_capita_usd"], sub["elective_wait_weeks"],
        s=sub["avg_length_of_stay_days"] * 18, color=palette[arch],
        alpha=0.75, edgecolors="black", lw=0.6, label=arch
    )
axes[1].set_xscale("log")
axes[1].set_xlabel("Health Spend per Capita (USD, Log Scale)")
axes[1].set_ylabel("Post-Pandemic Elective Wait (Weeks)")
axes[1].set_title("Spending vs. Elective Waiting List Frontier", fontweight="bold")
plt.tight_layout()
(ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / "outputs" / "figures" / "02_archetypes_and_frontier.png", dpi=150, bbox_inches="tight")""",
    ),
    (
        "markdown",
        """### 3. Sample Intervention Simulation (`GBR-R05` — Highest-Strain System)""",
    ),
    (
        "code",
        """target = sys_df.sort_values("post_strain", ascending=False).iloc[0]
sim = simulate_intervention(
    artifacts, target,
    vacancy_cut_pct_pts=2.5, burnout_cut_pts=5.0,
    los_cut_days=1.0, readm_cut_pct_pts=1.0,
)
print(f"Target System: {target['system_code']} ({target['system_name']}) | Archetype: {target['archetype']}")
for k, v in sim.items():
    print(f"  {k:24s}: {v}")""",
    ),
]


if __name__ == "__main__":
    build_executed_notebook(NB1_CELLS, NOTEBOOKS_DIR / "01_data_audit_and_eda.ipynb")
    build_executed_notebook(NB2_CELLS, NOTEBOOKS_DIR / "02_modeling_and_frontier.ipynb")
    print("All notebooks, figures, and processed CSVs generated successfully!")