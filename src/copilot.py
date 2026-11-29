import pandas as pd


def generate_action_brief(
    sys_row: pd.Series,
    sim_out: dict[str, float],
    interventions: dict[str, float],
) -> str:
    """Generate a data-driven Monday-morning workplace action memo for a health system."""
    code = sys_row["system_code"]
    name = sys_row["system_name"]
    country = sys_row["country_name"]
    archetype = sys_row["archetype"]
    income_grp = sys_row["income_group"]

    bottlenecks = []
    if sys_row["vacancy_rate_pct"] >= 10.0 or sys_row["burnout_index"] >= 68.0:
        bottlenecks.append(
            f"**Severe Workforce Strain:** Clinical vacancy is **{sys_row['vacancy_rate_pct']:.1f}%** "
            f"with a burnout index of **{sys_row['burnout_index']:.1f}/100**, directly throttling emergency and surgical throughput."
        )
    if sys_row["excess_los_days"] >= 1.0:
        bottlenecks.append(
            f"**Delayed Inpatient Discharge (Resource Waste Driver):** Average stay is **{sys_row['avg_length_of_stay_days']:.1f} days** "
            f"(**+{sys_row['excess_los_days']:.1f} days** above the {income_grp} top-quartile benchmark of "
            f"**{sys_row['peer_los_benchmark']:.1f} days**), consuming avoidable pharmaceuticals, utilities, and ward capacity."
        )
    if sys_row["elective_wait_weeks"] >= 13.0:
        bottlenecks.append(
            f"**Surgical Backlog Scarring:** Median elective wait stands at **{sys_row['elective_wait_weeks']:.1f} weeks** "
            f"(**{sys_row['wait_gap_weeks']:+.1f} weeks** vs. pre-pandemic baseline)."
        )
    if sys_row["ed_4hr_pct"] < 72.0:
        bottlenecks.append(
            f"**Emergency Flow Congestion:** Only **{sys_row['ed_4hr_pct']:.1f}%** of ED patients are seen/admitted within 4 hours "
            f"(**{sys_row['ed_gap_pct']:+.1f} pct pts** vs. pre-pandemic)."
        )
    if not bottlenecks:
        bottlenecks.append(
            "**Stable Core Operations:** System operates near resilient frontier benchmarks; focus on protecting staff retention and lean inventory targets."
        )

    bottleneck_bullets = "\n".join(f"- {b}" for b in bottlenecks)

    return f"""### PulseGrid AI — Executive Workplace Action Brief
**Target System:** {name} (`{code}`, {country})  
**Operational Archetype:** {archetype} | **Recovery Status:** {sys_row['recovery_status']}  
**Baseline Scores:** Capacity Strain **{sys_row['post_strain']:.1f}/100** | Peer Resource Efficiency **{sys_row['efficiency_score']:.1f}/100**

---

#### 1. Automated Root-Cause Triage
{bottleneck_bullets}

---

#### 2. Role-Specific Workplace Transformation Playbook
1. **Hospital Operations & Capacity Director**
   - Target a **{interventions['los_cut_days']:.1f}-day reduction** in inpatient Length of Stay via criteria-led discharge and step-down community pathways.
   - Ring-fence elective day-case surgical beds to shave **{abs(sim_out['wait_delta_weeks']):.2f} weeks** off median waiting lists (projected new wait: **{sim_out['new_wait_weeks']:.1f} weeks**).
2. **Chief Nursing Officer & Workforce Planner**
   - Deploy flexible roster balancing and targeted retention to cut clinical vacancies by **{interventions['vacancy_cut_pct_pts']:.1f} percentage points** and lower staff burnout by **{interventions['burnout_cut_pts']:.1f} index points**.
   - Projected emergency department 4-hour compliance rises to **{sim_out['new_ed_4hr_pct']:.1f}%** (**{sim_out['ed_delta_pct']:+.2f} pct pts**).
3. **Clinical Supply Chain & Sustainability Lead**
   - Align stock par-levels and perishable pharmaceutical ordering with **~{sim_out['bed_days_freed_yr']:,.0f} freed occupied bed-days/year** and a **{interventions['readm_cut_pct_pts']:.1f} pct pt** drop in 30-day emergency readmissions.
   - Reallocate freed inpatient capacity to treat up to **~{sim_out['extra_patients_yr']:,.0f} additional patients/year** while preventing **~{sim_out['waste_saved_tons_yr']:,.1f} metric tons/year** of avoidable clinical waste and associated water/electricity draw.
"""