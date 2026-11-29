# PulseGrid AI

**Healthcare Capacity, Workforce Resilience and Resource-Efficiency Co-Pilot**

PulseGrid AI is an interactive Streamlit prototype for exploring synthetic health-system performance data. It helps users compare regional systems across the pandemic timeline, identify potential capacity and workforce pressures, explore efficiency indicators, and simulate hypothetical operational changes.

> **Live dashboard:** [Open PulseGrid AI](https://10alytics-dtjrd2zoiu43nkfmbsk5ar.streamlit.app/)

> **Important:** The dataset is synthetic and intended for a training challenge. Health-system regions and all performance, workforce and spending trajectories are simulated. The application is a demonstration and must not be used as clinical, operational, procurement or policy advice.

## Table of contents

- [Challenge background](#challenge-background)
- [Project objective](#project-objective)
- [Who the prototype is for](#who-the-prototype-is-for)
- [What the application does](#what-the-application-does)
- [Data at a glance](#data-at-a-glance)
- [Analytical approach](#analytical-approach)
- [Run the application](#run-the-application)
- [Custom CSV upload](#custom-csv-upload)
- [Project structure](#project-structure)
- [Assumptions and limitations](#assumptions-and-limitations)

## Challenge background

Healthcare providers must expand capacity to serve growing populations while maintaining the availability of essential medical supplies. The COVID-19 pandemic placed systems under exceptional pressure: intensive care units faced surges, emergency department targets were missed, elective waiting lists grew, and clinical staff experienced increased workload and burnout.

Capacity has a resource cost. Additional care consumes pharmaceuticals, medical supplies, electricity and water, and produces clinical waste. Poor visibility of resource use can contribute to expired medicines, wasted consumables and unnecessary procurement. Conversely, avoidable inpatient stays and readmissions can tie up beds and consume supplies that could support other patients.

The challenge is to use data to help providers understand pressure on capacity and workforce, make better use of existing resources, protect essential supply availability, and reduce avoidable waste and environmental impact.

## Project objective

The project explores health-system performance across multiple countries to:

1. Identify systems showing the greatest signs of capacity strain.
2. Compare pandemic shock and post-pandemic recovery patterns.
3. Examine resource-efficiency indicators relative to health spending and workforce inputs.
4. Explore relationships among spending, workforce pressure, waiting times, emergency flow and length of stay.
5. Demonstrate how hypothetical workforce and discharge interventions could affect selected capacity indicators.
6. Translate the analysis into a concise, role-oriented operational action brief.

The application is intended to support exploration and discussion. It does not establish that any intervention will cause the forecast changes shown.

## Who the prototype is for

- **Health-system and hospital operations leaders** exploring elective waits, emergency flow and potential discharge bottlenecks.
- **Workforce planners and nursing leaders** examining vacancy and burnout measures alongside service outcomes.
- **Procurement and sustainability teams** considering how potential changes in bed use could affect supply and waste planning.
- **Analysts and learners** exploring a reproducible example of data preparation, descriptive analysis and applied machine learning.

## What the application does

The Streamlit dashboard has four main sections. Sidebar filters apply across the system-level views and let users select WHO region, World Bank income group and healthcare financing model.

### 1. Command Center & Recovery

- Shows headline indicators for selected systems, including post-pandemic strain, elective waits, emergency department (ED) four-hour compliance and estimated avoidable bed-days.
- Plots quarterly ICU occupancy, ED compliance, elective waits, workforce vacancies and burnout.
- Provides a system leaderboard, ordered by post-pandemic strain.

### 2. Efficiency & Green-Waste Frontier

- Compares health spending per capita with elective waiting times.
- Summarizes the operational archetypes assigned to systems.
- Displays higher-scoring countries on the project's relative efficiency measure.

### 3. AI What-If Workplace Simulator

For a selected system, users can adjust hypothetical reductions in:

- Clinical vacancy rate (percentage points)
- Staff burnout index (points)
- Inpatient length of stay (days)
- 30-day readmission rate (percentage points)

The simulator displays estimated changes in elective waiting time and ED four-hour compliance, plus bed-day, patient-capacity and clinical-waste proxies. These are scenario outputs, not guaranteed outcomes.

### 4. Action Co-Pilot & CSV Onboarding

- Generates a downloadable Markdown action brief for the selected system and scenario.
- Accepts a custom CSV, checks for required indicator columns, and previews up to 20 rows.

The current upload feature performs column validation and preview only. It does **not** run the forecasting models on uploaded data or produce custom-system diagnostics.

## Data at a glance

The dataset covers **32 countries**, **212 fictional regional health systems** and **28 calendar quarters** from **2018 Q1 through 2024 Q4**. It contains 5,936 quarterly system records and 1,484 annual workforce survey records.

| Table | File | Grain | Rows | Primary key |
|---|---|---|---:|---|
| Country | `data/raw/country.csv` | One row per reference country | 32 | `country_id` |
| Date | `data/raw/date.csv` | One row per calendar quarter | 28 | `date_id` |
| Health system | `data/raw/health_system.csv` | One row per fictional regional system | 212 | `system_id` |
| Health performance | `data/raw/fact_health_performance.csv` | One row per system per quarter | 5,936 | `perf_id` |
| Workforce | `data/raw/workforce.csv` | One row per system per annual survey | 1,484 | `workforce_id` |

The quarterly performance table includes, among other fields, ICU occupancy, ED four-hour compliance, elective waiting time, readmissions, length of stay, beds per 1,000 people and health spending per capita. Workforce measures include doctors and nurses per 1,000 people, clinical vacancy rate, burnout index and international recruitment share.

Workforce records are collected annually in Q4. The data loader joins each annual record to all four quarters in its survey year so that workforce measures can be explored alongside quarterly performance.

For field definitions, units, relationships and pandemic phase dates, see [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md).

### Pandemic phases in the dataset

| Phase | Period |
|---|---|
| Pre-Pandemic | 2018 Q1–2020 Q1 |
| Acute Pandemic | 2020 Q2–2021 Q3 |
| Recovery | 2021 Q4–2022 Q4 |
| Post-Pandemic | 2023 Q1–2024 Q4 |

## Analytical approach

The data pipeline is implemented in [`src/load_data.py`](src/load_data.py), with model calculations in [`src/models.py`](src/models.py).

### Capacity strain index

The prototype standardizes five quarterly indicators—ICU occupancy, elective wait, the inverse of ED four-hour compliance, vacancy rate and burnout—then averages the standardized values. The average is transformed to a 0–100 scale centered at 50 and clipped to that range. Higher values indicate greater relative strain within this dataset.

### Pandemic shock and recovery summaries

For each system, the model compares pre-pandemic, crisis-period (acute pandemic plus recovery) and post-pandemic averages. It calculates recovery relative to the system's peak strain and pre-pandemic baseline, then assigns one of three labels: **Recovered**, **Partial Recovery** or **Persistent Strain**. These labels follow thresholds in the code and are descriptive categories, not external clinical standards.

### Operational archetypes

K-Means groups systems using post-pandemic strain, vacancy rate, average length of stay and health spending per capita. The four clusters are assigned descriptive labels based on their average characteristics:

- Resilient High-Performers
- Workforce & Backlog Spiral
- Discharge-Bottlenecked (Long LOS)
- Structurally Under-Resourced

Cluster labels are heuristic interpretations of cluster averages; they are not validated clinical classifications.

### Relative resource-efficiency score

A Ridge regression estimates a relative performance score from standardized spending and resource inputs (doctors, nurses and beds per 1,000 people). The score is based on residual performance involving ED compliance, elective waits, readmissions and length of stay. It is scaled and clipped for presentation.

This is a comparative score within the synthetic dataset, not a formal causal estimate or validated data-envelopment-analysis frontier. A high score should not be interpreted as proof that a system is optimally resourced.

### Waste and capacity proxies

The model calculates income-group 25th-percentile benchmarks for length of stay and readmissions, then estimates excess above those benchmarks. It converts these excesses into an avoidable-bed-day estimate and applies an assumed **3.2 kg of clinical waste per bed-day** to produce a waste estimate.

These are illustrative proxies. In particular, the bed-day calculation uses regional bed supply and ICU occupancy as inputs; it is not derived from patient-level occupied bed-days or audited waste records. The dataset does not track actual inventory, expired stock, procurement orders, utility consumption or measured environmental emissions.

### What-if forecasting

Two `HistGradientBoostingRegressor` models estimate changes in elective waiting time and ED compliance. They use quarterly changes from each system's pre-pandemic baseline and are evaluated using five-fold `GroupKFold` cross-validation grouped by system, so records from a system are held out together during a fold.

The interactive simulator compares a system's current feature values with user-adjusted values. It combines model estimates with additional rule-based adjustments and caps to calculate the displayed scenario outputs. The forecasts are exploratory and should not be treated as causal effects or operational commitments.

## Run the application

### Requirements

- Python 3.10 or later
- The packages listed in [`requirements.txt`](requirements.txt)

### Install and start

From the project directory, create and activate a virtual environment, install dependencies, and start Streamlit:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit prints a local URL (normally `http://localhost:8501`) when the app is ready. The first run loads the CSV files and builds the summaries and models, so startup may take a little time.

### Data files

The five CSV files must be present in `data/raw/`. The loader accepts `country.csv` or `country (1).csv`; the other expected filenames are `date.csv`, `health_system.csv`, `fact_health_performance.csv` (or `health_performance.csv`) and `workforce.csv`. Files are read with UTF-8 BOM handling.

## Custom CSV upload

The upload form requires these exact column names:

| Column | Meaning |
|---|---|
| `icu_occupancy_pct` | ICU occupancy percentage |
| `ed_4hr_pct` | ED four-hour compliance percentage |
| `elective_wait_weeks` | Elective wait in weeks |
| `vacancy_rate_pct` | Clinical vacancy rate percentage |
| `burnout_index` | Burnout index |

The UI copy also mentions `avg_length_of_stay_days`, but the current validation does not require that field. Upload a `.csv` file; the app reports missing required columns or displays the number of records and a preview. No assumptions about units, valid ranges or row grain are currently checked.

## Project structure

```text
10Alytics/
├── app.py                         # Streamlit dashboard and user interactions
├── requirements.txt               # Python dependencies
├── README.md
├── data/
│   ├── DATA_DICTIONARY.md          # Data definitions and caveats
│   ├── raw/                        # Source challenge CSV files
│   └── processed/                  # Reserved for processed outputs
├── src/
│   ├── __init__.py
│   ├── copilot.py                  # Action brief generator
│   ├── load_data.py                # CSV loading and table joins
│   └── models.py                   # Summaries, scores and simulator
├── notebooks/
│   ├── 01_data_audit_and_eda.ipynb
│   └── 02_modeling_and_frontier.ipynb
└── outputs/                        # Reserved for exported analysis and figures
```

## Assumptions and limitations

- **Synthetic observations:** Health-system regions and the performance, workforce and spending trajectories are simulated. Country names and selected country reference attributes make the challenge scenario familiar but do not make the simulated results real.
- **Not clinical evidence:** Do not use the dashboard to make patient-care decisions, clinical recommendations or resource-allocation decisions.
- **Association is not causation:** Trends, correlations, cluster membership and model forecasts do not prove that one measure causes another.
- **Proxy-based waste estimates:** No patient-level utilization, inventory, procurement, expiry, energy, water or measured waste data are included. Bed-day and waste estimates depend on modeling assumptions.
- **Simplified comparisons:** Systems differ in context and case mix. Scores and archetypes are relative to this dataset and should not be used as league tables for real organizations.
- **CSV onboarding is limited:** Custom uploads are validated and previewed; they are not currently passed through the models.
- **No production safeguards:** This prototype does not provide authentication, governance, privacy controls, audit trails or clinical validation for real health data.

Built for the **10Alytics Healthcare Capacity, Resilience & Resource Efficiency Hackathon**.
