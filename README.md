# PulseGrid AI — Healthcare Capacity, Workforce Resilience & Green-Supply Co-Pilot

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B.svg)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)
![Status](https://img.shields.io/badge/Hackathon-Prototype%20Ready-success.svg)

> **Live Interactive Prototype:** `[Insert Streamlit Cloud URL Here]`  
> **Pitch Deck / Demo Video:** `[Insert Loom / YouTube / Slides Link Here]`

---

## 1. Executive Summary & Workplace Problem

Healthcare providers face a dual post-pandemic crisis: **expanding clinical capacity** to clear surgical waiting lists and emergency bottlenecks while **curbing avoidable medical supply waste, over-procurement, utility consumption, and clinical waste**. Every unnecessary inpatient bed-day and preventable 30-day emergency readmission consumes pharmaceuticals, single-use consumables, electricity, and water—while worsening clinical staff burnout.

**PulseGrid AI** transforms static hospital reporting into an **AI-driven workplace decision co-pilot** across **32 countries, 212 regional health systems, and 151,188 hospitals** (2018 Q1–2024 Q4). Instead of backward-looking spreadsheets, hospital leaders get proactive strain triage, peer-adjusted efficiency benchmarking, real-time "What-If" intervention simulation, and automated operational action plans.

### Target Workplace Users
* **Hospital Operations & Capacity Directors:** Detect early ICU and inpatient discharge bottlenecks before they cascade into emergency department (ED) 4-hour breaches and elective surgery backlogs.
* **Chief Nursing Officers & Workforce Planners:** Quantify how clinical vacancy rates and staff burnout spikes degrade emergency throughput and waiting times, enabling targeted retention interventions.
* **Clinical Procurement & Sustainability Leads:** Pinpoint excess inpatient Length of Stay (LOS) and emergency readmissions to eliminate avoidable pharmaceutical dispensing, consumable waste, utility draw, and clinical waste.

---

## 2. Key Empirical Insights from the Data

1. **The Two-Wave Pandemic Shock (Lagged Workforce & ED Collapse):**
   * **Wave 1 — Acute Clinical Surge (2020 Q2–2021 Q3):** Mean ICU occupancy surged from **72.31%** (Pre-Pandemic) to **81.81%**, while median elective waits jumped from **9.15 weeks** to **15.16 weeks**.
   * **Wave 2 — Recovery Staffing Crisis (2021 Q4–2022 Q4):** Even as ICU pressure eased, clinical vacancies peaked at **10.80%** and staff burnout hit **71.64 / 100**, driving ED 4-hour compliance down to **65.09%** (from **81.09%** pre-pandemic).
   * **Post-Pandemic Scarring (2023 Q1–2024 Q4):** Global ICU occupancy normalized (**72.15%**), but structural scarring persists in ED compliance (**70.28%**), elective waits (**12.24 weeks**), burnout (**65.64**), and vacancies (**8.65%**).
2. **Workforce Burnout Drives Operational Bottlenecks:**
   * Longitudinal within-system analysis across all 28 quarters shows clinical vacancies and burnout move in lockstep (**r = 0.76**), and rising burnout strongly degrades ED 4-hour compliance (**r = -0.65**) and inflates elective waiting lists (**r = +0.63**).
3. **Bed Supply Alone Does Not Clear Waiting Lists (Resource Waste Signal):**
   * Post-pandemic hospital bed density (`beds_per_1000`) correlates strongly with longer inpatient stays (`avg_length_of_stay_days`, **r = 0.88**) rather than shorter elective waits. Trimming avoidable bed-days unlocks capacity without building new wards.
4. **Quantified Global Impact & Scalability:**
   * Across the dataset's **212 health systems** serving **4.93 billion people**, closing just **25% of excess Length of Stay** relative to World Bank income-group top-quartile benchmarks unlocks an estimated **~337.1 million occupied bed-days per year**—expanding patient access while preventing hundreds of millions of bed-days of avoidable medical consumable, pharmaceutical, water, electricity, and clinical waste.

---

## 3. Solution Architecture & AI Models

PulseGrid AI combines interpretable machine learning with an interactive 4-step workplace workflow:

1. **Composite Capacity Strain & Archetype Classifier (`scikit-learn` PCA + K-Means):**
   * Synthesizes ICU occupancy, elective wait weeks, inverted ED 4-hour compliance, and clinical vacancy rates into a **0–100 Capacity Strain Index**, segmenting all 212 regions into four operational archetypes (*Resilient High-Performers*, *Workforce Burnout Spiral*, *Discharge-Bottlenecked*, and *Structurally Under-Resourced*).
2. **Pandemic Shock Absorption & Recovery Tracker:**
   * Measures each system's acute shock amplitude against post-pandemic trajectory to distinguish fully recovered systems (e.g., Norway, Germany, Finland, New Zealand) from chronically strained systems.
3. **Peer-Adjusted Resource Efficiency & Green-Waste Frontier:**
   * Benchmarks each region against peers within the same **World Bank income group** and spending tier (`health_spend_per_capita_usd`), converting excess inpatient Length of Stay and 30-day readmissions into **Avoidable Bed-Days per 1,000 Population**.
4. **Interactive "What-If" Simulator & AI Action Co-Pilot (`GradientBoostingRegressor` + Automated Playbooks):**
   * Allows hospital planners to adjust staffing vacancy, burnout, and discharge efficiency sliders to predict real-time improvements in **elective wait weeks**, **ED 4-hour compliance**, and **resource waste reduction**, then exports a Monday-morning **Operations & Procurement Action Brief**. Includes custom CSV upload support so external hospitals can onboard immediately.

---

## 4. Dataset Overview & Star Schema

| Table | File | Grain | Rows | Primary Key |
| :--- | :--- | :--- | ---: | :--- |
| `country` | `data/raw/country.csv` | One row per reference country | 32 | `country_id` |
| `date` | `data/raw/date.csv` | One row per calendar quarter (2018 Q1–2024 Q4) | 28 | `date_id` |
| `health_system` | `data/raw/health_system.csv` | One row per regional health system | 212 | `system_id` |
| `health_performance` | `data/raw/fact_health_performance.csv` | One row per health system region per quarter | 5,936 | `perf_id` |
| `workforce` | `data/raw/workforce.csv` | One row per health system region per annual Q4 staff survey | 1,484 | `workforce_id` |

> **Synthetic Data Disclaimer:** *This dataset is synthetic and simulated for a training challenge. Country names and macro reference attributes (WHO region, World Bank income group, OECD/EU membership, population) reflect public sources, while all regional health system performance, workforce, and spending trajectories are simulated. Do not cite these figures as real-world clinical or policy evidence.*

---

## 5. Repository Structure

```text
pulsegrid-ai-hackathon/
├── app.py                              # Main Streamlit AI Workplace Co-Pilot application
├── data/
│   ├── raw/                            # Original UTF-8-BOM CSV files + DATA_DICTIONARY.md
│   │   ├── country.csv
│   │   ├── date.csv
│   │   ├── health_system.csv
│   │   ├── fact_health_performance.csv
│   │   ├── workforce.csv
│   │   └── DATA_DICTIONARY.md
│   └── processed/                      # Merged analytical dataset & precomputed model scores
├── src/
│   ├── load_data.py                    # BOM-safe CSV ingestion, grain alignment & validation
│   ├── models.py                       # Strain Index, Efficiency Frontier & ML What-If Simulator
│   └── copilot.py                      # Automated Capacity, Staffing & Waste Action Brief generator
├── notebooks/
│   ├── 01_data_audit_and_eda.ipynb     # Data integrity checks & pandemic phase dynamics
│   └── 02_modeling_and_frontier.ipynb  # Clustering, panel drivers & efficiency validation
├── outputs/
│   └── figures/                        # High-resolution charts for documentation & pitch deck
├── requirements.txt                    # Python dependencies
└── README.md
```

---

## 6. Quickstart & Local Installation

### Prerequisites
* Python 3.10 or higher
* Git

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<YOUR-USERNAME>/pulsegrid-ai-hackathon.git
   cd pulsegrid-ai-hackathon
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure raw filenames match the pipeline:**
   Place the five CSV files inside `data/raw/` (rename `country (1).csv` to `country.csv` if needed).

5. **Launch the interactive Streamlit Co-Pilot:**
   ```bash
   streamlit run app.py
   ```
   The app will open automatically at `http://localhost:8501`.

---

## 7. Team & Acknowledgements

* **`<Team Member 1>`** — Data Engineering & ML Modeling (`[GitHub]` | `[LinkedIn]`)
* **`<Team Member 2>`** — Health Economics & Efficiency Frontier (`[GitHub]` | `[LinkedIn]`)
* **`<Team Member 3>`** — Product Design, Streamlit UX & Pitch (`[GitHub]` | `[LinkedIn]`)

Built for the **10Alytics Healthcare Capacity, Resilience & Resource Efficiency Hackathon**.