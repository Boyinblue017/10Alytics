from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"


def _resolve_csv(raw_dir: Path, candidates: list[str]) -> Path:
    """Find the first matching filename in data/raw/ or fallback to project root."""
    for name in candidates:
        p = raw_dir / name
        if p.exists():
            return p
    for name in candidates:
        p = PROJECT_ROOT / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find any of {candidates} inside {raw_dir} or {PROJECT_ROOT}."
    )


def load_raw_tables(raw_dir: Path = DEFAULT_RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load all five star-schema CSV tables safely with UTF-8 BOM handling."""
    country_path = _resolve_csv(raw_dir, ["country.csv", "country (1).csv"])
    date_path = _resolve_csv(raw_dir, ["date.csv"])
    hs_path = _resolve_csv(raw_dir, ["health_system.csv"])
    perf_path = _resolve_csv(
        raw_dir, ["fact_health_performance.csv", "health_performance.csv"]
    )
    wf_path = _resolve_csv(raw_dir, ["workforce.csv"])

    return {
        "country": pd.read_csv(country_path, encoding="utf-8-sig"),
        "date": pd.read_csv(date_path, encoding="utf-8-sig"),
        "health_system": pd.read_csv(hs_path, encoding="utf-8-sig"),
        "performance": pd.read_csv(perf_path, encoding="utf-8-sig"),
        "workforce": pd.read_csv(wf_path, encoding="utf-8-sig"),
    }


def load_master_dataframe(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Merge quarterly performance with annual workforce and reference dimensions."""
    tables = load_raw_tables(raw_dir)
    country = tables["country"]
    date = tables["date"]
    hs = tables["health_system"]
    perf = tables["performance"]
    wf = tables["workforce"]

    # Join quarterly performance (5,936 rows) to annual workforce (1,484 rows)
    # on (system_id, calendar year == survey_year) to preserve all 4 quarters per year.
    master = (
        perf.merge(date, on="date_id", how="left")
        .merge(hs.drop(columns=["country_id"]), on="system_id", how="left")
        .merge(country, on="country_id", how="left")
        .merge(
            wf.drop(columns=["workforce_id", "country_id", "date_id"]),
            left_on=["system_id", "year"],
            right_on=["system_id", "survey_year"],
            how="left",
        )
    )

    return master.sort_values(["system_id", "date_id"]).reset_index(drop=True)