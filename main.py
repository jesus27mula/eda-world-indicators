from pathlib import Path
import os

from src.io import read_world_indicators, save_processed
from src.cleaning import clean_world_indicators
from src.features import add_features


def main() -> None:
    root = Path(__file__).resolve().parent

    raw_path = root / "data" / "raw" / "world_indicators_data.csv"
    out_path = root / "data" / "processed" / "world_indicators_2000_2018_features.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = read_world_indicators(raw_path, sep="|")
    df_core, report = clean_world_indicators(df_raw, year_start=2000, year_end=2018)
    df_final = add_features(df_core)

    save_processed(df_final, out_path)

    # Resumen corto
    print(f"✅ Saved: {out_path}")
    print(
        "Countries (period):", report.get("countries_period"),
        "| Countries (core):", report.get("countries_core"),
        "| Removed (all-missing series):", report.get("removed_countries_count"),
    )


if __name__ == "__main__":
    main()