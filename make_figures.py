"""Genera EDA figures (PNG) usando src/viz.py.

Outputs:
reports/figures/*.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Prevent any accidental window pops from plt.show() calls inside viz
plt.show = lambda *args, **kwargs: None  

import pandas as pd

from src.io import read_world_indicators, save_processed
from src.cleaning import clean_world_indicators
from src.features import add_features
from src.viz import run_eda_guide


def main() -> None:
    root = Path(__file__).resolve().parent

    raw_path = root / "data" / "raw" / "world_indicators_data.csv"
    processed_path = root / "data" / "processed" / "world_indicators_2000_2018_features.csv"
    fig_dir = root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # If processed CSV doesn't exist, build it first
    if not processed_path.exists():
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df_raw = read_world_indicators(raw_path, sep="|")
        df_core, _ = clean_world_indicators(df_raw, year_start=2000, year_end=2018)
        df_final = add_features(df_core)
        save_processed(df_final, processed_path)
    else:
        df_final = pd.read_csv(processed_path)

    results = run_eda_guide(df_final, preferred_year=2018, save_dir=fig_dir)

    print(f"✅ Figures saved to: {fig_dir}")
    print("Years used:", results)


if __name__ == "__main__":
    main()