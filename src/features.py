import numpy as np
import pandas as pd
from .utils import assert_columns

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "country_code", "region", "year",
        "birth_rate,_crude_(per_1,000_people)",
        "death_rate,_crude_(per_1,000_people)",
        "gdp_per_capita_(usd)",
        "individuals_using_the_internet_(%_of_population)",
        "life_expectancy_at_birth_(years)",
    ]
    assert_columns(df, required)

    out = df.sort_values(["country_code", "year"]).copy()

    out["natural_increase_per_1000"] = (
        out["birth_rate,_crude_(per_1,000_people)"]
        - out["death_rate,_crude_(per_1,000_people)"]
    )

    out["log_gdp_pc"] = np.log1p(out["gdp_per_capita_(usd)"])

    out["gdp_pc_yoy_pct"] = (
        out.groupby("country_code")["gdp_per_capita_(usd)"].pct_change() * 100
    )

    out["internet_yoy_pp"] = (
        out.groupby("country_code", observed=True)["individuals_using_the_internet_(%_of_population)"].diff()
    )

    # baseline = primer valor (ordenado por year)
    base_lifeexp = out.groupby("country_code", observed=True)["life_expectancy_at_birth_(years)"].transform("first")
    out["lifeexp_change_since_first"] = out["life_expectancy_at_birth_(years)"] - base_lifeexp

    out["gdp_pc_region_gap"] = (
        out["gdp_per_capita_(usd)"]
        - out.groupby(["region", "year"], observed=True)["gdp_per_capita_(usd)"].transform("mean")
    )

    out["gdp_pc_roll3"] = (
        out.groupby("country_code", observed=True)["gdp_per_capita_(usd)"]
            .transform(lambda s: s.rolling(3, min_periods=2).mean())
    )

    return out