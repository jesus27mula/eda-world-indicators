import pandas as pd
from .utils import standardize_columns, assert_columns

DROP_COLS_DEFAULT = ["electric_power_consumption_(kwh_per_capita)"]

CORE_COLS_DEFAULT = [
    "birth_rate,_crude_(per_1,000_people)",
    "death_rate,_crude_(per_1,000_people)",
    "gdp_(usd)",
    "gdp_per_capita_(usd)",
    "individuals_using_the_internet_(%_of_population)",
    "infant_mortality_rate_(per_1,000_live_births)",
    "life_expectancy_at_birth_(years)",
    "population_density_(people_per_sq._km_of_land_area)",
    "unemployment_(%_of_total_labor_force)_(modeled_ilo_estimate)",
]

ID_COLS = ["country_name", "country_code", "region", "incomegroup", "year"]

def filter_years(df: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    out = df.copy()
    out["year"] = out["year"].astype(int)
    return out[out["year"].between(start, end)].copy()

def cast_categories(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["country_name", "country_code", "region", "incomegroup"]:
        if c in out.columns:
            out[c] = out[c].astype("category")
    return out

def get_numeric_cols(df: pd.DataFrame) -> list[str]:
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if "year" in num_cols:
        num_cols.remove("year")
    return num_cols

def interpolate_inside_by_country(df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    """
    Imputacion de missing values:
    - ordena por pais + año
    - interpola solo huecos internos (limit_area='inside')
    """
    out = df.sort_values(["country_code", "year"]).copy()
    out[num_cols] = (
        out.groupby("country_code", group_keys=False, observed=True)[num_cols]
            .apply(lambda g: g.interpolate(method="linear", limit_area="inside"))
    )
    return out

def remove_countries_with_all_missing(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    core_cols: list[str],
) -> tuple[pd.DataFrame, dict]:
    """
    Elimina paises donde alguna columna core es 100% NaN en 2000 - 2018.
    """
    bad = set()
    reasons = {}

    for c in core_cols:
        all_missing = df_before.groupby("country_code", observed=True)[c].apply(lambda s: s.isna().all())
        bad_c = set(all_missing[all_missing].index)
        if bad_c:
            reasons[c] = sorted(list(bad_c))
        bad |= bad_c

    df_core = df_after[~df_after["country_code"].isin(bad)].copy()
    report = {
        "removed_countries_count": len(bad),
        "removed_countries_preview": sorted(list(bad))[:30],
        "removed_reasons_preview": {k: v[:10] for k, v in reasons.items()},
    }
    return df_core, report

def clean_world_indicators(
    df_raw: pd.DataFrame,
    year_start: int = 2000,
    year_end: int = 2018,
    drop_cols: list[str] = DROP_COLS_DEFAULT,
    core_cols: list[str] = CORE_COLS_DEFAULT,
) -> tuple[pd.DataFrame, dict]:
    """
    Pipeline completo:
    1) estandariza columnas
    2) checks minimos
    3) filtra años
    4) drop columnas (electricidad)
    5) categorias
    6) interpolacion por pais (inside)
    7) elimina paises con series core 100% NaN
    """
    df = standardize_columns(df_raw)

    # Checks minimos
    assert_columns(df, ["country_code", "year"])

    df = filter_years(df, year_start, year_end)

    # Drop cols (si existen)
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=c)

    df = cast_categories(df)

    # Num cols
    num_cols = get_numeric_cols(df)

    # Interpolacion
    df_imp = interpolate_inside_by_country(df, num_cols=num_cols)

    # Eliminar paises vacios (series totalmente vacias en columnas core)
    core_existing = [c for c in core_cols if c in df.columns]
    df_core, report_bad = remove_countries_with_all_missing(df_before=df, df_after=df_imp, core_cols=core_existing)

    # Report basico
    report = {
        "year_start": year_start,
        "year_end": year_end,
        "rows_period": len(df),
        "rows_core": len(df_core),
        "countries_period": df["country_code"].nunique(),
        "countries_core": df_core["country_code"].nunique(),
        "na_rate_period_top10": (df.isna().mean().sort_values(ascending=False) * 100).head(10).to_dict(),
        "na_rate_core_top10": (df_core.isna().mean().sort_values(ascending=False) * 100).head(10).to_dict(),
    }
    report.update(report_bad)

    return df_core, report