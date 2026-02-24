"""
viz.py
Helpers for EDA plots (World Indicators 2000 - 2018 project)
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# seaborn is optional (used for nicer boxplots/hist)
try:
    import seaborn as sns  # type: ignore
    _HAS_SNS = True
except Exception:
    sns = None
    _HAS_SNS = False


# -----------------------------
# Utilities
# -----------------------------
def set_style() -> None:
    """Set a pleasant plotting style (uses seaborn if available)."""
    if _HAS_SNS:
        sns.set_theme(style="whitegrid", context="notebook")
    else:
        plt.style.use("default")


def _ensure_year_int(df: pd.DataFrame, year_col: str = "year") -> pd.DataFrame:
    out = df.copy()
    if year_col in out.columns:
        out[year_col] = out[year_col].astype(int)
    return out


def _savefig(save_path: Optional[Path]) -> None:
    if save_path is None:
        return
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def pick_year_with_coverage(
    df: pd.DataFrame,
    cols: list[str],
    preferred_year: int,
    year_col: str = "year",
    min_coverage: float = 0.7,
) -> int:
    """
    Return preferred_year if enough rows have non-NaN for all cols.
    Otherwise return the most recent year meeting min_coverage.
    """
    if year_col not in df.columns:
        raise KeyError(f"Column '{year_col}' not found.")
    df = _ensure_year_int(df, year_col)
    years = sorted(df[year_col].unique())
    if preferred_year not in years:
        preferred_year = max(years)

    def coverage_for_year(y: int) -> float:
        sub = df[df[year_col] == y]
        ok = sub[cols].notna().all(axis=1)
        return float(ok.mean()) if len(sub) else 0.0

    cov_pref = coverage_for_year(preferred_year)
    if cov_pref >= min_coverage:
        return int(preferred_year)

    # find most recent year that meets threshold
    for y in reversed(years):
        if coverage_for_year(int(y)) >= min_coverage:
            return int(y)

    # fallback: the year with max coverage
    best = max(years, key=lambda y: coverage_for_year(int(y)))
    return int(best)


def _top_bottom(
    df: pd.DataFrame,
    value_col: str,
    label_col: str,
    top_n: int = 10,
    bottom_n: int = 10,
) -> pd.DataFrame:
    tmp = df[[label_col, value_col]].dropna().copy()
    top = tmp.nlargest(top_n, value_col)
    bottom = tmp.nsmallest(bottom_n, value_col)
    out = pd.concat([top, bottom], axis=0)
    return out


# -----------------------------
# 1) Wealth vs Health (2 scatters)
# -----------------------------
def plot_wealth_vs_health(
    df: pd.DataFrame,
    preferred_year: int = 2017,
    year_col: str = "year",
    gdp_log_col: str = "log_gdp_pc",
    life_col: str = "life_expectancy_at_birth_(years)",
    infant_col: str = "infant_mortality_rate_(per_1,000_live_births)",
    min_coverage: float = 0.7,
    fit_line: bool = True,
    save_dir: Optional[Path] = None,
) -> dict:
    """
    Two scatter plots for a selected year:
    - log_gdp_pc vs life expectancy
    - log_gdp_pc vs infant mortality
    Returns dict with the year actually used.
    """
    set_style()
    df = _ensure_year_int(df, year_col)

    year_life = pick_year_with_coverage(df, [gdp_log_col, life_col], preferred_year, year_col, min_coverage)
    year_infant = pick_year_with_coverage(df, [gdp_log_col, infant_col], preferred_year, year_col, min_coverage)

    # Life expectancy scatter
    sub = df[df[year_col] == year_life][[gdp_log_col, life_col]].dropna()
    plt.figure(figsize=(7, 4))
    plt.scatter(sub[gdp_log_col], sub[life_col], alpha=0.7)
    plt.xlabel(gdp_log_col)
    plt.ylabel(life_col)
    plt.title(f"{year_life} — {life_col} vs {gdp_log_col}")
    plt.grid(alpha=0.25)

    if fit_line and len(sub) >= 2:
        m, b = np.polyfit(sub[gdp_log_col], sub[life_col], 1)
        xs = np.linspace(sub[gdp_log_col].min(), sub[gdp_log_col].max(), 100)
        plt.plot(xs, m * xs + b, linewidth=2)
    _savefig(Path(save_dir) / "wealth_vs_life_expectancy.png" if save_dir else None)
    plt.show()

    # Infant mortality scatter
    sub = df[df[year_col] == year_infant][[gdp_log_col, infant_col]].dropna()
    plt.figure(figsize=(7, 4))
    plt.scatter(sub[gdp_log_col], sub[infant_col], alpha=0.7)
    plt.xlabel(gdp_log_col)
    plt.ylabel(infant_col)
    plt.title(f"{year_infant} — {infant_col} vs {gdp_log_col}")
    plt.grid(alpha=0.25)

    if fit_line and len(sub) >= 2:
        m, b = np.polyfit(sub[gdp_log_col], sub[infant_col], 1)
        xs = np.linspace(sub[gdp_log_col].min(), sub[gdp_log_col].max(), 100)
        plt.plot(xs, m * xs + b, linewidth=2)
    _savefig(Path(save_dir) / "wealth_vs_infant_mortality.png" if save_dir else None)
    plt.show()

    return {"year_life": year_life, "year_infant": year_infant}


# -----------------------------
# 2) Life expectancy improvement (Top/Bottom 10)
# -----------------------------
def plot_lifeexp_improvement_rank(
    df: pd.DataFrame,
    preferred_year: int = 2017,
    year_col: str = "year",
    value_col: str = "lifeexp_change_since_first",
    label_col: str = "country_name",
    min_coverage: float = 0.7,
    top_n: int = 10,
    bottom_n: int = 10,
    save_dir: Optional[Path] = None,
) -> dict:
    set_style()
    df = _ensure_year_int(df, year_col)

    year_used = pick_year_with_coverage(df, [value_col], preferred_year, year_col, min_coverage)
    sub = df[df[year_col] == year_used].copy()
    tb = _top_bottom(sub, value_col=value_col, label_col=label_col, top_n=top_n, bottom_n=bottom_n)

    # Sort for nicer barh
    tb = tb.sort_values(value_col)

    plt.figure(figsize=(8, 6))
    plt.barh(tb[label_col].astype(str), tb[value_col])
    plt.title(f"{year_used} — Top/Bottom {top_n}/{bottom_n}: {value_col}")
    plt.xlabel(value_col)
    plt.grid(axis="x", alpha=0.25)
    _savefig(Path(save_dir) / "lifeexp_improvement_top_bottom.png" if save_dir else None)
    plt.show()
    return {"year_used": year_used}


# -----------------------------
# 3) Regional gap (Top/Bottom + boxplot by region)
# -----------------------------
def plot_gdp_region_gap(
    df: pd.DataFrame,
    preferred_year: int = 2017,
    year_col: str = "year",
    gap_col: str = "gdp_pc_region_gap",
    label_col: str = "country_name",
    region_col: str = "region",
    min_coverage: float = 0.7,
    top_n: int = 10,
    bottom_n: int = 10,
    save_dir: Optional[Path] = None,
) -> dict:
    set_style()
    df = _ensure_year_int(df, year_col)

    year_used = pick_year_with_coverage(df, [gap_col], preferred_year, year_col, min_coverage)
    sub = df[df[year_col] == year_used].copy()

    # Top/Bottom global
    tb = _top_bottom(sub, value_col=gap_col, label_col=label_col, top_n=top_n, bottom_n=bottom_n)
    tb = tb.sort_values(gap_col)

    plt.figure(figsize=(8, 6))
    plt.barh(tb[label_col].astype(str), tb[gap_col])
    plt.title(f"{year_used} — Top/Bottom {top_n}/{bottom_n}: {gap_col}")
    plt.xlabel(gap_col)
    plt.grid(axis="x", alpha=0.25)
    _savefig(Path(save_dir) / "gdp_region_gap_top_bottom.png" if save_dir else None)
    plt.show()

    # Boxplot by region
    box = sub[[region_col, gap_col]].dropna().copy()
    if len(box) > 0:
        # Order by median for readability
        order = box.groupby(region_col)[gap_col].median().sort_values().index.tolist()

        plt.figure(figsize=(10, 5))
        if _HAS_SNS:
            sns.boxplot(data=box, x=region_col, y=gap_col, order=order, palette="tab20", linewidth=1)
        else:
            # matplotlib fallback
            regions = [str(r) for r in order]
            data = [box[box[region_col].astype(str) == r][gap_col].values for r in regions]
            bp = plt.boxplot(data, labels=regions, patch_artist=True, showfliers=False)
            for patch in bp["boxes"]:
                patch.set_alpha(0.8)

        plt.title(f"{year_used} — {gap_col} por region")
        plt.xlabel("")
        plt.ylabel(gap_col)
        plt.xticks(rotation=35, ha="right")
        plt.grid(axis="y", alpha=0.25)
        _savefig(Path(save_dir) / "gdp_region_gap_boxplot_by_region.png" if save_dir else None)
        plt.show()

    return {"year_used": year_used}


# -----------------------------
# 4) Digitalization (levels + YoY pp) for representative countries
# -----------------------------
def select_representative_countries_by_region(
    df_year: pd.DataFrame,
    gdp_pc_col: str = "gdp_per_capita_(usd)",
    region_col: str = "region",
    code_col: str = "country_code",
    name_col: str = "country_name",
    max_total: int = 5,
) -> tuple[list[str], dict]:
    """
    Pick 1 country per region (highest GDP pc in that year), then keep up to max_total.
    Returns (country_codes, code->name mapping)
    """
    tmp = df_year.dropna(subset=[gdp_pc_col]).sort_values(gdp_pc_col, ascending=False)
    sel = tmp.groupby(region_col).head(1).copy()

    sel[code_col] = sel[code_col].astype(str)
    sel[name_col] = sel[name_col].astype(str)

    codes = sel[code_col].head(max_total).tolist()
    names = dict(zip(sel[code_col], sel[name_col]))
    return codes, names


def plot_digitalization(
    df: pd.DataFrame,
    preferred_year_for_selection: int = 2017,
    year_col: str = "year",
    internet_col: str = "individuals_using_the_internet_(%_of_population)",
    yoy_col: str = "internet_yoy_pp",
    gdp_pc_col: str = "gdp_per_capita_(usd)",
    region_col: str = "region",
    code_col: str = "country_code",
    name_col: str = "country_name",
    max_countries: int = 5,
    save_dir: Optional[Path] = None,
) -> dict:
    """
    Two line plots over the full period (df should already be 2000 - 2017):
    - Internet levels
    - Internet YoY change in pp
    Countries are selected automatically (1 per region, top GDP pc in selection year).
    """
    set_style()
    df = _ensure_year_int(df, year_col)

    years = sorted(df[year_col].unique())
    sel_year = preferred_year_for_selection if preferred_year_for_selection in years else max(years)

    df_sel = df[df[year_col] == sel_year].copy()
    codes, names = select_representative_countries_by_region(
        df_sel,
        gdp_pc_col=gdp_pc_col,
        region_col=region_col,
        code_col=code_col,
        name_col=name_col,
        max_total=max_countries,
    )

    # Levels
    plt.figure(figsize=(9, 4))
    for cc in codes:
        tmp = df[df[code_col].astype(str) == cc][[year_col, internet_col]].dropna().sort_values(year_col)
        plt.plot(tmp[year_col], tmp[internet_col], label=names.get(cc, cc))
    plt.title(f"2000–{max(years)} — Uso de Internet (% poblacion) — paises representativos")
    plt.xlabel("Year")
    plt.ylabel(internet_col)
    plt.gca().xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.legend()
    plt.grid(alpha=0.25)
    _savefig(Path(save_dir) / "internet_levels_representative.png" if save_dir else None)
    plt.show()

    # YoY pp
    plt.figure(figsize=(9, 4))
    for cc in codes:
        tmp = df[df[code_col].astype(str) == cc][[year_col, yoy_col]].dropna().sort_values(year_col)
        plt.plot(tmp[year_col], tmp[yoy_col], label=names.get(cc, cc))
    plt.title(f"2000–{max(years)} — Cambio anual de Internet (p.p.) — paises representativos")
    plt.xlabel("Year")
    plt.ylabel(yoy_col)
    plt.gca().xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.legend()
    plt.grid(alpha=0.25)
    _savefig(Path(save_dir) / "internet_yoy_pp_representative.png" if save_dir else None)
    plt.show()

    return {"selection_year": int(sel_year), "country_codes": codes, "country_names": names}


# -----------------------------
# 5) Demography (boxplots + histogram with KDE)
# -----------------------------
def plot_demography_natural_increase(
    df: pd.DataFrame,
    preferred_year: int = 2017,
    year_col: str = "year",
    col: str = "natural_increase_per_1000",
    income_col: str = "incomegroup",
    region_col: str = "region",
    min_coverage: float = 0.7,
    save_dir: Optional[Path] = None,
) -> dict:
    """
    - Boxplot by income group
    - Boxplot by region
    - Histogram with distribution line (KDE via seaborn if available)
    """
    set_style()
    df = _ensure_year_int(df, year_col)

    year_used = pick_year_with_coverage(df, [col], preferred_year, year_col, min_coverage)
    sub = df[df[year_col] == year_used].copy()

    # Boxplot by income
    tmp = sub[[income_col, col]].dropna().copy()
    plt.figure(figsize=(9, 4))
    if _HAS_SNS:
        sns.boxplot(data=tmp, x=income_col, y=col, palette="Set2", linewidth=1)
    else:
        groups = tmp[income_col].astype(str).unique().tolist()
        data = [tmp[tmp[income_col].astype(str) == g][col].values for g in groups]
        bp = plt.boxplot(data, labels=groups, patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_alpha(0.8)
    plt.title(f"{year_used} — Crecimiento natural por IncomeGroup")
    plt.xlabel("")
    plt.ylabel(col)
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.25)
    _savefig(Path(save_dir) / "natural_increase_boxplot_incomegroup.png" if save_dir else None)
    plt.show()

    # Boxplot by region
    tmp = sub[[region_col, col]].dropna().copy()
    plt.figure(figsize=(11, 5))
    if _HAS_SNS:
        order = tmp.groupby(region_col)[col].median().sort_values().index.tolist()
        sns.boxplot(data=tmp, x=region_col, y=col, order=order, palette="tab20", linewidth=1)
    else:
        regions = tmp[region_col].astype(str).unique().tolist()
        data = [tmp[tmp[region_col].astype(str) == r][col].values for r in regions]
        bp = plt.boxplot(data, labels=regions, patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_alpha(0.8)
    plt.title(f"{year_used} — Crecimiento natural por region")
    plt.xlabel("")
    plt.ylabel(col)
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.25)
    _savefig(Path(save_dir) / "natural_increase_boxplot_region.png" if save_dir else None)
    plt.show()

    # Histogram with KDE line
    tmp = sub[[col]].dropna()
    plt.figure(figsize=(9, 4))
    if _HAS_SNS:
        sns.histplot(data=tmp, x=col, bins=30, kde=True, alpha=0.85)
    else:
        counts, bins, _ = plt.hist(tmp[col].to_numpy(), bins=30, alpha=0.75, edgecolor="white")
        centers = (bins[:-1] + bins[1:]) / 2
        window = 5
        kernel = np.ones(window) / window
        smooth = np.convolve(counts, kernel, mode="same")
        plt.plot(centers, smooth, linewidth=2)
    plt.title(f"{year_used} — Distribucion global: {col}")
    plt.xlabel(col)
    plt.ylabel("count")
    plt.grid(axis="y", alpha=0.25)
    _savefig(Path(save_dir) / "natural_increase_hist.png" if save_dir else None)
    plt.show()

    return {"year_used": year_used}


# -----------------------------
# Convenience: run the whole EDA guide
# -----------------------------
def run_eda_guide(
    df: pd.DataFrame,
    preferred_year: int = 2017,
    save_dir: Optional[Path] = None,
) -> dict:
    """
    Runs all plots in the 5-question EDA guide.
    Returns a dict describing which years were used.
    """
    results = {}
    results["wealth_vs_health"] = plot_wealth_vs_health(df, preferred_year=preferred_year, save_dir=save_dir)
    results["lifeexp_rank"] = plot_lifeexp_improvement_rank(df, preferred_year=preferred_year, save_dir=save_dir)
    results["region_gap"] = plot_gdp_region_gap(df, preferred_year=preferred_year, save_dir=save_dir)
    # Selection year for digitalization: use preferred_year-1 often works better with your data
    results["digitalization"] = plot_digitalization(df, preferred_year_for_selection=min(preferred_year-1, 2017), save_dir=save_dir)
    results["demography"] = plot_demography_natural_increase(df, preferred_year=preferred_year, save_dir=save_dir)
    return results