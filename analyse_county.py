"""County level analysis: clean, summarise, chart, and run one simple regression.

Usage:
    python analyse_county.py
    python analyse_county.py --data data/county_data.csv --outcome stunting_pct \
        --predictors poverty_pct skilled_birth_pct facility_density
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PREDICTORS = ["poverty_pct", "skilled_birth_pct", "facility_density"]


def load_and_clean(path, outcome, predictors):
    """Load, standardise county names, coerce numbers, drop duplicates and incomplete rows."""
    raw = pd.read_csv(path)
    df = raw.copy()
    df["county"] = df["county"].astype(str).str.strip().str.title()
    for col in [outcome] + predictors:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    n_raw = len(df)
    df = df.drop_duplicates("county")
    n_dups = n_raw - len(df)
    before = len(df)
    df = df.dropna(subset=[outcome] + predictors)
    report = {"rows_read": n_raw, "duplicates_dropped": n_dups, "incomplete_dropped": before - len(df), "rows_used": len(df)}
    return df.reset_index(drop=True), report


def summary_table(df, cols):
    return df[cols].describe().T.round(2)


def chart_outcome_by_county(df, outcome, out_path):
    d = df.sort_values(outcome)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.22 * len(d))))
    ax.barh(d["county"], d[outcome], color="#4a6fa5")
    ax.set_xlabel(outcome)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def chart_scatter(df, outcome, predictor, out_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df[predictor], df[outcome], color="#4a6fa5")
    slope, intercept = np.polyfit(df[predictor], df[outcome], 1)
    xs = np.linspace(df[predictor].min(), df[predictor].max(), 50)
    ax.plot(xs, intercept + slope * xs, color="black", linewidth=1)
    ax.set_xlabel(predictor)
    ax.set_ylabel(outcome)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def run_regression(df, outcome, predictors):
    """OLS with heteroskedasticity robust (HC3) standard errors."""
    X = sm.add_constant(df[predictors])
    return sm.OLS(df[outcome], X).fit(cov_type="HC3")


def coefficient_table(model):
    ci = model.conf_int()
    return pd.DataFrame({
        "coef": model.params, "std_err": model.bse, "p_value": model.pvalues,
        "ci_low": ci[0], "ci_high": ci[1],
    }).round(3)


def limits_note(model, report, outcome, predictors, demo):
    lines = []
    if demo:
        lines.append("**WARNING: this ran on DEMO (invented) data. Nothing below is a finding about Kenya.**\n")
    lines += [
        f"# What this analysis can and cannot show\n",
        f"- Outcome: `{outcome}`. Predictors: {', '.join('`'+p+'`' for p in predictors)}.",
        f"- Counties used: {report['rows_used']} (read {report['rows_read']}, dropped {report['duplicates_dropped']} duplicates and {report['incomplete_dropped']} incomplete rows).",
        f"- R squared: {model.rsquared:.2f}. Adjusted R squared: {model.rsquared_adj:.2f}.",
        "",
        "## Limits",
        "- **Correlation is not cause.** A coefficient describes how county averages move together, not what would happen if a county changed.",
        "- **Confounding.** Counties differ in many ways not in the model (rainfall, conflict, urbanisation, survey methods). Omitted factors can drive both the outcome and the predictors.",
        "- **Ecological fallacy.** Relationships between county averages need not hold for individual households.",
        "- **Small sample.** With at most 47 counties, estimates are imprecise. Check the confidence intervals.",
        "- **Data quality.** County estimates from surveys carry sampling error that this model ignores. Indicators may come from different years or definitions.",
        "- **One cross section.** There is no time dimension, so it cannot show change.",
    ]
    return "\n".join(lines)


def main(data, outcome, predictors, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df, report = load_and_clean(data, outcome, predictors)
    demo = "data_source" in df.columns and df["data_source"].astype(str).str.contains("DEMO").any()
    if demo:
        print("*" * 60 + "\nWARNING: DEMO (invented) data. Results are not real.\n" + "*" * 60)
    print("Cleaning report:", report)

    summary_table(df, [outcome] + predictors).to_csv(os.path.join(out_dir, "summary_table.csv"))
    chart_outcome_by_county(df, outcome, os.path.join(out_dir, "outcome_by_county.png"))
    chart_scatter(df, outcome, predictors[0], os.path.join(out_dir, "scatter_first_predictor.png"))

    model = run_regression(df, outcome, predictors)
    coefficient_table(model).to_csv(os.path.join(out_dir, "regression_coefficients.csv"))
    with open(os.path.join(out_dir, "regression_summary.txt"), "w") as f:
        f.write(str(model.summary()))
    with open(os.path.join(out_dir, "limits_note.md"), "w") as f:
        f.write(limits_note(model, report, outcome, predictors, demo))
    print(coefficient_table(model))
    print(f"Outputs written to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "data", "county_data.csv"))
    ap.add_argument("--outcome", default="stunting_pct")
    ap.add_argument("--predictors", nargs="+", default=DEFAULT_PREDICTORS)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "outputs"))
    a = ap.parse_args()
    main(a.data, a.outcome, a.predictors, a.out)

