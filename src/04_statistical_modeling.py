"""04 — Standardization and patient-clustered robust OLS regression."""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def z_score(series):
    x = pd.to_numeric(series, errors="coerce").astype(float)
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if np.isfinite(sd) and sd != 0 else pd.Series(np.nan, index=series.index)


def fit_clustered_ols(df, outcome, predictors, cluster_col="patient_id"):
    d = df[[outcome, cluster_col] + predictors].copy()
    for c in [outcome] + predictors:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 30 or d[cluster_col].nunique() < 10:
        return {
            "status": "insufficient_complete_data",
            "n": int(len(d)),
            "patients": int(d[cluster_col].nunique()),
        }

    model = sm.OLS(d[outcome], sm.add_constant(d[predictors], has_constant="add")).fit(
        cov_type="cluster",
        cov_kwds={"groups": d[cluster_col], "use_correction": True},
    )
    ci = model.conf_int()
    return {
        "status": "ok",
        "n": int(len(d)),
        "patients": int(d[cluster_col].nunique()),
        "r_squared": float(model.rsquared),
        "coefficients": {
            k: {
                "estimate": float(model.params[k]),
                "std_error": float(model.bse[k]),
                "p_value": float(model.pvalues[k]),
                "ci_low": float(ci.loc[k, 0]),
                "ci_high": float(ci.loc[k, 1]),
            }
            for k in model.params.index
        },
    }
