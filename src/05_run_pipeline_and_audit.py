"""05 — Cohort pipeline runner, quality-control audit, and output export."""

from datetime import datetime, timezone
import importlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
config = importlib.import_module("01_config")
features = importlib.import_module("03_radiomics_feature_extraction")
modeling = importlib.import_module("04_statistical_modeling")


def main():
    cohort = pd.read_csv(config.INPUT_FILE)
    cohort["case_id"] = cohort["case_id"].astype(str)
    cohort["patient_id"] = cohort["patient_id"].astype(str)
    cohort["nodule_id"] = pd.to_numeric(cohort["nodule_id"], errors="raise").astype(int)
    if cohort.duplicated(["case_id", "nodule_id"]).any():
        raise ValueError("Duplicate case_id/nodule_id rows in input cohort.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = config.ROOT / "outputs/final_audit_fix" / f"run_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    all_rows, failures = [], []
    groups = list(cohort.groupby("case_id", sort=True))
    for i, (case_id, rows) in enumerate(groups, 1):
        print(f"[{i}/{len(groups)}] {case_id} ({len(rows)} nodules)")
        try:
            all_rows.extend(features.extract_scan_features(case_id, rows))
        except Exception as exc:
            failures.append({"case_id": case_id, "error": repr(exc), "traceback": traceback.format_exc()})
            print("  FAILED:", repr(exc))
            if config.FAIL_FAST:
                raise

    measurements = pd.DataFrame(all_rows)
    fail_df = pd.DataFrame(failures)
    merged = cohort.merge(
        measurements,
        on=["case_id", "patient_id", "nodule_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_recomputed"),
    )

    measurements.to_csv(out_dir / "independent_region_measurements.csv", index=False)
    fail_df.to_csv(out_dir / "scan_failures.csv", index=False)
    merged.to_csv(out_dir / "analysis_dataset.csv", index=False)

    outcomes = {
        "independent_region_signed_contrast": "contrast_signed_6_10_vessels_excluded",
        "nodule_mean_hu": "nodule_mean_hu",
        "independent_background_mean_hu": "background_6_10_vessels_excluded_mean_hu",
        "same_region_signed_contrast": "contrast_signed_3_6_vessels_excluded",
        "same_region_vessels_included_contrast": "contrast_signed_3_6_vessels_included",
    }

    emphysema_col = next((c for c in ("laa950_percent", "laa950_pct") if c in merged.columns), None)
    stats_results = {}
    if emphysema_col and "diameter_mm" in merged.columns and not merged.empty:
        d = merged.copy()
        d["emphysema_z"] = modeling.z_score(d[emphysema_col])
        d["log_diameter_z"] = modeling.z_score(np.log(pd.to_numeric(d["diameter_mm"], errors="coerce").clip(lower=0.01)))
        d["vascular_3_6_z"] = modeling.z_score(d["vascular_density_pct_3_6"])
        d["vascular_x_emphysema"] = d["vascular_3_6_z"] * d["emphysema_z"]
        predictors = ["vascular_3_6_z", "emphysema_z", "vascular_x_emphysema", "log_diameter_z"]

        stats_results = {k: modeling.fit_clustered_ols(d, col, predictors) for k, col in outcomes.items()}
        spearman = {}
        for k, col in outcomes.items():
            pair = (
                d[[col, "vascular_3_6_z"]]
                .apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if len(pair) >= 10:
                rho, pval = spearmanr(pair[col], pair["vascular_3_6_z"])
                spearman[k] = {"n": int(len(pair)), "rho": float(rho), "p_value": float(pval)}
        stats_results["spearman_vs_vascular_density"] = spearman

    integrity = {} if measurements.empty else {
        "duplicate_measurement_keys": int(measurements.duplicated(["case_id", "nodule_id"]).sum()),
        "missing_nodule_mean_hu": int(measurements["nodule_mean_hu"].isna().sum()),
        "missing_independent_background_hu": int(measurements["background_6_10_vessels_excluded_mean_hu"].isna().sum()),
        "negative_vascular_density_count": int((measurements["vascular_density_pct_3_6"] < 0).sum()),
        "vascular_density_over_100_count": int((measurements["vascular_density_pct_3_6"] > 100).sum()),
        "nodule_vessel_overlap_nonzero": int((measurements["nodule_vessel_overlap_voxels"] > 0).sum()),
        "nodule_lung_overlap_below_95pct": int((measurements["nodule_lung_overlap_fraction"] < 0.95).sum()),
    }

    audit_report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_nodules": int(len(cohort)),
        "input_scans": int(cohort["case_id"].nunique()),
        "input_patients": int(cohort["patient_id"].nunique()),
        "measured_nodules": int(len(measurements)),
        "failed_scans": int(len(fail_df)),
        "airway_exclusion_available_nodules": int(measurements["airway_exclusion_available"].sum()) if not measurements.empty else 0,
        "measurement_integrity_checks": integrity,
    }

    (out_dir / "statistical_results.json").write_text(json.dumps(stats_results, indent=2, default=str), encoding="utf-8")
    (out_dir / "FINAL_AUDIT_REPORT.json").write_text(json.dumps(audit_report, indent=2, default=str), encoding="utf-8")
    print(f"\nDONE — measured: {len(measurements)}, failed: {len(fail_df)}, output: {out_dir}")


if __name__ == "__main__":
    main()
