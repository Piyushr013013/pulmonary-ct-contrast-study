"""03 — Perinodular shells, vascular density, background HU, and signed contrast."""

import gc
import importlib

import numpy as np
from scipy.ndimage import distance_transform_edt

config = importlib.import_module("01_config")
io_qc = importlib.import_module("02_io_and_geometry_qc")


def extract_scan_features(case_id, rows):
    cdir = config.SEG_DIR / str(case_id)
    paths = {
        "ct": config.IMAGE_DIR / f"{case_id}.nii.gz",
        "instance": config.INSTANCE_DIR / f"{case_id}.nii.gz",
        "lung": cdir / "lung_segmentation/lung.nii.gz",
        "arteries": cdir / "vessel_segmentation/lung_arteries.nii.gz",
        "veins": cdir / "vessel_segmentation/lung_veins.nii.gz",
        "airways": cdir / "vessel_segmentation/lung_airways.nii.gz",
    }
    required = ("ct", "instance", "lung", "arteries", "veins")
    if missing := [k for k in required if not paths[k].exists()]:
        raise FileNotFoundError(f"{case_id}: missing {missing}")

    vols = {k: io_qc.read_volume(paths[k]) for k in required}
    ct_img, ct = vols["ct"]
    for k in required[1:]:
        io_qc.verify_spatial_alignment(ct_img, vols[k][0], k)

    instance = vols["instance"][1]
    lung = vols["lung"][1] > 0
    arteries, veins = vols["arteries"][1] > 0, vols["veins"][1] > 0
    vessels = arteries | veins

    airway_available = paths["airways"].exists()
    if airway_available:
        a_img, a_arr = io_qc.read_volume(paths["airways"])
        io_qc.verify_spatial_alignment(ct_img, a_img, "airways")
        airways = a_arr > 0
    else:
        airways = None

    spacing_zyx = tuple(reversed(ct_img.GetSpacing()))  # SimpleITK (X,Y,Z) -> NumPy (Z,Y,X)
    valid_ct = np.isfinite(ct) & (ct >= config.LOWER_VALID_CT_HU)
    results = []

    for row in rows.itertuples(index=False):
        nid = int(row.nodule_id)
        nodule = instance == nid
        if not np.any(nodule):
            raise ValueError(f"{case_id}: instance label {nid} has no voxels")

        distance_mm = distance_transform_edt(~nodule, sampling=spacing_zyx)
        rec = {
            "case_id": str(case_id),
            "patient_id": str(row.patient_id),
            "nodule_id": nid,
            "airway_exclusion_available": bool(airway_available),
            "nodule_voxels": int(np.count_nonzero(nodule)),
            "nodule_lung_overlap_fraction": float(np.count_nonzero(nodule & lung) / np.count_nonzero(nodule)),
            "nodule_vessel_overlap_voxels": int(np.count_nonzero(nodule & vessels)),
            "nodule_valid_ct_voxels": int(np.count_nonzero(nodule & valid_ct)),
            **io_qc.summarize_hu(ct[nodule & valid_ct].astype(np.float64), "nodule"),
        }

        for lo, hi in config.VASCULAR_SHELLS_MM:
            tag = f"{lo}_{hi}"
            lung_shell = (distance_mm > lo) & (distance_mm <= hi) & ~nodule & lung
            denom = int(np.count_nonzero(lung_shell))
            comb = int(np.count_nonzero(lung_shell & vessels))
            rec.update({
                f"lung_shell_voxels_{tag}": denom,
                f"artery_voxels_{tag}": int(np.count_nonzero(lung_shell & arteries)),
                f"vein_voxels_{tag}": int(np.count_nonzero(lung_shell & veins)),
                f"combined_vessel_voxels_{tag}": comb,
                f"vascular_density_pct_{tag}": 100.0 * comb / denom if denom else np.nan,
            })

        for lo, hi in config.BACKGROUND_SHELLS_MM:
            tag = f"{lo}_{hi}"
            if airway_available:
                airway_free = (distance_mm > lo) & (distance_mm <= hi) & ~nodule & lung & valid_ct & ~airways
                rec.update(io_qc.summarize_hu(ct[airway_free].astype(np.float64), f"background_{tag}_vessels_included"))
                rec.update(io_qc.summarize_hu(ct[airway_free & ~vessels].astype(np.float64), f"background_{tag}_vessels_excluded"))
                rec[f"background_{tag}_airway_free_voxels"] = int(np.count_nonzero(airway_free))
            else:
                rec.update(io_qc.summarize_hu(np.array([]), f"background_{tag}_vessels_included"))
                rec.update(io_qc.summarize_hu(np.array([]), f"background_{tag}_vessels_excluded"))
                rec[f"background_{tag}_airway_free_voxels"] = 0

            for mode in ("vessels_excluded", "vessels_included"):
                bg = rec[f"background_{tag}_{mode}_mean_hu"]
                nm = rec["nodule_mean_hu"]
                rec[f"contrast_signed_{tag}_{mode}"] = nm - bg if np.isfinite(nm) and np.isfinite(bg) else np.nan

        results.append(rec)

    del vols, ct, instance, lung, arteries, veins, vessels
    gc.collect()
    return results
