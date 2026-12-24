"""02 — 3D volume I/O, spatial alignment verification, and HU summaries."""

import numpy as np
import SimpleITK as sitk


def read_volume(path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume: {path}; shape={arr.shape}")
    return img, arr


def verify_spatial_alignment(reference, target, label):
    aligned = (
        reference.GetSize() == target.GetSize()
        and np.allclose(reference.GetSpacing(), target.GetSpacing(), atol=1e-5, rtol=0)
        and np.allclose(reference.GetOrigin(), target.GetOrigin(), atol=1e-5, rtol=0)
        and np.allclose(reference.GetDirection(), target.GetDirection(), atol=1e-5, rtol=0)
    )
    if not aligned:
        raise ValueError(f"Geometry mismatch for {label}")


def summarize_hu(values, prefix):
    if values.size == 0:
        return {
            f"{prefix}_{k}": (0 if k == "voxels" else np.nan)
            for k in ("mean_hu", "median_hu", "std_hu", "voxels")
        }
    return {
        f"{prefix}_mean_hu": float(np.mean(values, dtype=np.float64)),
        f"{prefix}_median_hu": float(np.median(values)),
        f"{prefix}_std_hu": float(np.std(values, ddof=1)) if values.size > 1 else np.nan,
        f"{prefix}_voxels": int(values.size),
    }
