"""00 — Candidate cohort filtering and resumable dual-GPU TotalSegmentator runner."""

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REQUIRED_MASKS = (
    "vessel_segmentation/lung_arteries.nii.gz",
    "vessel_segmentation/lung_veins.nii.gz",
    "vessel_segmentation/lung_airways.nii.gz",
    "lung_segmentation/lung.nii.gz",
    "lung_segmentation/lung_nodules.nii.gz",
)


def build_candidate_cohort(metadata_dir, reports_dir):
    """Filter LIDC-IDRI metadata to eligible nodules and scans."""
    metadata_dir = Path(metadata_dir)
    reports_dir = Path(reports_dir)

    scans = pd.read_csv(metadata_dir / "scans.csv")
    nodules = pd.read_csv(metadata_dir / "nodules.csv")
    scan_cols = ["case_id", "series_uid", "has_seg", "manufacturer", "spacing_z", "in_luna16"]
    cohort = nodules.merge(scans[scan_cols], on=["case_id", "series_uid"], how="left", validate="many_to_one")

    eligible = cohort.loc[
        cohort["in_default_gt"].eq(True)
        & cohort["n_annotations"].ge(3)
        & cohort["has_seg"].eq(True)
        & cohort["subtlety_score"].notna()
    ].copy()
    eligible_scans = eligible[["case_id", "patient_id", "series_uid"]].drop_duplicates().reset_index(drop=True)

    reports_dir.mkdir(parents=True, exist_ok=True)
    eligible.to_csv(reports_dir / "candidate_cohort.csv", index=False)
    eligible_scans.to_csv(reports_dir / "candidate_scans.csv", index=False)
    return eligible, eligible_scans


def _run_gpu_batch(gpu_id, scan_ids, image_dir, seg_root, device="gpu"):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    results = []
    done = 0

    for i, case_id in enumerate(scan_ids, 1):
        case_dir = seg_root / case_id
        if all((case_dir / rel).is_file() for rel in REQUIRED_MASKS):
            done += 1
            print(f"[GPU {gpu_id} | {i}/{len(scan_ids)}] {case_id} — SKIP (existing)", flush=True)
            results.append({"case_id": case_id, "status": "success", "source": "existing", "gpu": gpu_id})
            continue

        img = image_dir / f"{case_id}.nii.gz"
        if not img.is_file():
            print(f"[GPU {gpu_id} | {i}/{len(scan_ids)}] {case_id} — MISSING IMAGE", flush=True)
            results.append({"case_id": case_id, "status": "failed", "error": "missing_image", "gpu": gpu_id})
            continue

        t0 = time.time()
        ok = True
        for task, sub in (("lung_vessels", "vessel_segmentation"), ("lung_nodules", "lung_segmentation")):
            out = case_dir / sub
            out.mkdir(parents=True, exist_ok=True)
            cmd = ["TotalSegmentator", "-i", str(img), "-o", str(out), "-ta", task, "-d", device]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[GPU {gpu_id} | {i}/{len(scan_ids)}] {case_id} — FAIL ({task}): {res.stderr[-250:]}", flush=True)
                results.append({"case_id": case_id, "status": "failed", "error": f"{task}: {res.stderr[-500:]}", "gpu": gpu_id})
                ok = False
                break

        if ok:
            done += 1
            dt = time.time() - t0
            print(f"[GPU {gpu_id} | {i}/{len(scan_ids)}] FINISHED {case_id} in {dt:.1f}s ({done} done)", flush=True)
            results.append({"case_id": case_id, "status": "success", "source": "new", "seconds": round(dt, 2), "gpu": gpu_id})

    return results


def run_segmentation(cohort_csv, image_dir, seg_root, reports_dir, num_gpus=2, max_scans=None):
    """Run resumable TotalSegmentator (lung_vessels + lung_nodules) across 1 or 2 GPUs."""
    image_dir = Path(image_dir)
    seg_root = Path(seg_root)
    reports_dir = Path(reports_dir)
    seg_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ids = pd.read_csv(cohort_csv)["case_id"].dropna().astype(str).drop_duplicates().tolist()
    if max_scans is not None:
        ids = ids[: int(max_scans)]

    if num_gpus >= 2 and len(ids) >= 2:
        mid = len(ids) // 2
        batches = [(0, ids[:mid]), (1, ids[mid:])]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_run_gpu_batch, g, b, image_dir, seg_root) for g, b in batches]
            all_results = [r for f in futs for r in f.result()]
    else:
        all_results = _run_gpu_batch(0, ids, image_dir, seg_root)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selected": len(ids),
        "successful": sum(r["status"] == "success" for r in all_results),
        "failed": sum(r["status"] == "failed" for r in all_results),
        "results": all_results,
    }
    (reports_dir / "segmentation_batch_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(all_results).to_csv(reports_dir / "segmentation_batch_report.csv", index=False)
    return report
