"""01 — Environment, paths, and analysis parameters."""

from pathlib import Path

ROOT = Path("/content/pulmonary_research")
INPUT_FILE = ROOT / "outputs/measurements/analysis_nodule_level_with_emphysema.csv"
IMAGE_DIR = ROOT / "data/raw/images"
INSTANCE_DIR = ROOT / "data/raw/masks_instance"
SEG_DIR = ROOT / "data/processed/cohort_segmentations"

LOWER_VALID_CT_HU = -1024.0
VASCULAR_SHELLS_MM = ((0, 3), (3, 6), (6, 10))
BACKGROUND_SHELLS_MM = ((3, 6), (6, 10))
FAIL_FAST = False
