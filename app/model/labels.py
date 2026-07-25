"""
Class label definitions for Diabetic Retinopathy staging.

This module is the single source of truth for the 5 DR severity classes.
Both the training pipeline and the inference layer import from here so the
class order can never drift between training and serving.

IMPORTANT: CLASS_NAMES order must match the alphabetical folder order that
Keras' flow_from_directory / image_dataset_from_directory assigns by
default (folders are sorted lexicographically), since that determines the
integer index each class is trained against.
"""

from typing import TypedDict


class ClassInfo(TypedDict):
    label: str          # Human-readable label shown in the UI
    severity: int        # 0 (healthy) .. 4 (most severe) — for sorting/color scales
    color: str            # Bootstrap-friendly hex color for severity badges
    description: str      # Short clinical description shown alongside the result


# Order matches the lexicographic sort of the dataset folder names:
# Mild, Moderate, No_DR, Proliferative_DR, Severe
CLASS_NAMES = [
    "Mild",
    "Moderate",
    "No_DR",
    "Proliferative_DR",
    "Severe",
]

CLASS_INFO: dict[str, ClassInfo] = {
    "No_DR": {
        "label": "No DR",
        "severity": 0,
        "color": "#198754",  # green
        "description": "No visible signs of diabetic retinopathy.",
    },
    "Mild": {
        "label": "Mild",
        "severity": 1,
        "color": "#8BC34A",  # light green
        "description": "Mild non-proliferative DR — early microaneurysms present.",
    },
    "Moderate": {
        "label": "Moderate",
        "severity": 2,
        "color": "#FFC107",  # amber
        "description": "Moderate non-proliferative DR — more extensive retinal changes.",
    },
    "Severe": {
        "label": "Severe",
        "severity": 3,
        "color": "#FD7E14",  # orange
        "description": "Severe non-proliferative DR — significant risk of progression.",
    },
    "Proliferative_DR": {
        "label": "Proliferative DR",
        "severity": 4,
        "color": "#DC3545",  # red
        "description": "Proliferative DR — abnormal new blood vessel growth; sight-threatening.",
    },
}


def get_class_info(class_name: str) -> ClassInfo:
    """Look up display metadata for a raw class folder/label name.

    Raises:
        KeyError: if class_name is not a recognized DR class.
    """
    if class_name not in CLASS_INFO:
        raise KeyError(
            f"Unknown class '{class_name}'. Expected one of {list(CLASS_INFO)}."
        )
    return CLASS_INFO[class_name]
