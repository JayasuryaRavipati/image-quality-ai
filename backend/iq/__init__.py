"""Image-quality analysis package: feature extraction, synthetic degradations, model training and inference."""

ISSUE_TYPES = [
    "blur",
    "underexposure",
    "overexposure",
    "noise",
    "low_contrast",
    "corruption",
    "visual_defect",
]

ANALYSIS_MAX_SIDE = 768
