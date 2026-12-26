"""Wild Features Kit — Open-Source Speech Literacy Feature & Modeling Suite.

Designed for early childhood oral literacy screening analysis (e.g., KTEA-3 / WJ IV
end-of-year reading score prediction from beginning-of-year screening audio and
tabular scores). Runs 100% locally with a deterministic Python stdlib core and
optional NumPy/SciPy/LightGBM acceleration.
"""

from .acoustic_features import (
    ACOUSTIC_FEATURE_NAMES,
    AcousticConfig,
    extract_directory_features,
    extract_wav_features,
    read_wav_mono,
)
from .report_builder import build_writeup_report
from .tabular_features import (
    LeakageSafeFeatureEngineer,
    StrictGroupKFold,
    aggregate_clips_to_student,
)
from .trainer import (
    EvaluationReport,
    GradientBoostedTreesRegressor,
    LightGBMAdapter,
    LogisticBinaryClassifier,
    RidgeRegressor,
    WeightedBlendEnsemble,
    evaluate_baseline_vs_engineered,
    mae,
    pearson_r,
    r2_score,
    rmse,
    spearman_r,
    validate_submission_csv,
    write_submission_csv,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ACOUSTIC_FEATURE_NAMES",
    "AcousticConfig",
    "read_wav_mono",
    "extract_wav_features",
    "extract_directory_features",
    "StrictGroupKFold",
    "LeakageSafeFeatureEngineer",
    "aggregate_clips_to_student",
    "RidgeRegressor",
    "GradientBoostedTreesRegressor",
    "LogisticBinaryClassifier",
    "LightGBMAdapter",
    "WeightedBlendEnsemble",
    "EvaluationReport",
    "evaluate_baseline_vs_engineered",
    "r2_score",
    "rmse",
    "mae",
    "pearson_r",
    "spearman_r",
    "write_submission_csv",
    "validate_submission_csv",
    "build_writeup_report",
]
