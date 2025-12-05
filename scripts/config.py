"""
Shared configuration for all scripts.
Centralizes constants, paths, and model parameters.
"""

from pathlib import Path
from dataclasses import dataclass

# =============================================================================
# Path Configuration
# =============================================================================

# Base paths (relative to scripts/ directory)
DATASET_DIR = Path(__file__).parent.parent.parent / "dataset"
TENSORS_DIR = DATASET_DIR / "tensors"
ADJACENCY_DIR = DATASET_DIR / "adjacency_matrix_v2_cleaned"

# =============================================================================
# Normalization Parameters (computed from training data)
# =============================================================================

TARGET_MEAN = 65.20527
TARGET_STD = 173.92809

# =============================================================================
# Model Architecture Defaults
# =============================================================================

@dataclass
class ModelConfig:
    n_features: int = 14
    d_model: int = 256
    n_heads: int = 8
    n_encoder_layers: int = 4
    n_decoder_layers: int = 2
    d_ff: int = 1024
    seq_in: int = 12
    seq_out: int = 12
    dropout: float = 0.1

DEFAULT_MODEL_CONFIG = ModelConfig()

# =============================================================================
# Feature Configuration
# =============================================================================

FEATURE_COLUMNS = [
    "total_flow",
    "avg_occupancy",
    "avg_speed",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "holiday",
    "workday",
    "dow_sin",
    "dow_cos",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

# Feature indices for temporal features
HOUR_SIN_IDX = 10
HOUR_COS_IDX = 11

# Baseline feature names (for XGBoost/Linear)
BASELINE_FEATURE_NAMES = [
    "flow_last", "occ_last", "speed_last",
    "temp_last", "precip_last", "wind_last",
    "holiday_last", "workday_last",
    "dow_sin_last", "dow_cos_last",
    "hour_sin_last", "hour_cos_last",
    "month_sin_last", "month_cos_last",
    "flow_mean", "flow_std",
    "occ_mean", "occ_std",
    "speed_mean", "speed_std",
    "flow_trend", "flow_min", "flow_max",
]

# =============================================================================
# Data Ranges (for validation/clipping)
# =============================================================================

FLOW_RANGE = (0, 2000)
SPEED_RANGE = (0, 100)
OCCUPANCY_RANGE = (0, 1)

# =============================================================================
# Traffic Flow Buckets
# =============================================================================

FLOW_BUCKETS = [
    (0, 50, "Free Flow (0-50)"),
    (50, 150, "Light-Moderate (50-150)"),
    (150, 250, "Heavy (150-250)"),
    (250, float("inf"), "Severe (>250)"),
]

# =============================================================================
# Time Configuration
# =============================================================================

TIMESTEP_MINUTES = 5
RUSH_HOURS_MORNING = (7, 10)
RUSH_HOURS_EVENING = (16, 19)

# =============================================================================
# Visualization Defaults
# =============================================================================

DEFAULT_DPI = 150
DEFAULT_FIGSIZE = (14, 6)

MODEL_COLORS = {
    "Ground Truth": "black",
    "ST-Transformer-GATv2": "#d62728",
    "STTransformer": "#d62728",
    "GraphWaveNet": "#ff7f0e",
    "Linear": "#2ca02c",
    "Linear Regression": "#2ca02c",
    "XGBoost": "#9467bd",
    "Poisson": "#1f77b4",
    "Poisson Regression": "#1f77b4",
    "PoissonHMM": "#8c564b",
    "Poisson HMM": "#8c564b",
    "Persistence": "#7f7f7f",
}
