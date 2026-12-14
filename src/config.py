"""
Central configuration for the AML Hotel Booking Cancellation project.
Import from this module in all notebooks and scripts to ensure consistency.
"""

import os
import numpy as np

# =============================================================================
# 1. PATHS
# =============================================================================

# Base directory (this file is in src/, so go one level up)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data
DATA_DIR = BASE_DIR
DATA_FILE = os.path.join(DATA_DIR, "hotel_bookings_resort.csv")

# Outputs
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
TABLES_DIR = os.path.join(OUTPUTS_DIR, "tables")

# =============================================================================
# 2. REPRODUCIBILITY
# =============================================================================

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# =============================================================================
# 3. DATASET — COLUMN DEFINITIONS
# =============================================================================

# Target column
TARGET = "is_canceled"

# Columns to drop BEFORE any processing:
#   - hotel: constant value ("Resort Hotel" only)
#   - reservation_status: leaks target (Canceled/Check-Out/No-Show maps to is_canceled)
#   - reservation_status_date: date of status change — only known AFTER cancellation decision
DROP_COLS = ["hotel", "reservation_status", "reservation_status_date"]

# Columns with excessive missingness — drop entirely
#   - company: 92.2% missing — no useful signal at that rate
COLS_TO_DROP_MISSING = ["company"]

# Columns requiring imputation
#   - agent: 20.5% missing — travel agent ID, impute with flag
#   - country: 1.2% missing — mode imputation
COLS_TO_IMPUTE = {
    "agent": "flag",      # Create has_agent binary + fill missing with -1
    "country": "mode",    # Fill with most frequent country
}

# Numeric columns (before encoding)
NUMERIC_COLS = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

# Categorical columns requiring encoding
CATEGORICAL_COLS = [
    "arrival_date_month",      # 12 values — one-hot
    "meal",                    # 5 values — one-hot
    "country",                 # 125 values — frequency encode or group rare
    "market_segment",          # 6 values — one-hot
    "distribution_channel",    # 4 values — one-hot
    "reserved_room_type",      # 10 values — one-hot or ordinal
    "assigned_room_type",      # 11 values — one-hot or ordinal
    "deposit_type",            # 3 values — one-hot
    "customer_type",           # 4 values — one-hot
]

# High-cardinality categoricals (need special treatment)
HIGH_CARDINALITY_COLS = ["country"]  # 125 unique values
TOP_N_COUNTRIES = 15  # Keep top 15, group rest as "Other"

# =============================================================================
# 4. DATA CLEANING PARAMETERS
# =============================================================================

# Outlier treatment: winsorize at these percentiles
OUTLIER_LOWER_PERCENTILE = 1    # Cap below 1st percentile
OUTLIER_UPPER_PERCENTILE = 99   # Cap above 99th percentile

# Columns to winsorize (exclude binary/count columns that don't need it)
COLS_TO_WINSORIZE = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
]

# ADR cleaning thresholds
ADR_MIN_VALID = 1.0  # ADR below this is considered an error (0 or negative)

# Missing threshold: drop columns with more than this fraction missing
MISSING_THRESHOLD = 0.90  # 90%

# =============================================================================
# 5. FEATURE ENGINEERING
# =============================================================================

# Features to create
ENGINEERED_FEATURES = {
    "total_nights": "stays_in_weekend_nights + stays_in_week_nights",
    "total_guests": "adults + children + babies",
    "has_kids": "(children > 0).astype(int)",
    "has_babies": "(babies > 0).astype(int)",
    "room_changed": "(reserved_room_type != assigned_room_type).astype(int)",
    "total_previous_bookings": "previous_cancellations + previous_bookings_not_canceled",
    "is_long_stay": "(stays_in_weekend_nights + stays_in_week_nights > 7).astype(int)",
}

# Lead time categories (in days)
LEAD_TIME_BINS = [0, 7, 30, 90, 180, float("inf")]
LEAD_TIME_LABELS = ["Very Short (0-7d)", "Short (8-30d)", "Medium (31-90d)", "Long (91-180d)", "Very Long (181d+)"]

# =============================================================================
# 6. TRAIN/TEST SPLIT
# =============================================================================

TEST_SIZE = 0.20
CV_FOLDS = 5

# Stratification column
STRATIFY_COL = TARGET

# =============================================================================
# 7. IMBALANCE HANDLING
# =============================================================================

# SMOTE parameters
SMOTE_K_NEIGHBORS = 5
SMOTE_RANDOM_STATE = RANDOM_SEED

# =============================================================================
# 8. SCALING
# =============================================================================

# Columns to scale (numeric columns after encoding — exclude binary/dummy features)
SCALER_TYPE = "robust"  # "standard" or "robust" — robust handles outliers better

# =============================================================================
# 9. MODEL PARAMETER GRIDS
# =============================================================================

# --- Logistic Regression ---
LR_PARAM_GRID = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear", "saga"],
    "max_iter": [5000],
    "random_state": [RANDOM_SEED],
}

# Simplified grid for faster tuning (use when time is short)
LR_PARAM_GRID_FAST = {
    "C": [0.01, 0.1, 1, 10],
    "penalty": ["l2"],
    "solver": ["liblinear"],
    "max_iter": [5000],
    "random_state": [RANDOM_SEED],
}

# --- Random Forest ---
RF_PARAM_GRID = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [5, 10, 15, 20, 25, 30, None],
    "min_samples_split": [2, 5, 10, 15, 20],
    "min_samples_leaf": [1, 2, 4, 8, 10],
    "max_features": ["sqrt", "log2", None],
    "bootstrap": [True],
    "random_state": [RANDOM_SEED],
    "n_jobs": [-1],
}

RF_PARAM_GRID_FAST = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 10],
    "min_samples_leaf": [1, 4],
    "max_features": ["sqrt", "log2"],
    "bootstrap": [True],
    "random_state": [RANDOM_SEED],
    "n_jobs": [-1],
}

# --- XGBoost ---
XGB_PARAM_GRID = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6, 7, 8, 10],
    "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "gamma": [0, 0.1, 0.5, 1, 5],
    "reg_alpha": [0, 0.01, 0.1, 1],
    "reg_lambda": [0, 0.01, 0.1, 1],
    "random_state": [RANDOM_SEED],
    "n_jobs": [-1],
}

XGB_PARAM_GRID_FAST = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.3],
    "subsample": [0.7, 1.0],
    "colsample_bytree": [0.7, 1.0],
    "gamma": [0, 0.5],
    "reg_alpha": [0, 0.1],
    "reg_lambda": [0, 0.1],
    "random_state": [RANDOM_SEED],
    "n_jobs": [-1],
}

# =============================================================================
# 10. EVALUATION METRICS
# =============================================================================

# Metrics to compute for every model
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]

# Primary metric for model selection (optimize for this)
PRIMARY_METRIC = "f1"

# Statistical significance test
SIGNIFICANCE_LEVEL = 0.05  # alpha = 5%

# =============================================================================
# 11. VISUALIZATION DEFAULTS
# =============================================================================

# Color palette consistent across all plots
PALETTE = "Set2"
TARGET_COLORS = {0: "#2ecc71", 1: "#e74c3c"}  # Green for not canceled, Red for canceled
MODEL_COLORS = {
    "Logistic Regression": "#3498db",  # Blue
    "Random Forest": "#2ecc71",        # Green
    "XGBoost": "#e74c3c",              # Red
}

# Figure settings
FIG_SIZE = (10, 6)
FIG_DPI = 150
FIG_FORMAT = "png"  # Save format for report inclusion

# =============================================================================
# 12. PRINT SUMMARY (for verification)
# =============================================================================


def print_config():
    """Print key configuration for quick verification."""
    print("=" * 60)
    print("AML PROJECT CONFIGURATION")
    print("=" * 60)
    print(f"Data file:     {DATA_FILE}")
    print(f"Target:        {TARGET}")
    print(f"Test size:     {TEST_SIZE}")
    print(f"CV folds:      {CV_FOLDS}")
    print(f"Random seed:   {RANDOM_SEED}")
    print(f"Scaler:        {SCALER_TYPE}")
    print(f"Primary metric: {PRIMARY_METRIC}")
    print(f"Drop cols:     {DROP_COLS}")
    print(f"Num features:  {len(NUMERIC_COLS)}")
    print(f"Cat features:  {len(CATEGORICAL_COLS)}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()
