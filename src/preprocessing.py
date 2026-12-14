"""
Preprocessing pipeline for the Hotel Booking Cancellation dataset.
Provides reusable, documented functions for loading, cleaning, feature
engineering, and preprocessing. Designed to be imported by notebooks
and scripts -- the logic lives here, the narrative lives in the notebook.
"""

import pandas as pd
import numpy as np
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# Import config
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    DATA_FILE,
    TARGET,
    DROP_COLS,
    COLS_TO_DROP_MISSING,
    NUMERIC_COLS,
    CATEGORICAL_COLS,
    HIGH_CARDINALITY_COLS,
    TOP_N_COUNTRIES,
    OUTLIER_LOWER_PERCENTILE,
    OUTLIER_UPPER_PERCENTILE,
    COLS_TO_WINSORIZE,
    ADR_MIN_VALID,
    MISSING_THRESHOLD,
    TEST_SIZE,
    RANDOM_SEED,
    CV_FOLDS,
    SMOTE_K_NEIGHBORS,
    SMOTE_RANDOM_STATE,
    SCALER_TYPE,
    LEAD_TIME_BINS,
    LEAD_TIME_LABELS,
)


# =============================================================================
# STAGE A: LOAD & CLEAN
# =============================================================================


def load_data(filepath=None):
    """
    Load the Resort Hotel dataset.

    Parameters
    ----------
    filepath : str, optional
        Path to CSV file. Defaults to DATA_FILE from config.

    Returns
    -------
    pd.DataFrame
        Loaded dataset with shape printed.
    """
    if filepath is None:
        filepath = DATA_FILE

    print(f"Loading: {filepath}")
    df = pd.read_csv(filepath)
    print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  Memory: {df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")
    return df


def clean_data(df, verbose=True):
    """
    Full cleaning pipeline for the Resort Hotel dataset.

    Steps:
        1. Drop leakage columns (hotel, reservation_status, reservation_status_date)
        2. Remove duplicate rows
        3. Remove zero-guest rows (adults=children=babies=0)
        4. Fix invalid ADR values (0 or negative)
        5. Drop columns exceeding missing threshold (company at 92.2%)
        6. Impute agent (20.5% missing -> -1 flag + has_agent binary)
        7. Impute country (1.2% missing -> mode)

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.
    verbose : bool
        Print cleaning log.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset.
    """
    initial_rows = len(df)
    log = []  # Track changes for summary

    # --- 1. Drop leakage columns ---
    leakage_cols = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=leakage_cols)
    if verbose:
        print(f"1. Dropped leakage columns: {leakage_cols}")
        log.append(("Drop leakage cols", 0, f"{leakage_cols}"))

    # --- 2. Remove duplicates ---
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df = df.drop_duplicates()
        if verbose:
            print(f"2. Removed {dup_count:,} duplicate rows ({dup_count/initial_rows*100:.1f}%)")
        log.append(("Remove duplicates", dup_count, f"{dup_count/initial_rows*100:.1f}% of data"))
    else:
        if verbose:
            print("2. No duplicates found")

    # --- 3. Remove zero-guest rows ---
    zero_guest_mask = (df["adults"] == 0) & (df["children"] == 0) & (df["babies"] == 0)
    zero_guest_count = zero_guest_mask.sum()
    if zero_guest_count > 0:
        df = df[~zero_guest_mask]
        if verbose:
            print(f"3. Removed {zero_guest_count} rows with zero guests")
        log.append(("Remove zero-guest rows", zero_guest_count, "adults=children=babies=0"))

    # --- 4. Fix invalid ADR ---
    # ADR = 0
    adr_zero_count = (df["adr"] == 0).sum()
    if adr_zero_count > 0:
        # Investigate: are these all canceled? If so, flag them
        canceled_pct = (df.loc[df["adr"] == 0, TARGET] == 1).mean() * 100
        if verbose:
            print(f"4a. Found {adr_zero_count} rows with ADR=0 "
                  f"({canceled_pct:.0f}% of these are canceled)")
        # Impute ADR=0 with median ADR by room type
        df.loc[df["adr"] == 0, "adr"] = np.nan
        log.append(("ADR=0 imputed", adr_zero_count, f"median by room type ({canceled_pct:.0f}% canceled)"))

    # ADR negative
    adr_neg_count = (df["adr"] < 0).sum()
    if adr_neg_count > 0:
        if verbose:
            print(f"4b. Found {adr_neg_count} row(s) with negative ADR")
        df.loc[df["adr"] < 0, "adr"] = np.nan
        log.append(("Negative ADR imputed", adr_neg_count, "set to NaN then imputed"))

    # Impute NaN ADR by room type median
    adr_nan_count = df["adr"].isnull().sum()
    if adr_nan_count > 0:
        df["adr"] = df.groupby("reserved_room_type")["adr"].transform(
            lambda x: x.fillna(x.median())
        )
        # If any remaining NaN (e.g., room type with all NaN), fall back to global median
        df["adr"] = df["adr"].fillna(df["adr"].median())
        if verbose:
            print(f"4c. Imputed {adr_nan_count} ADR values with room-type median")

    # --- 5. Drop columns exceeding missing threshold ---
    for col in COLS_TO_DROP_MISSING:
        if col in df.columns:
            missing_rate = df[col].isnull().mean()
            if missing_rate >= MISSING_THRESHOLD:
                df = df.drop(columns=[col])
                if verbose:
                    print(f"5. Dropped '{col}' -- {missing_rate*100:.1f}% missing (threshold: {MISSING_THRESHOLD*100:.0f}%)")
                log.append((f"Drop '{col}'", 0, f"{missing_rate*100:.1f}% missing"))

    # --- 6. Impute agent ---
    if "agent" in df.columns:
        agent_missing = df["agent"].isnull().sum()
        if agent_missing > 0:
            # Create has_agent flag BEFORE filling
            df["has_agent"] = df["agent"].notnull().astype(int)
            # Fill missing with -1
            df["agent"] = df["agent"].fillna(-1)
            if verbose:
                print(f"6. Imputed agent: {agent_missing} missing -> -1; created 'has_agent' binary flag")
            log.append(("Impute agent", agent_missing, f"filled with -1, created has_agent flag"))

    # --- 7. Impute country ---
    if "country" in df.columns:
        country_missing = df["country"].isnull().sum()
        if country_missing > 0:
            mode_country = df["country"].mode()[0]
            df["country"] = df["country"].fillna(mode_country)
            if verbose:
                print(f"7. Imputed country: {country_missing} missing -> '{mode_country}' (mode)")
            log.append(("Impute country", country_missing, f"mode='{mode_country}'"))

    # --- Summary ---
    final_rows = len(df)
    total_removed = initial_rows - final_rows
    if verbose:
        print(f"\n{'='*55}")
        print(f"CLEANING COMPLETE: {initial_rows:,} -> {final_rows:,} rows")
        print(f"  Removed: {total_removed:,} rows ({total_removed/initial_rows*100:.1f}%)")
        print(f"  Columns: {len(df.columns)}")
        print(f"  Missing values remaining: {df.isnull().sum().sum()}")
        print(f"{'='*55}")

    # Attach cleaning log for later reference
    df.attrs["cleaning_log"] = log
    df.attrs["initial_rows"] = initial_rows
    df.attrs["final_rows"] = final_rows

    return df


# =============================================================================
# STAGE C: FEATURE ENGINEERING
# =============================================================================


def engineer_features(df, verbose=True):
    """
    Create engineered features from existing columns.

    New features:
        - total_nights: weekend + week nights
        - total_guests: adults + children + babies
        - has_kids: binary (children > 0)
        - has_babies: binary (babies > 0)
        - room_changed: binary (reserved_room_type != assigned_room_type)
        - total_previous_bookings: sum of previous cancellations + non-cancellations
        - cancellation_history_ratio: previous_cancellations / total_previous_bookings
        - is_long_stay: binary (total_nights > 7)
        - lead_time_category: binned lead time

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.
    verbose : bool
        Print features created.

    Returns
    -------
    pd.DataFrame
        Dataset with new feature columns.
    """
    new_features = []

    # --- total_nights ---
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    new_features.append("total_nights")

    # --- total_guests ---
    df["total_guests"] = df["adults"] + df["children"].fillna(0) + df["babies"]
    new_features.append("total_guests")

    # --- has_kids ---
    df["has_kids"] = (df["children"] > 0).astype(int)
    new_features.append("has_kids")

    # --- has_babies ---
    df["has_babies"] = (df["babies"] > 0).astype(int)
    new_features.append("has_babies")

    # --- room_changed ---
    if "reserved_room_type" in df.columns and "assigned_room_type" in df.columns:
        df["room_changed"] = (df["reserved_room_type"] != df["assigned_room_type"]).astype(int)
        new_features.append("room_changed")

    # --- total_previous_bookings ---
    df["total_previous_bookings"] = df["previous_cancellations"] + df["previous_bookings_not_canceled"]
    new_features.append("total_previous_bookings")

    # --- cancellation_history_ratio ---
    # Safely compute: if total_previous_bookings > 0, use ratio; else 0
    mask = df["total_previous_bookings"] > 0
    df["cancellation_history_ratio"] = 0.0
    df.loc[mask, "cancellation_history_ratio"] = (
        df.loc[mask, "previous_cancellations"] / df.loc[mask, "total_previous_bookings"]
    )
    new_features.append("cancellation_history_ratio")

    # --- is_long_stay ---
    df["is_long_stay"] = (df["total_nights"] > 7).astype(int)
    new_features.append("is_long_stay")

    # --- is_weekend_booking ---
    # arrival_date_day_of_month doesn't directly give day of week,
    # but we can approximate: bookings with weekend nights only
    df["is_weekend_only"] = ((df["stays_in_weekend_nights"] > 0) & (df["stays_in_week_nights"] == 0)).astype(int)
    new_features.append("is_weekend_only")

    # --- lead_time_category ---
    df["lead_time_category"] = pd.cut(
        df["lead_time"],
        bins=LEAD_TIME_BINS,
        labels=LEAD_TIME_LABELS,
        right=True,
    )
    new_features.append("lead_time_category")

    if verbose:
        print("ENGINEERED FEATURES:")
        for i, feat in enumerate(new_features, 1):
            # Show correlation with target if target exists
            if TARGET in df.columns:
                corr = df[feat].corr(df[TARGET]) if df[feat].dtype != "category" else "N/A (cat)"
                if isinstance(corr, float):
                    print(f"  {i:2d}. {feat:35s} corr_with_target = {corr:+.4f}")
                else:
                    print(f"  {i:2d}. {feat:35s} corr_with_target = {corr}")
            else:
                print(f"  {i:2d}. {feat}")
        print(f"\n  Total features after engineering: {len(df.columns)}")

    return df


# =============================================================================
# STAGE D: PREPROCESSING PIPELINE
# =============================================================================


def prepare_country_column(df):
    """
    Group rare countries into 'Other' to reduce cardinality.

    Keeps the top N countries by frequency, replaces the rest with 'Other'.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with 'country' column.

    Returns
    -------
    pd.DataFrame
        Dataset with grouped country column.
    """
    if "country" not in df.columns:
        return df

    top_countries = df["country"].value_counts().head(TOP_N_COUNTRIES).index.tolist()
    df["country"] = df["country"].apply(lambda x: x if x in top_countries else "Other")
    print(f"  Country column: {df['country'].nunique()} unique values "
          f"(top {TOP_N_COUNTRIES} + 'Other')")
    return df


def winsorize_features(df, verbose=True):
    """
    Cap numeric features at lower and upper percentiles to reduce outlier influence.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    verbose : bool
        Print capping details.

    Returns
    -------
    pd.DataFrame
        Dataset with winsorized numeric columns.
    """
    capped_cols = []
    for col in COLS_TO_WINSORIZE:
        if col not in df.columns:
            continue
        lower = df[col].quantile(OUTLIER_LOWER_PERCENTILE / 100)
        upper = df[col].quantile(OUTLIER_UPPER_PERCENTILE / 100)
        original_range = (df[col].min(), df[col].max())

        if lower < upper:  # Only cap if there's actual spread
            df[col] = df[col].clip(lower, upper)
            capped_cols.append((col, original_range, (lower, upper)))

    if verbose:
        print("WINSORIZED FEATURES (1st/99th percentile):")
        for col, orig, new in capped_cols:
            print(f"  {col:35s}: [{orig[0]:.1f}, {orig[1]:.1f}] -> [{new[0]:.1f}, {new[1]:.1f}]")
        print()

    return df


def encode_categoricals(df, fit_encoder=None, verbose=True):
    """
    One-hot encode categorical columns.

    For high-cardinality columns (country), groups rare categories first.
    Uses the category dtype for efficient storage of categorical columns.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    fit_encoder : ColumnTransformer or None
        If None, fits a new encoder. If provided, uses it to transform.
    verbose : bool
        Print encoding details.

    Returns
    -------
    tuple : (pd.DataFrame, ColumnTransformer)
        Encoded DataFrame and fitted encoder.
    """
    # First, group rare countries
    df = prepare_country_column(df)

    # Build the list of categorical columns to encode
    cat_cols_to_encode = [c for c in CATEGORICAL_COLS if c in df.columns]

    if fit_encoder is None:
        # Fit new encoder
        encoder = ColumnTransformer(
            transformers=[
                ("onehot", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols_to_encode),
            ],
            remainder="passthrough",  # Keep numeric columns
            verbose_feature_names_out=False,
        )
        encoded_array = encoder.fit_transform(df)
        feature_names = encoder.get_feature_names_out()
        encoded_df = pd.DataFrame(encoded_array, columns=feature_names, index=df.index)

        if verbose:
            print(f"ENCODED CATEGORICALS:")
            print(f"  Input columns encoded: {len(cat_cols_to_encode)}")
            print(f"  Output columns after one-hot: {len([n for n in feature_names if n in cat_cols_to_encode or any(c in n for c in cat_cols_to_encode)])}")
            print(f"  Total features after encoding: {len(feature_names)}")

        return encoded_df, encoder
    else:
        # Transform using provided encoder
        encoded_array = fit_encoder.transform(df)
        feature_names = fit_encoder.get_feature_names_out()
        encoded_df = pd.DataFrame(encoded_array, columns=feature_names, index=df.index)

        if verbose:
            print(f"  Applied existing encoder: {len(feature_names)} features")

        return encoded_df, fit_encoder


def split_and_scale(X, y, verbose=True):
    """
    Stratified train/test split followed by RobustScaler.

    Scaling is fit on train only, then applied to test.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    verbose : bool
        Print split summary.

    Returns
    -------
    tuple : (X_train, X_test, y_train, y_test, scaler)
    """
    # --- Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    # --- Scale ---
    if SCALER_TYPE == "robust":
        scaler = RobustScaler()
    else:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()

    # Identify columns to scale (numeric features, not dummies)
    # After encoding, we scale all columns (dummy scaling is harmless)
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    if verbose:
        print(f"\nTRAIN/TEST SPLIT:")
        print(f"  X_train: {X_train_scaled.shape[0]:,} rows x {X_train_scaled.shape[1]} features")
        print(f"  X_test:  {X_test_scaled.shape[0]:,} rows x {X_test_scaled.shape[1]} features")
        print(f"  y_train: {y_train.value_counts().to_dict()}")
        print(f"  y_test:  {y_test.value_counts().to_dict()}")
        print(f"  Scaler:  {SCALER_TYPE}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def apply_smote(X_train, y_train, verbose=True):
    """
    Apply SMOTE oversampling to the training set only.

    Parameters
    ----------
    X_train : pd.DataFrame
        Scaled training features.
    y_train : pd.Series
        Training labels.
    verbose : bool
        Print before/after class distribution.

    Returns
    -------
    tuple : (X_train_balanced, y_train_balanced)
    """
    smote = SMOTE(
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=SMOTE_RANDOM_STATE,
    )

    if verbose:
        before = y_train.value_counts().to_dict()

    X_bal, y_bal = smote.fit_resample(X_train, y_train)

    if verbose:
        after = y_bal.value_counts().to_dict()
        print(f"\nSMOTE OVERSAMPLING:")
        print(f"  Before: {before}")
        print(f"  After:  {after}")
        print(f"  Synthesized: {after[1] - before[1]:,} minority class samples")

    return X_bal, y_bal, smote


# =============================================================================
# FULL PIPELINE (convenience function)
# =============================================================================


def run_full_preprocessing(
    filepath=None,
    verbose=True,
    return_encoder=False,
    return_scaler=False,
):
    """
    Run the complete preprocessing pipeline from raw CSV to model-ready data.

    Stages:
        A. Load & Clean
        C. Feature Engineering
        D1. Winsorize outliers
        D2. Encode categoricals
        D3. Train/test split & scale
        D4. SMOTE (on training only)

    Parameters
    ----------
    filepath : str, optional
        Path to CSV.
    verbose : bool
        Print progress at each stage.
    return_encoder : bool
        If True, return the fitted encoder.
    return_scaler : bool
        If True, return the fitted scaler.

    Returns
    -------
    dict with keys:
        X_train, X_test, y_train, y_test (all scaled/preprocessed)
        encoder, scaler (if requested)
        df_clean (cleaned DataFrame before encoding)
        df_engineered (after feature engineering, before encoding)
    """
    # --- Stage A: Load & Clean ---
    if verbose:
        print("=" * 55)
        print("STAGE A: LOAD & CLEAN")
        print("=" * 55)
    df = load_data(filepath)
    df = clean_data(df, verbose=verbose)

    # --- Stage C: Feature Engineering ---
    if verbose:
        print("\n" + "=" * 55)
        print("STAGE C: FEATURE ENGINEERING")
        print("=" * 55)
    df = engineer_features(df, verbose=verbose)

    # Save a copy for EDA reference
    df_engineered = df.copy()

    # --- Separate features and target ---
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    # Remove lead_time_category (it's an alternative representation of lead_time)
    if "lead_time_category" in X.columns:
        X = X.drop(columns=["lead_time_category"])

    # --- Stage D1: Winsorize ---
    if verbose:
        print("\n" + "=" * 55)
        print("STAGE D1: WINSORIZE OUTLIERS")
        print("=" * 55)
    X = winsorize_features(X, verbose=verbose)

    # --- Stage D2: Encode ---
    if verbose:
        print("=" * 55)
        print("STAGE D2: ENCODE CATEGORICALS")
        print("=" * 55)
    X_encoded, encoder = encode_categoricals(X, verbose=verbose)

    # --- Stage D3: Split & Scale ---
    if verbose:
        print("\n" + "=" * 55)
        print("STAGE D3: SPLIT & SCALE")
        print("=" * 55)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X_encoded, y, verbose=verbose)

    # --- Stage D4: SMOTE ---
    if verbose:
        print("\n" + "=" * 55)
        print("STAGE D4: SMOTE OVERSAMPLING")
        print("=" * 55)
    X_train_bal, y_train_bal, smote_obj = apply_smote(X_train, y_train, verbose=verbose)

    # --- Summary ---
    if verbose:
        print("\n" + "=" * 55)
        print("PREPROCESSING COMPLETE -- DATA READY FOR MODELING")
        print("=" * 55)
        print(f"  Training set:   {X_train_bal.shape[0]:,} rows x {X_train_bal.shape[1]} features (balanced)")
        print(f"  Test set:       {X_test.shape[0]:,} rows x {X_test.shape[1]} features (real distribution)")
        print(f"  Class balance:  {y_train_bal.value_counts().to_dict()}")

    # Build result
    result = {
        "X_train": X_train_bal,
        "X_test": X_test,
        "y_train": y_train_bal,
        "y_test": y_test,
        "df_clean": df,  # Before encoding, after cleaning + engineering
        "df_engineered": df_engineered,
        "encoder": encoder,
        "scaler": scaler,
        "smote": smote_obj,
        "feature_names": list(X_train_bal.columns),
    }

    return result


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    result = run_full_preprocessing(verbose=True)
    print("\nResult keys:", list(result.keys()))
    print("Feature names (first 10):", result["feature_names"][:10])
    print("Feature names (last 10):", result["feature_names"][-10:])
