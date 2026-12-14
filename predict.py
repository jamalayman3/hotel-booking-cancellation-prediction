"""
PREDICTION SCRIPT — Predict cancellation probability for new bookings.

Usage:
    python predict.py                          ← runs the demo
    python predict.py --csv new_bookings.csv   ← predicts from a CSV file
    python predict.py --interactive            ← enter booking details manually

What this does:
    Takes raw booking data → runs it through the SAME preprocessing pipeline
    used during training → outputs a cancellation probability.

The pipeline uses SAVED encoder, scaler, and model from outputs/models/
to ensure predictions match what the model was trained on.
"""

import sys, os, warnings, argparse
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib

# Add project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    MODELS_DIR, DROP_COLS, TARGET, LEAD_TIME_BINS, LEAD_TIME_LABELS,
    COLS_TO_WINSORIZE, OUTLIER_LOWER_PERCENTILE, OUTLIER_UPPER_PERCENTILE,
    CATEGORICAL_COLS, TOP_N_COUNTRIES,
)

# ═══════════════════════════════════════════════════════════════
# 1. LOAD SAVED MODELS
# ═══════════════════════════════════════════════════════════════

def load_pipeline():
    """Load the saved encoder, scaler, and model."""
    encoder = joblib.load(os.path.join(MODELS_DIR, "encoder.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    model = joblib.load(os.path.join(MODELS_DIR, "model_xgboost.pkl"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))

    print("Loaded saved pipeline:")
    print(f"  Encoder:        {type(encoder).__name__}")
    print(f"  Scaler:         {type(scaler).__name__}")
    print(f"  Model:          {type(model).__name__}")
    print(f"  Feature count:  {len(feature_names)}")
    return encoder, scaler, model, feature_names


# ═══════════════════════════════════════════════════════════════
# 2. PREPROCESSING (same as training!)
# ═══════════════════════════════════════════════════════════════

def clean_new_data(df):
    """
    Apply the same cleaning steps used in Phase 2.
    - Drop leakage columns
    - Fill missing agent with -1
    - Fill missing country with 'PRT'
    """
    # Drop leakage cols (if they exist in the input)
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Handle missing agent
    if "agent" in df.columns:
        df["has_agent"] = df["agent"].notnull().astype(int)
        df["agent"] = df["agent"].fillna(-1)

    # Handle missing country
    if "country" in df.columns:
        df["country"] = df["country"].fillna("PRT")

    # Handle missing children (float → int)
    if "children" in df.columns:
        df["children"] = df["children"].fillna(0)

    return df


def engineer_new_data(df):
    """
    Create the same 10 engineered features from Phase 2.
    """
    df = df.copy()

    # Total nights
    if "stays_in_weekend_nights" in df.columns and "stays_in_week_nights" in df.columns:
        df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

    # Total guests
    if all(c in df.columns for c in ["adults", "children", "babies"]):
        df["total_guests"] = df["adults"] + df["children"].fillna(0) + df["babies"]

    # Has kids / babies
    if "children" in df.columns:
        df["has_kids"] = (df["children"] > 0).astype(int)
    if "babies" in df.columns:
        df["has_babies"] = (df["babies"] > 0).astype(int)

    # Room changed
    if "reserved_room_type" in df.columns and "assigned_room_type" in df.columns:
        df["room_changed"] = (df["reserved_room_type"] != df["assigned_room_type"]).astype(int)

    # Previous bookings total
    if "previous_cancellations" in df.columns and "previous_bookings_not_canceled" in df.columns:
        df["total_previous_bookings"] = df["previous_cancellations"] + df["previous_bookings_not_canceled"]

    # Cancellation history ratio
    if "total_previous_bookings" in df.columns and "previous_cancellations" in df.columns:
        mask = df["total_previous_bookings"] > 0
        df["cancellation_history_ratio"] = 0.0
        df.loc[mask, "cancellation_history_ratio"] = (
            df.loc[mask, "previous_cancellations"] / df.loc[mask, "total_previous_bookings"]
        )

    # Long stay / weekend only
    if "total_nights" in df.columns:
        df["is_long_stay"] = (df["total_nights"] > 7).astype(int)
    if "stays_in_weekend_nights" in df.columns and "stays_in_week_nights" in df.columns:
        df["is_weekend_only"] = ((df["stays_in_weekend_nights"] > 0) & (df["stays_in_week_nights"] == 0)).astype(int)

    # Lead time category
    if "lead_time" in df.columns:
        df["lead_time_category"] = pd.cut(
            df["lead_time"], bins=LEAD_TIME_BINS, labels=LEAD_TIME_LABELS, right=True
        )

    return df


def winsorize_new_data(df):
    """
    Cap outliers using the SAME percentile thresholds from training.
    These thresholds would ideally be saved during training and reloaded here.
    For this demo, we compute them from config values.
    """
    df = df.copy()
    for col in COLS_TO_WINSORIZE:
        if col in df.columns:
            lower = df[col].quantile(OUTLIER_LOWER_PERCENTILE / 100)
            upper = df[col].quantile(OUTLIER_UPPER_PERCENTILE / 100)
            if lower < upper:
                df[col] = df[col].clip(lower, upper)
    return df


def preprocess_for_prediction(df, encoder, scaler, feature_names):
    """
    Full preprocessing pipeline for new data.
    Takes raw booking DataFrame → returns scaled feature array ready for model.
    """
    # Step 1: Clean
    df = clean_new_data(df)

    # Step 2: Engineer features
    df = engineer_new_data(df)

    # Step 3: Winsorize
    df = winsorize_new_data(df)

    # Remove target if present (in case someone passes data with labels)
    if TARGET in df.columns:
        df = df.drop(columns=[TARGET])

    # Remove lead_time_category (categorical version — model uses numeric lead_time)
    if "lead_time_category" in df.columns:
        df = df.drop(columns=["lead_time_category"])

    # Group rare countries (top 15 + "Other")
    if "country" in df.columns:
        top_countries = df["country"].value_counts().head(TOP_N_COUNTRIES).index.tolist()
        df["country"] = df["country"].apply(lambda x: x if x in top_countries else "Other")

    # Process categorical columns to match what encoder expects
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # Step 4: Encode using SAVED encoder
    # encoder was fit on full training data with specific column order
    try:
        encoded = encoder.transform(df)
    except Exception as e:
        # If encoder fails, try to identify the issue
        print(f"Encoding error: {e}")
        print("Check that all required categorical columns are present.")
        raise

    # Step 5: Scale using SAVED scaler
    scaled = scaler.transform(encoded)

    return scaled


# ═══════════════════════════════════════════════════════════════
# 3. PREDICT
# ═══════════════════════════════════════════════════════════════

def predict(scaled_data, model, threshold=0.43):
    """
    Make predictions and return probabilities.

    Parameters:
        scaled_data: preprocessed feature array
        model: trained XGBoost model
        threshold: decision boundary (0.43 is optimal from Phase 4)

    Returns:
        DataFrame with probability, prediction, and risk label
    """
    proba = model.predict_proba(scaled_data)[:, 1]  # Probability of class 1 (Canceled)
    prediction = (proba >= threshold).astype(int)

    results = pd.DataFrame({
        "cancellation_probability": proba,
        "predicted_class": prediction,
        "risk_level": pd.cut(
            proba,
            bins=[0, 0.30, 0.50, 0.70, 1.01],
            labels=["Low", "Medium", "High", "Critical"],
        ),
    })

    return results


# ═══════════════════════════════════════════════════════════════
# 4. DEMO — Test with sample bookings
# ═══════════════════════════════════════════════════════════════

def create_demo_bookings():
    """
    Create a few example bookings to demonstrate predictions.
    These mimic the structure of the original dataset.
    """
    demo = pd.DataFrame([
        {
            # HIGH RISK: long lead time, no special requests, no deposit, online booking
            "hotel": "Resort Hotel",
            "lead_time": 200,
            "arrival_date_year": 2017,
            "arrival_date_month": "August",
            "arrival_date_week_number": 32,
            "arrival_date_day_of_month": 15,
            "stays_in_weekend_nights": 2,
            "stays_in_week_nights": 5,
            "adults": 2,
            "children": 0,
            "babies": 0,
            "meal": "BB",
            "country": "GBR",
            "market_segment": "Online TA",
            "distribution_channel": "TA/TO",
            "is_repeated_guest": 0,
            "previous_cancellations": 2,
            "previous_bookings_not_canceled": 1,
            "reserved_room_type": "A",
            "assigned_room_type": "A",
            "booking_changes": 1,
            "deposit_type": "No Deposit",
            "agent": None,  # missing
            "company": None,
            "days_in_waiting_list": 0,
            "customer_type": "Transient",
            "adr": 120.0,
            "required_car_parking_spaces": 0,
            "total_of_special_requests": 0,
            "reservation_status": "Check-Out",  # dropped by pipeline
            "reservation_status_date": "2017-08-17",
        },
        {
            # LOW RISK: short lead time, parking, special requests, deposit
            "hotel": "Resort Hotel",
            "lead_time": 14,
            "arrival_date_year": 2017,
            "arrival_date_month": "June",
            "arrival_date_week_number": 24,
            "arrival_date_day_of_month": 10,
            "stays_in_weekend_nights": 2,
            "stays_in_week_nights": 0,
            "adults": 2,
            "children": 2,
            "babies": 0,
            "meal": "HB",
            "country": "PRT",
            "market_segment": "Direct",
            "distribution_channel": "Direct",
            "is_repeated_guest": 1,
            "previous_cancellations": 0,
            "previous_bookings_not_canceled": 3,
            "reserved_room_type": "B",
            "assigned_room_type": "A",  # Room changed! (likely upgrade)
            "booking_changes": 0,
            "deposit_type": "Non Refund",
            "agent": 240.0,
            "company": None,
            "days_in_waiting_list": 0,
            "customer_type": "Transient",
            "adr": 95.0,
            "required_car_parking_spaces": 1,  # Has parking
            "total_of_special_requests": 3,
            "reservation_status": "Check-Out",
            "reservation_status_date": "2017-06-12",
        },
        {
            # MEDIUM RISK: moderate lead time, some good signs, some bad
            "hotel": "Resort Hotel",
            "lead_time": 45,
            "arrival_date_year": 2017,
            "arrival_date_month": "October",
            "arrival_date_week_number": 41,
            "arrival_date_day_of_month": 22,
            "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 2,
            "adults": 1,
            "children": 0,
            "babies": 0,
            "meal": "BB",
            "country": "DEU",
            "market_segment": "Online TA",
            "distribution_channel": "TA/TO",
            "is_repeated_guest": 0,
            "previous_cancellations": 0,
            "previous_bookings_not_canceled": 0,
            "reserved_room_type": "D",
            "assigned_room_type": "D",
            "booking_changes": 2,
            "deposit_type": "No Deposit",
            "agent": 50.0,
            "company": None,
            "days_in_waiting_list": 5,
            "customer_type": "Transient",
            "adr": 150.0,
            "required_car_parking_spaces": 0,
            "total_of_special_requests": 1,
            "reservation_status": "Canceled",
            "reservation_status_date": "2017-09-15",
        },
    ])
    return demo


def run_demo():
    """Run a demo with sample bookings."""
    print("=" * 65)
    print("HOTEL BOOKING CANCELLATION PREDICTOR")
    print("=" * 65)
    print()

    # Load pipeline
    encoder, scaler, model, feature_names = load_pipeline()

    # Create demo bookings
    bookings = create_demo_bookings()
    print(f"\nDemo: Predicting {len(bookings)} sample bookings...\n")

    # Preprocess
    scaled = preprocess_for_prediction(bookings, encoder, scaler, feature_names)

    # Predict
    results = predict(scaled, model, threshold=0.43)

    # Build display
    display = bookings[["lead_time", "country", "market_segment", "deposit_type",
                         "adr", "required_car_parking_spaces", "total_of_special_requests"]].copy()
    display["cancellation_probability"] = results["cancellation_probability"].apply(lambda x: f"{x:.1%}")
    display["risk_level"] = results["risk_level"]
    display["recommendation"] = results["risk_level"].map({
        "Low":      "Standard confirmation email",
        "Medium":   "Personalised re-confirmation",
        "High":     "Phone call + offer upgrade",
        "Critical": "Require deposit, flag manager",
    })

    print(display.to_string(index=False))
    print()

    # Explain individual prediction
    print("=" * 65)
    print("EXPLAINING BOOKING #1 (High Risk)")
    print("=" * 65)
    proba = float(results["cancellation_probability"].iloc[0])
    print(f"Cancellation probability: {proba:.1%}")
    print(f"Risk level: {results['risk_level'].iloc[0]}")
    print()
    print("Why this booking is risky:")
    print("  - lead_time = 200 days    (90+ days = 35% cancel rate)")
    print("  - car_parking = 0         (no parking = less committed)")
    print("  - special_requests = 0    (no special requirements = less invested)")
    print("  - deposit = No Deposit    (nothing to lose by cancelling)")
    print("  - previous_cancellations = 2  (history of cancelling)")
    print("  - market_segment = Online TA  (highest cancellation channel)")
    print()
    print("Recommended action: Phone call + offer complimentary upgrade")
    print("                    or require deposit to confirm.")

    print()
    print("=" * 65)
    print("EXPLAINING BOOKING #2 (Low Risk)")
    print("=" * 65)
    proba2 = float(results["cancellation_probability"].iloc[1])
    print(f"Cancellation probability: {proba2:.1%}")
    print(f"Risk level: {results['risk_level'].iloc[1]}")
    print()
    print("Why this booking is safe:")
    print("  - lead_time = 14 days     (short lead = committed)")
    print("  - car_parking = 1         (parking = strong commitment)")
    print("  - special_requests = 3    (highly invested guest)")
    print("  - deposit = Non Refund    (financial stake)")
    print("  - is_repeated_guest = 1   (loyal guest)")
    print("  - market_segment = Direct (lowest cancellation channel)")
    print("  - room_changed = True     (likely upgraded = happier)")
    print()
    print("Recommended action: Standard confirmation email. No intervention needed.")

    return bookings, results


# ═══════════════════════════════════════════════════════════════
# 5. INTERACTIVE MODE
# ═══════════════════════════════════════════════════════════════

def run_interactive():
    """Enter booking details manually and get a prediction."""
    encoder, scaler, model, feature_names = load_pipeline()

    print("\n" + "=" * 65)
    print("INTERACTIVE PREDICTION — Enter booking details")
    print("=" * 65)
    print()

    # Ask key questions
    booking = {}
    booking["lead_time"] = int(input("Lead time (days before arrival): ") or "30")
    booking["adr"] = float(input("Average Daily Rate (EUR): ") or "100")
    booking["adults"] = int(input("Number of adults: ") or "2")
    booking["children"] = int(input("Number of children: ") or "0")
    booking["babies"] = int(input("Number of babies: ") or "0")
    booking["stays_in_weekend_nights"] = int(input("Weekend nights: ") or "1")
    booking["stays_in_week_nights"] = int(input("Weekday nights: ") or "2")
    booking["total_of_special_requests"] = int(input("Special requests (0-5): ") or "0")
    booking["required_car_parking_spaces"] = int(input("Car parking spaces needed (0-1): ") or "0")
    booking["is_repeated_guest"] = int(input("Repeat guest? (0=No, 1=Yes): ") or "0")
    booking["previous_cancellations"] = int(input("Previous cancellations: ") or "0")
    booking["previous_bookings_not_canceled"] = int(input("Previous non-cancelled bookings: ") or "0")
    booking["booking_changes"] = int(input("Number of booking changes: ") or "0")
    booking["days_in_waiting_list"] = int(input("Days on waiting list: ") or "0")

    booking["country"] = input("Country code (e.g., PRT, GBR, DEU): ") or "PRT"
    booking["market_segment"] = input("Market segment (Direct/Online TA/Offline TA/TO/Groups/Corporate): ") or "Direct"
    booking["deposit_type"] = input("Deposit type (No Deposit/Non Refund/Refundable): ") or "No Deposit"
    booking["customer_type"] = input("Customer type (Transient/Contract/Group/Transient-Party): ") or "Transient"
    booking["meal"] = input("Meal plan (BB/HB/FB/SC): ") or "BB"
    booking["reserved_room_type"] = input("Reserved room type (A-H, L, P): ") or "A"
    booking["assigned_room_type"] = input("Assigned room type (A-H, I, L, P): ") or "A"
    booking["distribution_channel"] = input("Distribution channel (Direct/TA/TO/Corporate): ") or "Direct"
    booking["arrival_date_month"] = input("Arrival month (e.g., August): ") or "August"

    # Fill defaults for unused columns
    booking["hotel"] = "Resort Hotel"
    booking["arrival_date_year"] = 2017
    booking["arrival_date_week_number"] = 30
    booking["arrival_date_day_of_month"] = 15
    booking["agent"] = None
    booking["company"] = None
    booking["reservation_status"] = "Check-Out"
    booking["reservation_status_date"] = "2017-08-01"

    df = pd.DataFrame([booking])
    scaled = preprocess_for_prediction(df, encoder, scaler, feature_names)
    results = predict(scaled, model)

    proba = float(results["cancellation_probability"].iloc[0])
    risk = results["risk_level"].iloc[0]

    print()
    print("=" * 65)
    print(f"PREDICTION: {proba:.1%} chance of cancellation")
    print(f"RISK LEVEL: {risk}")
    print("=" * 65)

    if risk == "Low":
        print("Action: Standard confirmation email.")
    elif risk == "Medium":
        print("Action: Personalised re-confirmation email.")
    elif risk == "High":
        print("Action: Phone call + offer complimentary upgrade.")
    else:
        print("Action: Require deposit + flag for revenue manager review.")


# ═══════════════════════════════════════════════════════════════
# 6. BATCH PREDICTION FROM CSV
# ═══════════════════════════════════════════════════════════════

def run_batch(csv_path, output_path=None):
    """Predict cancellations for all bookings in a CSV file."""
    encoder, scaler, model, feature_names = load_pipeline()

    print(f"\nLoading bookings from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} bookings.")

    scaled = preprocess_for_prediction(df, encoder, scaler, feature_names)
    results = predict(scaled, model)

    # Combine original data with predictions
    output = df.copy()
    output["cancellation_probability"] = results["cancellation_probability"]
    output["risk_level"] = results["risk_level"]

    if output_path is None:
        output_path = csv_path.replace(".csv", "_predictions.csv")

    output.to_csv(output_path, index=False)
    print(f"Predictions saved to: {output_path}")

    # Summary
    print(f"\nRisk distribution:")
    for level in ["Low", "Medium", "High", "Critical"]:
        count = (results["risk_level"] == level).sum()
        print(f"  {level:10s}: {count:5d} bookings ({count/len(results)*100:.1f}%)")

    return output


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict hotel booking cancellations")
    parser.add_argument("--csv", type=str, help="Path to CSV file with new bookings")
    parser.add_argument("--output", type=str, help="Path for output CSV with predictions")
    parser.add_argument("--interactive", action="store_true", help="Enter booking details manually")
    args = parser.parse_args()

    if args.csv:
        run_batch(args.csv, args.output)
    elif args.interactive:
        run_interactive()
    else:
        run_demo()
