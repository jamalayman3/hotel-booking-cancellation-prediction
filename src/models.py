"""
Model training, tuning, evaluation, and interpretation module.
Provides reusable functions for Logistic Regression, Random Forest, and XGBoost.

Designed to be imported by notebooks — logic lives here, narrative lives in the notebook.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from time import time

from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, learning_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Import config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    RANDOM_SEED, CV_FOLDS, FIGURES_DIR, MODELS_DIR, TABLES_DIR,
    FIG_DPI, FIG_FORMAT, MODEL_COLORS, PRIMARY_METRIC,
    LR_PARAM_GRID, LR_PARAM_GRID_FAST,
    RF_PARAM_GRID, RF_PARAM_GRID_FAST,
    XGB_PARAM_GRID, XGB_PARAM_GRID_FAST,
)

plt.rcParams["figure.dpi"] = FIG_DPI
plt.rcParams["savefig.dpi"] = FIG_DPI
sns.set_style("whitegrid")

# =============================================================================
# 1. DATA LOADING
# =============================================================================


def load_processed_data():
    """
    Load preprocessed arrays and feature names from Phase 2 output.

    Returns
    -------
    dict with X_train, X_test, y_train, y_test, feature_names
    """
    X_train = np.load(os.path.join(MODELS_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(MODELS_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(MODELS_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))

    print("Loaded processed data:")
    print(f"  X_train: {X_train.shape[0]:,} x {X_train.shape[1]}")
    print(f"  X_test:  {X_test.shape[0]:,} x {X_test.shape[1]}")
    print(f"  y_train: {len(y_train):,}  (class dist: {dict(zip(*np.unique(y_train, return_counts=True)))})")
    print(f"  y_test:  {len(y_test):,}  (class dist: {dict(zip(*np.unique(y_test, return_counts=True)))})")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train.ravel() if y_train.ndim > 1 else y_train,
        "y_test": y_test.ravel() if y_test.ndim > 1 else y_test,
        "feature_names": feature_names,
    }


# =============================================================================
# 2. EVALUATION
# =============================================================================


def compute_metrics(y_true, y_pred, y_proba=None):
    """
    Compute all classification metrics.

    Parameters
    ----------
    y_true : array
        True labels.
    y_pred : array
        Predicted labels.
    y_proba : array, optional
        Predicted probabilities for the positive class (class 1).

    Returns
    -------
    dict of metric_name -> value
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_proba is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_proba)
        metrics["PR-AUC"] = average_precision_score(y_true, y_proba)

    return metrics


def evaluate_on_test(model, X_test, y_test):
    """
    Evaluate a trained model on the test set.

    Parameters
    ----------
    model : fitted classifier
    X_test : array
    y_test : array

    Returns
    -------
    dict with y_pred, y_proba, metrics, cm
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    metrics = compute_metrics(y_test, y_pred, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": metrics,
        "confusion_matrix": cm,
    }


def print_metrics(metrics, model_name=""):
    """Pretty-print metrics dictionary."""
    header = f"  {model_name}  " if model_name else "  Metrics  "
    print(f"\n{'='*50}")
    print(f"{header:=^50}")
    print(f"{'='*50}")
    for name, value in metrics.items():
        print(f"  {name:15s}: {value:.4f}")
    print(f"{'='*50}")


# =============================================================================
# 3. LOGISTIC REGRESSION
# =============================================================================


def train_lr_baseline(X_train, y_train):
    """
    Train a baseline Logistic Regression with default settings.

    Returns
    -------
    fitted LogisticRegression
    """
    model = LogisticRegression(
        max_iter=5000,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    t0 = time()
    model.fit(X_train, y_train)
    elapsed = time() - t0
    print(f"LR Baseline trained in {elapsed:.2f}s")
    return model


def tune_lr(X_train, y_train, fast=False):
    """
    Hyperparameter tune Logistic Regression with GridSearchCV.

    Parameters
    ----------
    fast : bool
        If True, use reduced parameter grid for quick iteration.

    Returns
    -------
    fitted LogisticRegression (best estimator)
    """
    param_grid = LR_PARAM_GRID_FAST if fast else LR_PARAM_GRID
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    grid = GridSearchCV(
        LogisticRegression(max_iter=5000, random_state=RANDOM_SEED),
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
    )

    t0 = time()
    grid.fit(X_train, y_train)
    elapsed = time() - t0

    n_combos = len(grid.cv_results_["params"])
    print(f"LR Tuned in {elapsed:.1f}s ({n_combos} combinations x {CV_FOLDS}-fold CV)")
    print(f"  Best params: {grid.best_params_}")
    print(f"  Best CV F1:  {grid.best_score_:.4f}")

    return grid.best_estimator_


def interpret_lr(model, feature_names, top_n=20):
    """
    Extract and display Logistic Regression coefficients and odds ratios.

    Parameters
    ----------
    model : fitted LogisticRegression
    feature_names : list of str
    top_n : int

    Returns
    -------
    pd.DataFrame with coefficients and odds ratios
    """
    coefs = model.coef_[0]
    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefs,
        "Abs_Coefficient": np.abs(coefs),
        "Odds_Ratio": np.exp(coefs),
    }).sort_values("Abs_Coefficient", ascending=False)

    print(f"\n{'='*70}")
    print(f"LOGISTIC REGRESSION — TOP {top_n} FEATURES")
    print(f"{'='*70}")
    print(f"{'Feature':35s} {'Coef':>10s} {'Odds Ratio':>12s} {'Direction':>12s}")
    print("-" * 70)

    for _, row in coef_df.head(top_n).iterrows():
        direction = "CANCEL RISK" if row["Coefficient"] > 0 else "PROTECTIVE"
        print(f"{row['Feature'][:34]:35s} {row['Coefficient']:>10.4f} {row['Odds_Ratio']:>12.4f} {direction:>12s}")

    return coef_df


def plot_lr_coefficients(coef_df, top_n=15, save=True):
    """
    Horizontal bar chart of top Logistic Regression coefficients.
    """
    plot_df = coef_df.head(top_n).sort_values("Coefficient")

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#e74c3c" if c > 0 else "#2ecc71" for c in plot_df["Coefficient"]]

    ax.barh(plot_df["Feature"], plot_df["Coefficient"], color=colors, edgecolor="white")
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient (log-odds)", fontsize=12)
    ax.set_title("Logistic Regression — Top Feature Coefficients", fontsize=14, fontweight="bold")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#e74c3c", label="Increases Cancellation Risk"),
        Patch(facecolor="#2ecc71", label="Decreases Cancellation Risk (Protective)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, f"lr_coefficients.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    return fig


# =============================================================================
# 4. RANDOM FOREST
# =============================================================================


def train_rf_baseline(X_train, y_train):
    """
    Train a baseline Random Forest with default settings.
    """
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    t0 = time()
    model.fit(X_train, y_train)
    elapsed = time() - t0
    print(f"RF Baseline trained in {elapsed:.2f}s")
    return model


def tune_rf(X_train, y_train, fast=False):
    """
    Hyperparameter tune Random Forest with RandomizedSearchCV.

    Parameters
    ----------
    fast : bool
        If True, use reduced grid with fewer n_iter.
    """
    param_grid = RF_PARAM_GRID_FAST if fast else RF_PARAM_GRID
    n_iter = 30 if fast else 100
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_SEED),
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
        random_state=RANDOM_SEED,
    )

    t0 = time()
    search.fit(X_train, y_train)
    elapsed = time() - t0

    print(f"RF Tuned in {elapsed:.1f}s ({n_iter} iterations x {CV_FOLDS}-fold CV)")
    print(f"  Best params: {search.best_params_}")
    print(f"  Best CV F1:  {search.best_score_:.4f}")

    return search.best_estimator_


def get_rf_feature_importance(model, feature_names):
    """
    Extract Random Forest feature importance (mean decrease in impurity).
    """
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    return importance_df


def plot_rf_importance(importance_df, top_n=20, save=True):
    """
    Horizontal bar chart of Random Forest feature importance.
    """
    plot_df = importance_df.head(top_n).sort_values("Importance")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(plot_df["Feature"], plot_df["Importance"], color="#2ecc71", edgecolor="white")
    ax.set_xlabel("Feature Importance (MDI)", fontsize=12)
    ax.set_title("Random Forest — Top Feature Importance", fontsize=14, fontweight="bold")

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, f"rf_importance.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    return fig


def plot_rf_oob_error(model, save=True):
    """
    If the RF model has oob_score enabled, plot OOB error.
    Otherwise, skip with a note.
    """
    if not hasattr(model, "oob_score") or not model.oob_score:
        print("OOB score not available (oob_score=False). Skipping OOB error plot.")
        return None

    # RF doesn't directly store OOB error per tree, so just display the final OOB score
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(["Random Forest"], [1 - model.oob_score_], color="#e74c3c")
    ax.set_ylabel("OOB Error Rate")
    ax.set_title(f"Random Forest OOB Error: {1 - model.oob_score_:.4f}")
    ax.set_ylim(0, 0.5)

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, f"rf_oob_error.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    return fig


# =============================================================================
# 5. XGBOOST
# =============================================================================


def train_xgb_baseline(X_train, y_train):
    """
    Train a baseline XGBoost with default settings.
    """
    model = XGBClassifier(
        random_state=RANDOM_SEED,
        n_jobs=-1,
        eval_metric="logloss",
    )
    t0 = time()
    model.fit(X_train, y_train, verbose=False)
    elapsed = time() - t0
    print(f"XGB Baseline trained in {elapsed:.2f}s")
    return model


def tune_xgb(X_train, y_train, fast=False):
    """
    Hyperparameter tune XGBoost with RandomizedSearchCV.

    Parameters
    ----------
    fast : bool
        If True, use reduced grid with fewer n_iter.
    """
    param_grid = XGB_PARAM_GRID_FAST if fast else XGB_PARAM_GRID
    n_iter = 50 if fast else 100
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    search = RandomizedSearchCV(
        XGBClassifier(random_state=RANDOM_SEED, eval_metric="logloss", n_jobs=-1),
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
        random_state=RANDOM_SEED,
    )

    t0 = time()
    search.fit(X_train, y_train, verbose=False)
    elapsed = time() - t0

    print(f"XGB Tuned in {elapsed:.1f}s ({n_iter} iterations x {CV_FOLDS}-fold CV)")
    print(f"  Best params: {search.best_params_}")
    print(f"  Best CV F1:  {search.best_score_:.4f}")

    return search.best_estimator_


def get_xgb_feature_importance(model, feature_names, importance_type="gain"):
    """
    Extract XGBoost feature importance.

    Parameters
    ----------
    importance_type : str
        'weight' (how often used), 'gain' (avg accuracy improvement),
        'cover' (how many samples affected)

    Returns
    -------
    pd.DataFrame
    """
    importance = model.get_booster().get_score(importance_type=importance_type)

    # Map F-strings like 'f0', 'f1' back to feature names
    importance_df = pd.DataFrame([
        {"Feature": feature_names[int(k[1:])], "Importance": v}
        for k, v in importance.items()
    ]).sort_values("Importance", ascending=False)

    return importance_df


def plot_xgb_importance(importance_df, importance_type="gain", top_n=20, save=True):
    """
    Horizontal bar chart of XGBoost feature importance.
    """
    plot_df = importance_df.head(top_n).sort_values("Importance")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(plot_df["Feature"], plot_df["Importance"], color="#3498db", edgecolor="white")
    ax.set_xlabel(f"Feature Importance ({importance_type})", fontsize=12)
    ax.set_title(f"XGBoost — Top Feature Importance ({importance_type})", fontsize=14, fontweight="bold")

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, f"xgb_importance_{importance_type}.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    return fig


def plot_xgb_shap(model, X_sample, feature_names, max_display=20, save=True):
    """
    Generate SHAP beeswarm summary plot for XGBoost.

    Parameters
    ----------
    model : fitted XGBClassifier
    X_sample : array
        Sample of test data (SHAP is slow on full dataset — use ~500-1000 rows).
    feature_names : list of str
    max_display : int
    save : bool
    """
    try:
        import shap
    except ImportError:
        print("SHAP not installed. Install with: pip install shap")
        return None

    # Create explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Beeswarm plot
    fig = plt.figure(figsize=(12, 10))
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )
    plt.title("XGBoost — SHAP Feature Impact on Predictions", fontsize=14, fontweight="bold", pad=15)

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, f"xgb_shap_beeswarm.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    # SHAP bar plot (mean absolute SHAP)
    fig2 = plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        max_display=max_display,
        plot_type="bar",
        show=False,
    )
    plt.title("XGBoost — Mean SHAP Value by Feature", fontsize=14, fontweight="bold", pad=15)

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, f"xgb_shap_bar.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    return shap_values, explainer


# =============================================================================
# 6. VISUALIZATION HELPERS
# =============================================================================


def plot_learning_curve(model, X, y, model_name, cv=5, save=True):
    """
    Plot learning curve: training vs validation score as sample size increases.
    """
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring="f1",
        n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10),
        random_state=RANDOM_SEED,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color="#3498db")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2, color="#e74c3c")
    ax.plot(train_sizes, train_mean, "o-", color="#3498db", label="Training F1", linewidth=2)
    ax.plot(train_sizes, val_mean, "o-", color="#e74c3c", label="Validation F1", linewidth=2)
    ax.set_xlabel("Training Samples", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title(f"{model_name} — Learning Curve", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    if save:
        fname = f"learning_curve_{model_name.lower().replace(' ', '_')}.{FIG_FORMAT}"
        plt.savefig(os.path.join(FIGURES_DIR, fname), bbox_inches="tight")
    plt.show()

    return fig


def plot_confusion_matrix(cm, model_name, save=True):
    """
    Plot a single confusion matrix with annotations.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Not Canceled", "Canceled"],
                yticklabels=["Not Canceled", "Canceled"],
                cbar_kws={"label": "Count"})
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")

    plt.tight_layout()
    if save:
        fname = f"cm_{model_name.lower().replace(' ', '_')}.{FIG_FORMAT}"
        plt.savefig(os.path.join(FIGURES_DIR, fname), bbox_inches="tight")
    plt.show()

    return fig


def plot_roc_curves(model_results_dict, save=True):
    """
    Overlay ROC curves for multiple models.

    Parameters
    ----------
    model_results_dict : dict of model_name -> {"y_test": ..., "y_proba": ...}
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    for name, color in [("Logistic Regression", MODEL_COLORS["Logistic Regression"]),
                          ("Random Forest", MODEL_COLORS["Random Forest"]),
                          ("XGBoost", MODEL_COLORS["XGBoost"])]:
        if name not in model_results_dict:
            continue
        res = model_results_dict[name]
        fpr, tpr, _ = roc_curve(res["y_test"], res["y_proba"])
        auc = roc_auc_score(res["y_test"], res["y_proba"])
        ax.plot(fpr, tpr, linewidth=2.5, color=color, label=f"{name} (AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC=0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, f"roc_curves.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    return fig


def plot_pr_curves(model_results_dict, save=True):
    """
    Overlay Precision-Recall curves for multiple models.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    for name, color in [("Logistic Regression", MODEL_COLORS["Logistic Regression"]),
                          ("Random Forest", MODEL_COLORS["Random Forest"]),
                          ("XGBoost", MODEL_COLORS["XGBoost"])]:
        if name not in model_results_dict:
            continue
        res = model_results_dict[name]
        precision, recall, _ = precision_recall_curve(res["y_test"], res["y_proba"])
        pr_auc = average_precision_score(res["y_test"], res["y_proba"])
        ax.plot(recall, precision, linewidth=2.5, color=color, label=f"{name} (PR-AUC={pr_auc:.4f})")

    # Baseline = positive class rate (from any model's y_test)
    model_keys = [k for k in model_results_dict if isinstance(model_results_dict[k], dict) and "y_test" in model_results_dict[k]]
    if model_keys:
        baseline = np.mean(model_results_dict[model_keys[0]]["y_test"])
    ax.axhline(y=baseline, color="gray", linestyle="--", linewidth=1, alpha=0.7,
               label=f"Baseline ({baseline:.3f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — All Models", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(FIGURES_DIR, f"pr_curves.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    return fig


# =============================================================================
# 7. COMPLETE TRAINING PIPELINE
# =============================================================================


def train_all_models(X_train, y_train, fast=False):
    """
    Train, tune, and return all 3 models.

    Parameters
    ----------
    X_train, y_train : arrays
    fast : bool
        Use fast parameter grids for quick iteration.

    Returns
    -------
    dict of model_name -> fitted model
    """
    results = {}

    # --- Logistic Regression ---
    print("\n" + "=" * 60)
    print("MODEL 1: LOGISTIC REGRESSION")
    print("=" * 60)
    lr_baseline = train_lr_baseline(X_train, y_train)
    lr_tuned = tune_lr(X_train, y_train, fast=fast)
    results["Logistic Regression"] = lr_tuned

    # --- Random Forest ---
    print("\n" + "=" * 60)
    print("MODEL 2: RANDOM FOREST")
    print("=" * 60)
    rf_baseline = train_rf_baseline(X_train, y_train)
    rf_tuned = tune_rf(X_train, y_train, fast=fast)
    results["Random Forest"] = rf_tuned

    # --- XGBoost ---
    print("\n" + "=" * 60)
    print("MODEL 3: XGBOOST")
    print("=" * 60)
    xgb_baseline = train_xgb_baseline(X_train, y_train)
    xgb_tuned = tune_xgb(X_train, y_train, fast=fast)
    results["XGBoost"] = xgb_tuned

    print("\n" + "=" * 60)
    print("ALL 3 MODELS TRAINED & TUNED")
    print("=" * 60)

    return results


def evaluate_all_models(models_dict, X_train, y_train, X_test, y_test, feature_names):
    """
    Evaluate all models and generate interpretation plots.

    Returns
    -------
    dict with evaluation results, metric summaries, and plots
    """
    eval_results = {}
    metrics_table = []

    for model_name, model in models_dict.items():
        print(f"\n{'='*60}")
        print(f"EVALUATING: {model_name}")
        print(f"{'='*60}")

        result = evaluate_on_test(model, X_test, y_test)
        result["model"] = model
        result["model_name"] = model_name
        result["y_test"] = y_test  # Needed for ROC/PR curve plotting
        eval_results[model_name] = result

        # Print metrics
        print_metrics(result["metrics"], model_name)

        # Confusion matrix
        plot_confusion_matrix(result["confusion_matrix"], model_name)

        # Build metrics table row
        row = {"Model": model_name}
        row.update(result["metrics"])
        metrics_table.append(row)

    # --- Interpretation Plots ---
    # LR Coefficients
    if "Logistic Regression" in models_dict:
        print(f"\n{'='*60}")
        print("INTERPRETING: Logistic Regression")
        print(f"{'='*60}")
        lr_model = models_dict["Logistic Regression"]
        coef_df = interpret_lr(lr_model, feature_names)
        plot_lr_coefficients(coef_df)
        eval_results["lr_coefficients"] = coef_df

    # RF Feature Importance
    if "Random Forest" in models_dict:
        print(f"\n{'='*60}")
        print("INTERPRETING: Random Forest")
        print(f"{'='*60}")
        rf_model = models_dict["Random Forest"]
        rf_importance = get_rf_feature_importance(rf_model, feature_names)
        print("\nTop 15 RF features:")
        print(rf_importance.head(15).to_string(index=False))
        plot_rf_importance(rf_importance)
        eval_results["rf_importance"] = rf_importance

    # XGBoost Feature Importance + SHAP
    if "XGBoost" in models_dict:
        print(f"\n{'='*60}")
        print("INTERPRETING: XGBoost")
        print(f"{'='*60}")
        xgb_model = models_dict["XGBoost"]

        for imp_type in ["gain", "weight", "cover"]:
            xgb_imp = get_xgb_feature_importance(xgb_model, feature_names, importance_type=imp_type)
            print(f"\nTop 10 XGBoost features ({imp_type}):")
            print(xgb_imp.head(10).to_string(index=False))
            plot_xgb_importance(xgb_imp, importance_type=imp_type)
            eval_results[f"xgb_importance_{imp_type}"] = xgb_imp

        # SHAP (on a sample of test data for speed)
        print("\nGenerating SHAP plots (on 500 test samples)...")
        shap_indices = np.random.RandomState(RANDOM_SEED).choice(len(X_test), min(500, len(X_test)), replace=False)
        X_sample = X_test[shap_indices]
        shap_result = plot_xgb_shap(xgb_model, X_sample, feature_names)
        if shap_result is not None:
            eval_results["shap_values"], eval_results["shap_explainer"] = shap_result

    # --- Learning Curves ---
    print(f"\n{'='*60}")
    print("LEARNING CURVES")
    print(f"{'='*60}")
    # Use a subset of training data for learning curves (faster)
    n_lc = min(10000, len(X_train))
    for model_name, model in models_dict.items():
        plot_learning_curve(model, X_train[:n_lc], y_train[:n_lc], model_name)

    # --- ROC & PR Curves (all models overlaid) ---
    print(f"\n{'='*60}")
    print("COMPARATIVE PLOTS")
    print(f"{'='*60}")
    plot_roc_curves(eval_results)
    plot_pr_curves(eval_results)

    # --- Metrics Comparison Table ---
    metrics_df = pd.DataFrame(metrics_table).set_index("Model")
    print(f"\n{'='*70}")
    print("MODEL COMPARISON — TEST SET METRICS")
    print(f"{'='*70}")
    print(metrics_df.round(4).to_string())

    # Save metrics table
    metrics_df.round(4).to_csv(os.path.join(TABLES_DIR, "model_comparison.csv"))
    print(f"\nMetrics table saved to outputs/tables/model_comparison.csv")

    eval_results["metrics_df"] = metrics_df

    return eval_results


def save_all_models(models_dict, eval_results):
    """
    Save trained models and evaluation results.
    """
    for model_name, model in models_dict.items():
        fname = f"model_{model_name.lower().replace(' ', '_')}.pkl"
        joblib.dump(model, os.path.join(MODELS_DIR, fname))
        print(f"Saved: {fname}")

    # Save metrics
    if "metrics_df" in eval_results:
        eval_results["metrics_df"].round(4).to_csv(
            os.path.join(TABLES_DIR, "model_comparison.csv")
        )
        print("Saved: model_comparison.csv")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("Loading processed data...")
    data = load_processed_data()

    print("\nTraining all models (fast mode for testing)...")
    models = train_all_models(data["X_train"], data["y_train"], fast=True)

    print("\nEvaluating all models...")
    eval_results = evaluate_all_models(
        models, data["X_train"], data["y_train"],
        data["X_test"], data["y_test"], data["feature_names"],
    )

    print("\nSaving models...")
    save_all_models(models, eval_results)

    print("\nPhase 3 complete!")
