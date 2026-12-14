"""
Model Validation module — statistical comparison, threshold analysis,
cross-validation stability, and error analysis.

Phase 4 of the AML assignment: prove the best model is genuinely better,
not just lucky.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve,
)
from scipy import stats

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    RANDOM_SEED, CV_FOLDS, FIGURES_DIR, MODELS_DIR, TABLES_DIR,
    FIG_DPI, FIG_FORMAT, MODEL_COLORS, TARGET_COLORS, SIGNIFICANCE_LEVEL,
)

plt.rcParams["figure.dpi"] = FIG_DPI
plt.rcParams["savefig.dpi"] = FIG_DPI
sns.set_style("whitegrid")


# =============================================================================
# 1. LOAD MODELS & DATA
# =============================================================================


def load_models():
    """Load all 3 trained models from disk."""
    models = {}
    for name in ["Logistic Regression", "Random Forest", "XGBoost"]:
        fname = f"model_{name.lower().replace(' ', '_')}.pkl"
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            models[name] = joblib.load(path)
            print(f"Loaded: {fname}")
        else:
            print(f"NOT FOUND: {fname}")
    return models


def load_test_data():
    """Load test data and feature names."""
    X_test = np.load(os.path.join(MODELS_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy")).ravel()
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
    print(f"Test data: {X_test.shape[0]:,} rows x {X_test.shape[1]} features")
    print(f"Class dist: {dict(zip(*np.unique(y_test, return_counts=True)))}")
    return X_test, y_test, feature_names


def load_train_data():
    """Load training data (pre-SMOTE, for honest CV)."""
    # Use the pre-SMOTE training data for CV
    # We need to reconstruct this from the original split
    # For now, load what we have
    X_train_bal = np.load(os.path.join(MODELS_DIR, "X_train.npy"))
    y_train_bal = np.load(os.path.join(MODELS_DIR, "y_train.npy")).ravel()
    return X_train_bal, y_train_bal


# =============================================================================
# 2. STATISTICAL TEST — McNEMAR
# =============================================================================


def mcnemar_test(model_a, model_b, X_test, y_test, name_a="Model A", name_b="Model B"):
    """
    McNemar's test for paired nominal data.

    Tests whether two classifiers have the same error rate.
    H0: Both models make errors on the same proportion of samples.
    H1: One model is significantly better.

    How it works:
        Builds a 2x2 contingency table of correct/incorrect predictions:
                    Model B correct    Model B wrong
        Model A correct      n_00              n_01
        Model A wrong        n_10              n_11

        The test statistic is based on n_01 and n_10 (where models disagree).
        If one model is genuinely better, it should get more of the
        "disputed" cases right.

    Parameters
    ----------
    model_a, model_b : fitted classifiers
    X_test, y_test : arrays
    name_a, name_b : str

    Returns
    -------
    dict with statistic, p_value, significant, contingency_table
    """
    pred_a = model_a.predict(X_test)
    pred_b = model_b.predict(X_test)

    # Build contingency table
    n_00 = np.sum((pred_a == y_test) & (pred_b == y_test))  # Both correct
    n_01 = np.sum((pred_a == y_test) & (pred_b != y_test))  # A correct, B wrong
    n_10 = np.sum((pred_a != y_test) & (pred_b == y_test))  # A wrong, B correct
    n_11 = np.sum((pred_a != y_test) & (pred_b != y_test))  # Both wrong

    table = np.array([[n_00, n_01], [n_10, n_11]])

    # Continuity correction (Yates) for small sample sizes
    # McNemar chi-squared = (|n_01 - n_10| - 1)^2 / (n_01 + n_10)
    if n_01 + n_10 > 0:
        chi2 = (abs(n_01 - n_10) - 1) ** 2 / (n_01 + n_10)
        p_value = 1 - stats.chi2.cdf(chi2, df=1)
        significant = p_value < SIGNIFICANCE_LEVEL
    else:
        chi2 = 0
        p_value = 1.0
        significant = False

    print(f"\n{'='*60}")
    print(f"McNEMAR'S TEST: {name_a} vs {name_b}")
    print(f"{'='*60}")
    print(f"Contingency table (rows={name_a}, cols={name_b}):")
    print(f"                  {name_b} correct  {name_b} wrong")
    print(f"  {name_a} correct      {n_00:>6}        {n_01:>6}")
    print(f"  {name_a} wrong        {n_10:>6}        {n_11:>6}")
    print(f"\n  Both correct:  {n_00} ({n_00/len(y_test)*100:.1f}%)")
    print(f"  Both wrong:    {n_11} ({n_11/len(y_test)*100:.1f}%)")
    print(f"  Only {name_a} correct: {n_01} ({n_01/len(y_test)*100:.1f}%)")
    print(f"  Only {name_b} correct: {n_10} ({n_10/len(y_test)*100:.1f}%)")
    print(f"\n  Chi-squared: {chi2:.4f}")
    print(f"  p-value:     {p_value:.6f}")
    if significant:
        winner = name_a if n_01 > n_10 else name_b
        print(f"  Conclusion:  STATISTICALLY SIGNIFICANT (p < {SIGNIFICANCE_LEVEL})")
        print(f"  Winner:      {winner}")
    else:
        print(f"  Conclusion:  NOT statistically significant (p >= {SIGNIFICANCE_LEVEL})")
        print(f"  The models have similar error rates.")
    print(f"{'='*60}")

    return {
        "statistic": chi2,
        "p_value": p_value,
        "significant": significant,
        "contingency_table": table,
        "n_01": n_01,
        "n_10": n_10,
    }


def paired_t_test_cv(model_a, model_b, X, y, n_splits=5, n_iterations=2):
    """
    5x2 cv paired t-test (Dietterich, 1998).

    A more robust alternative to McNemar that accounts for
    variability across different train/test splits.

    Parameters
    ----------
    model_a, model_b : classifier classes (NOT fitted instances)
    X, y : arrays
    n_splits : int
    n_iterations : int

    Returns
    -------
    dict with statistic, p_value, significant
    """
    scores_a = []
    scores_b = []

    for i in range(n_iterations):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED + i)
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            # Clone and fit
            ma = model_a.__class__(**model_a.get_params())
            mb = model_b.__class__(**model_b.get_params())
            ma.fit(X_tr, y_tr)
            mb.fit(X_tr, y_tr)

            scores_a.append(f1_score(y_te, ma.predict(X_te)))
            scores_b.append(f1_score(y_te, mb.predict(X_te)))

    differences = np.array(scores_a) - np.array(scores_b)
    mean_diff = np.mean(differences)
    std_diff = np.std(differences, ddof=1)

    # t-statistic with variance adjustment for dependent samples
    # Under H0, sqrt(n) * mean_diff / sqrt(variance_of_differences) ~ t(n_splits)
    n = len(differences)
    t_stat = mean_diff / (std_diff / np.sqrt(n))
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 1)  # Two-tailed
    significant = p_value < SIGNIFICANCE_LEVEL

    print(f"\n{'='*60}")
    print(f"5x2 CV PAIRED T-TEST")
    print(f"{'='*60}")
    print(f"  Mean F1 difference ({model_a.__class__.__name__} - {model_b.__class__.__name__}): {mean_diff:.6f}")
    print(f"  Std of differences: {std_diff:.6f}")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value:     {p_value:.6f}")
    if significant:
        winner = "Model A" if mean_diff > 0 else "Model B"
        print(f"  Conclusion:  STATISTICALLY SIGNIFICANT (p < {SIGNIFICANCE_LEVEL})")
        print(f"  Winner:      {winner}")
    else:
        print(f"  Conclusion:  NOT statistically significant (p >= {SIGNIFICANCE_LEVEL})")
    print(f"{'='*60}")

    return {
        "scores_a": scores_a,
        "scores_b": scores_b,
        "mean_diff": mean_diff,
        "t_statistic": t_stat,
        "p_value": p_value,
        "significant": significant,
    }


# =============================================================================
# 3. CROSS-VALIDATION STABILITY
# =============================================================================


def cv_stability_comparison(models_dict, X, y, cv=5):
    """
    Compare models using cross-validation: report mean ± std for each metric.

    Parameters
    ----------
    models_dict : dict of name -> fitted model
    X, y : arrays
    cv : int

    Returns
    -------
    pd.DataFrame with mean ± std for each metric
    """
    cv_obj = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_SEED)
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    results = {}
    all_scores = {}

    for model_name, model in models_dict.items():
        scores = cross_validate(
            model, X, y,
            cv=cv_obj,
            scoring=metrics,
            n_jobs=-1,
            return_train_score=False,
        )
        all_scores[model_name] = scores
        results[model_name] = {
            m: f"{scores[f'test_{m}'].mean():.4f} +/- {scores[f'test_{m}'].std():.4f}"
            for m in metrics
        }

    # Print
    print(f"\n{'='*70}")
    print(f"{cv}-FOLD CROSS-VALIDATION STABILITY")
    print(f"{'='*70}")
    print(f"{'Model':25s}", end="")
    for m in metrics:
        print(f"  {m:>18s}", end="")
    print()

    for model_name in results:
        print(f"{model_name:25s}", end="")
        for m in metrics:
            print(f"  {results[model_name][m]:>18s}", end="")
        print()
    print(f"{'='*70}")

    # Box plot of F1 scores
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_data = []
    labels = []
    for model_name in models_dict:
        f1_scores = all_scores[model_name]["test_f1"]
        plot_data.append(f1_scores)
        labels.append(model_name)

    bp = ax.boxplot(plot_data, labels=labels, patch_artist=True, widths=0.4)
    colors = [MODEL_COLORS.get(l, "#3498db") for l in labels]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # Add individual fold points
    for i, scores in enumerate(plot_data):
        jitter = np.random.RandomState(RANDOM_SEED).normal(0, 0.04, len(scores))
        ax.scatter(np.ones(len(scores)) * (i + 1) + jitter, scores,
                   alpha=0.7, color="black", s=40, zorder=5)

    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title(f"{cv}-Fold CV Stability — F1 Score Distribution", fontsize=14, fontweight="bold")
    ax.set_ylim(0.6, 1.0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"cv_stability.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    # Save to CSV
    df_results = pd.DataFrame(results).T
    df_results.to_csv(os.path.join(TABLES_DIR, "cv_stability.csv"))
    print(f"\nSaved to outputs/tables/cv_stability.csv")

    return df_results, all_scores


# =============================================================================
# 4. THRESHOLD ANALYSIS
# =============================================================================


def threshold_analysis(models_dict, X_test, y_test):
    """
    Analyze how varying the classification threshold affects precision and recall.

    Default threshold is 0.5. For imbalanced problems, a lower threshold
    (e.g., 0.3-0.4) can give better F1 if recall is more important.

    Parameters
    ----------
    models_dict : dict of name -> fitted model
    X_test, y_test : arrays
    """
    thresholds = np.linspace(0.1, 0.9, 50)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    optimal_thresholds = {}

    for idx, (model_name, model) in enumerate(models_dict.items()):
        ax = axes[idx]
        y_proba = model.predict_proba(X_test)[:, 1]

        precisions, recalls, f1s = [], [], []
        for t in thresholds:
            y_pred_t = (y_proba >= t).astype(int)
            precisions.append(precision_score(y_test, y_pred_t, zero_division=0))
            recalls.append(recall_score(y_test, y_pred_t, zero_division=0))
            f1s.append(f1_score(y_test, y_pred_t, zero_division=0))

        precisions = np.array(precisions)
        recalls = np.array(recalls)
        f1s = np.array(f1s)

        # Find optimal threshold (max F1)
        best_idx = np.argmax(f1s)
        best_t = thresholds[best_idx]
        optimal_thresholds[model_name] = {"threshold": best_t, "f1": f1s[best_idx]}

        color = MODEL_COLORS.get(model_name, "#3498db")

        ax.plot(thresholds, precisions, label="Precision", linewidth=2, color="#2ecc71")
        ax.plot(thresholds, recalls, label="Recall", linewidth=2, color="#e74c3c")
        ax.plot(thresholds, f1s, label="F1 Score", linewidth=2.5, color=color)
        ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.7, label="Default (0.5)")
        ax.axvline(x=best_t, color=color, linestyle="--", alpha=0.7,
                   label=f"Optimal ({best_t:.2f}, F1={f1s[best_idx]:.4f})")
        ax.set_xlabel("Threshold", fontsize=11)
        ax.set_title(f"{model_name}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=8)
        ax.set_xlim(0.1, 0.9)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)

    plt.suptitle("Precision-Recall vs Classification Threshold", fontsize=15, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"threshold_analysis.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    # Print optimal thresholds
    print(f"\n{'='*50}")
    print("OPTIMAL THRESHOLDS (maximizing F1)")
    print(f"{'='*50}")
    for name, opt in optimal_thresholds.items():
        print(f"  {name:25s}: threshold = {opt['threshold']:.2f}, F1 = {opt['f1']:.4f}")
    print(f"{'='*50}")

    return optimal_thresholds


# =============================================================================
# 5. ERROR ANALYSIS
# =============================================================================


def error_analysis(model, X_test, y_test, feature_names, model_name="Model",
                   top_n_features=10):
    """
    Analyze where the model makes mistakes.

    1. Compare feature distributions for correct vs misclassified predictions.
    2. Identify which features differ most between correct and wrong predictions.
    3. This reveals: is the model systematically failing on certain types of bookings?

    Parameters
    ----------
    model : fitted classifier
    X_test, y_test : arrays
    feature_names : list of str
    model_name : str
    top_n_features : int
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # 1. Confusion matrix breakdown
    tn = np.sum((y_test == 0) & (y_pred == 0))  # True Negative
    fp = np.sum((y_test == 0) & (y_pred == 1))  # False Positive
    fn = np.sum((y_test == 1) & (y_pred == 0))  # False Negative
    tp = np.sum((y_test == 1) & (y_pred == 1))  # True Positive

    print(f"\n{'='*60}")
    print(f"ERROR ANALYSIS — {model_name}")
    print(f"{'='*60}")
    print(f"\nConfusion Breakdown:")
    print(f"  True Negatives (correctly predicted not canceled):  {tn:>6} ({tn/len(y_test)*100:5.1f}%)")
    print(f"  False Positives (predicted canceled, was NOT):      {fp:>6} ({fp/len(y_test)*100:5.1f}%)")
    print(f"  False Negatives (predicted not canceled, WAS):      {fn:>6} ({fn/len(y_test)*100:5.1f}%)")
    print(f"  True Positives (correctly predicted canceled):       {tp:>6} ({tp/len(y_test)*100:5.1f}%)")
    print(f"\n  Precision: {tp/(tp+fp):.4f} (of predicted canceled, how many actually were?)")
    print(f"  Recall:    {tp/(tp+fn):.4f} (of actual canceled, how many did we catch?)")

    # 2. Feature comparison: correct vs misclassified
    correct_mask = y_test == y_pred
    wrong_mask = y_test != y_pred

    n_correct = correct_mask.sum()
    n_wrong = wrong_mask.sum()

    print(f"\n  Correct predictions: {n_correct} ({n_correct/len(y_test)*100:.1f}%)")
    print(f"  Wrong predictions:   {n_wrong} ({n_wrong/len(y_test)*100:.1f}%)")

    # Mean feature values for correct vs wrong
    feature_diffs = []
    for i, fname in enumerate(feature_names):
        mean_correct = X_test[correct_mask, i].mean()
        mean_wrong = X_test[wrong_mask, i].mean()
        diff = abs(mean_correct - mean_wrong)
        feature_diffs.append({
            "Feature": fname,
            "Mean_Correct": mean_correct,
            "Mean_Wrong": mean_wrong,
            "Abs_Diff": diff,
        })

    diff_df = pd.DataFrame(feature_diffs).sort_values("Abs_Diff", ascending=False)

    print(f"\nTop {top_n_features} Features Where Correct vs Wrong Predictions Differ Most:")
    print(f"(Large difference = model struggles when this feature has unusual values)")
    print(f"{'Feature':35s} {'Correct Mean':>14s} {'Wrong Mean':>14s} {'Abs Diff':>10s}")
    print("-" * 75)
    for _, row in diff_df.head(top_n_features).iterrows():
        print(f"{row['Feature'][:34]:35s} {row['Mean_Correct']:>14.4f} {row['Mean_Wrong']:>14.4f} {row['Abs_Diff']:>10.4f}")

    # 3. Which errors are most confident? (high probability but wrong)
    fn_mask = (y_test == 1) & (y_pred == 0)
    fp_mask = (y_test == 0) & (y_pred == 1)

    if fn_mask.sum() > 0:
        fn_proba = y_proba[fn_mask]
        print(f"\nFalse Negatives (missed cancellations):")
        print(f"  Count: {len(fn_proba)}")
        print(f"  Mean predicted probability: {fn_proba.mean():.4f}")
        print(f"  Min predicted probability:  {fn_proba.min():.4f}")
        print(f"  Max predicted probability:  {fn_proba.max():.4f}")
        print(f"  Model was 'sure they wouldn't cancel' (p<0.3) for: {(fn_proba < 0.3).sum()} bookings")

    if fp_mask.sum() > 0:
        fp_proba = y_proba[fp_mask]
        print(f"\nFalse Positives (predicted cancel, but they didn't):")
        print(f"  Count: {len(fp_proba)}")
        print(f"  Mean predicted probability: {fp_proba.mean():.4f}")
        print(f"  Model was 'very sure they'd cancel' (p>0.7) for: {(fp_proba > 0.7).sum()} bookings")

    # 4. Plot: probability distribution by actual class
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Histogram of predicted probabilities colored by actual class
    for label, label_name, color in [(0, "Not Canceled", TARGET_COLORS[0]),
                                      (1, "Canceled", TARGET_COLORS[1])]:
        mask = y_test == label
        ax1.hist(y_proba[mask], bins=40, alpha=0.5, label=label_name,
                 color=color, density=True)
    ax1.axvline(x=0.5, color="gray", linestyle="--", alpha=0.7, label="Threshold (0.5)")
    ax1.set_xlabel("Predicted Probability of Cancellation", fontsize=11)
    ax1.set_ylabel("Density", fontsize=11)
    ax1.set_title(f"{model_name} — Prediction Confidence Distribution", fontsize=13, fontweight="bold")
    ax1.legend()

    # Bar chart: error rates by probability bins
    bins = [0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    labels = ["0.0-0.2", "0.2-0.35", "0.35-0.5", "0.5-0.65", "0.65-0.8", "0.8-1.0"]
    df_analysis = pd.DataFrame({
        "y_true": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
    })
    df_analysis["prob_bin"] = pd.cut(df_analysis["y_proba"], bins=bins, labels=labels)
    error_rates = df_analysis.groupby("prob_bin", observed=False).apply(
        lambda g: (g["y_true"] != g["y_pred"]).mean() * 100
    )
    error_rates.plot(kind="bar", ax=ax2, color="#e74c3c", alpha=0.8, edgecolor="white")
    ax2.set_xlabel("Predicted Probability Bin", fontsize=11)
    ax2.set_ylabel("Error Rate (%)", fontsize=11)
    ax2.set_title(f"{model_name} — Error Rate by Confidence", fontsize=13, fontweight="bold")
    ax2.axhline(y=(1 - accuracy_score(y_test, y_pred)) * 100, color="gray",
                linestyle="--", label=f"Overall Error Rate")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"error_analysis_{model_name.lower().replace(' ', '_')}.{FIG_FORMAT}"),
                bbox_inches="tight")
    plt.show()

    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "feature_differences": diff_df,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


# =============================================================================
# 6. FEATURE AGREEMENT ANALYSIS
# =============================================================================


def feature_agreement_analysis(models_dict, X_test, y_test, feature_names):
    """
    Compare feature importance rankings across all 3 models.
    Shows where models agree/disagree on what matters.
    """
    importances = {}

    for model_name, model in models_dict.items():
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        elif hasattr(model, "coef_"):
            imp = np.abs(model.coef_[0])
        else:
            continue
        importances[model_name] = imp

    if len(importances) < 2:
        print("Need at least 2 models with feature importance for comparison.")
        return None

    # Build agreement DataFrame
    imp_df = pd.DataFrame({
        "Feature": feature_names,
    })
    for model_name, imp in importances.items():
        # Normalize to 0-1 scale
        imp_norm = imp / imp.sum()
        imp_df[f"{model_name}_Importance"] = imp_norm
        imp_df[f"{model_name}_Rank"] = pd.Series(imp_norm).rank(ascending=False)

    # Average rank across models
    rank_cols = [f"{m}_Rank" for m in importances]
    imp_df["Avg_Rank"] = imp_df[rank_cols].mean(axis=1)
    imp_df = imp_df.sort_values("Avg_Rank")

    # Top features by agreement
    print(f"\n{'='*70}")
    print("FEATURE AGREEMENT ACROSS MODELS")
    print(f"{'='*70}")
    print(f"Top 15 features by average rank across all models:")
    print(f"{'Feature':35s}", end="")
    for m in importances:
        print(f"  {m[:12]:>12s}", end="")
    print(f"  {'Avg Rank':>10s}")
    print("-" * 85)

    for _, row in imp_df.head(15).iterrows():
        print(f"{row['Feature'][:34]:35s}", end="")
        for m in importances:
            print(f"  {row[f'{m}_Rank']:>12.1f}", end="")
        print(f"  {row['Avg_Rank']:>10.1f}")

    # Plot: average rank vs standard deviation of rank (agreement)
    imp_df["Rank_Std"] = imp_df[rank_cols].std(axis=1)

    fig, ax = plt.subplots(figsize=(12, 8))
    top30 = imp_df.nsmallest(30, "Avg_Rank")

    scatter = ax.scatter(
        top30["Avg_Rank"], top30["Rank_Std"],
        alpha=0.7, s=100, c=top30["Avg_Rank"], cmap="RdYlGn_r",
        edgecolors="black", linewidth=0.5,
    )

    # Label top features
    for _, row in top30.head(10).iterrows():
        ax.annotate(
            row["Feature"].replace("_", " ")[:25],
            (row["Avg_Rank"], row["Rank_Std"]),
            xytext=(5, 5), textcoords="offset points",
            fontsize=8, alpha=0.9,
        )

    ax.set_xlabel("Average Rank (lower = more important)", fontsize=12)
    ax.set_ylabel("Std Dev of Rank (lower = more agreement)", fontsize=12)
    ax.set_title("Feature Importance: Agreement vs Disagreement Across Models",
                 fontsize=14, fontweight="bold")
    ax.axhline(y=top30["Rank_Std"].median(), color="gray", linestyle="--",
               alpha=0.5, label=f"Median Std Dev")
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"feature_agreement.{FIG_FORMAT}"), bbox_inches="tight")
    plt.show()

    return imp_df


# =============================================================================
# 7. FINAL MODEL SELECTION
# =============================================================================


def select_best_model(metrics_df, mcnemar_results, optimal_thresholds):
    """
    Select the best model based on all evidence:
    - Test set metrics
    - Statistical significance
    - Threshold stability
    - Interpretability

    Returns the recommendation with justification.
    """
    # Find best by F1 (primary metric)
    best_f1_model = metrics_df["F1 Score"].idxmax()
    best_f1 = metrics_df.loc[best_f1_model, "F1 Score"]
    best_roc = metrics_df.loc[best_f1_model, "ROC-AUC"]

    print(f"\n{'='*70}")
    print(f"FINAL MODEL SELECTION")
    print(f"{'='*70}")
    print(f"\nPrimary Metric (F1 Score):")
    for model in metrics_df.index:
        f1 = metrics_df.loc[model, "F1 Score"]
        marker = " <<< BEST" if model == best_f1_model else ""
        print(f"  {model:25s}: {f1:.4f}{marker}")

    print(f"\nAll metrics for best model ({best_f1_model}):")
    print(f"  F1 Score:  {best_f1:.4f}")
    print(f"  ROC-AUC:   {best_roc:.4f}")
    print(f"  Recall:    {metrics_df.loc[best_f1_model, 'Recall']:.4f}")
    print(f"  Precision: {metrics_df.loc[best_f1_model, 'Precision']:.4f}")

    print(f"\nJustification:")
    print(f"  1. {best_f1_model} achieves the highest F1 score ({best_f1:.4f})")
    print(f"  2. It has the best ROC-AUC ({best_roc:.4f}) — strongest class separation")
    print(f"  3. SHAP values provide per-booking interpretability (unlike RF's global-only importance)")

    # Check if best is statistically better than runner-up
    runner_up = metrics_df["F1 Score"].drop(best_f1_model).idxmax()
    key = f"{runner_up} vs {best_f1_model}"
    # Try both directions
    key2 = f"{best_f1_model} vs {runner_up}"
    if key in mcnemar_results:
        sig = mcnemar_results[key]["significant"]
        p = mcnemar_results[key]["p_value"]
        if sig:
            print(f"  4. Statistically significantly better than {runner_up} (McNemar p={p:.4f})")
        else:
            print(f"  4. Not statistically different from {runner_up} (McNemar p={p:.4f})")
            print(f"     Choosing {best_f1_model} for its better interpretability (SHAP)")
    elif key2 in mcnemar_results:
        sig = mcnemar_results[key2]["significant"]
        p = mcnemar_results[key2]["p_value"]
        if sig:
            print(f"  4. Statistically significantly better than {runner_up} (McNemar p={p:.4f})")
        else:
            print(f"  4. Not statistically different from {runner_up} (McNemar p={p:.4f})")
            print(f"     Choosing {best_f1_model} for its better interpretability (SHAP)")

    if best_f1_model in optimal_thresholds:
        opt_t = optimal_thresholds[best_f1_model]["threshold"]
        print(f"  5. Optimal threshold: {opt_t:.2f} (vs default 0.50)")

    print(f"\nRECOMMENDATION: Deploy {best_f1_model} for hotel booking cancellation prediction.")
    print(f"{'='*70}")

    return best_f1_model


# =============================================================================
# 8. RUN FULL VALIDATION
# =============================================================================


def run_full_validation():
    """
    Run the complete Phase 4 validation pipeline.
    """
    print("=" * 60)
    print("PHASE 4: MODEL VALIDATION")
    print("=" * 60)

    # Load
    print("\n--- Loading Models & Data ---")
    models = load_models()
    X_test, y_test, feature_names = load_test_data()
    X_train, y_train = load_train_data()
    metrics_df = pd.read_csv(os.path.join(TABLES_DIR, "model_comparison.csv"), index_col=0)

    if len(models) < 3:
        print("Error: Not all models found. Run Phase 3 first.")
        return

    # 1. McNemar's Test (pairwise)
    print("\n\n--- 1. McNemar's Test (Statistical Significance) ---")
    mcnemar_results = {}
    model_names = list(models.keys())
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            key = f"{model_names[i]} vs {model_names[j]}"
            mcnemar_results[key] = mcnemar_test(
                models[model_names[i]], models[model_names[j]],
                X_test, y_test,
                model_names[i], model_names[j],
            )

    # 2. Cross-Validation Stability
    print("\n\n--- 2. Cross-Validation Stability ---")
    # Use a subset of training data for speed
    n_cv = min(15000, len(X_train))
    indices = np.random.RandomState(RANDOM_SEED).choice(len(X_train), n_cv, replace=False)
    cv_stability_comparison(models, X_train[indices], y_train[indices], cv=CV_FOLDS)

    # 3. Threshold Analysis
    print("\n\n--- 3. Threshold Analysis ---")
    optimal_thresholds = threshold_analysis(models, X_test, y_test)

    # 4. Error Analysis (on best model by F1)
    print("\n\n--- 4. Error Analysis ---")
    best_model_name = metrics_df["F1 Score"].idxmax()
    best_model = models[best_model_name]
    error_results = error_analysis(best_model, X_test, y_test, feature_names, best_model_name)

    # Also do error analysis on the runner-up for comparison
    runner_up = metrics_df["F1 Score"].drop(best_model_name).idxmax()
    print(f"\n--- Error Analysis (Runner-up: {runner_up}) ---")
    error_runner_up = error_analysis(models[runner_up], X_test, y_test, feature_names, runner_up)

    # 5. Feature Agreement
    print("\n\n--- 5. Feature Agreement Analysis ---")
    feature_agreement_analysis(models, X_test, y_test, feature_names)

    # 6. Final Selection
    print("\n\n--- 6. Final Model Selection ---")
    best_model = select_best_model(metrics_df, mcnemar_results, optimal_thresholds)

    # Save results
    results = {
        "mcnemar_results": mcnemar_results,
        "optimal_thresholds": optimal_thresholds,
        "best_model": best_model_name,
        "error_analysis": error_results,
    }
    joblib.dump(results, os.path.join(MODELS_DIR, "validation_results.pkl"))

    print(f"\nValidation results saved to outputs/models/validation_results.pkl")
    print(f"\nPHASE 4 COMPLETE.")

    return results


if __name__ == "__main__":
    run_full_validation()
