# Hotel Booking Cancellation Prediction

Predicts whether a resort-hotel booking will be cancelled, so hotels can manage overbooking and revenue. The project compares **Logistic Regression, Random Forest and XGBoost** in a clean end-to-end pipeline: exploratory analysis, preprocessing, **SMOTE** for class imbalance, cross-validation, threshold analysis and **SHAP** explanations.

![SHAP feature impact](outputs/figures/xgb_shap_beeswarm.png)

## Results (held-out test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.807 | 0.557 | **0.833** | 0.668 | 0.896 | 0.723 |
| Random Forest | 0.887 | 0.740 | 0.795 | 0.767 | 0.942 | 0.827 |
| **XGBoost** | **0.893** | **0.766** | 0.778 | **0.772** | **0.947** | **0.847** |

- XGBoost gives the best overall balance; Logistic Regression catches the most cancellations (highest recall) if missing a cancellation costs more than a false alarm.
- Threshold analysis, cross-validation stability, learning curves and error analysis are in `outputs/figures/`.
- Feature importance and SHAP plots show which booking attributes drive the predictions.

## Run it

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn shap matplotlib seaborn
```

Place `hotel_bookings_resort.csv` in the project root, then run the notebooks in order:

| Notebook | What it does |
|---|---|
| `01_eda_preprocessing.ipynb` | Exploratory analysis and preprocessing |
| `02_model_training.ipynb` | Training the three models |
| `03_model_validation.ipynb` | Test-set evaluation and comparison |
| `04_analysis_recommendations.ipynb` | Interpretation and business recommendations |

`predict.py` scores new bookings with the trained models.

## Layout

```
src/config.py          paths, seed, column definitions
src/preprocessing.py   cleaning, encoding, scaling, SMOTE
src/models.py          model definitions and training
src/evaluation.py      metrics, curves, SHAP, error analysis
notebooks/             analysis notebooks
outputs/               figures and result tables
```

## Tech
Python · scikit-learn · XGBoost · imbalanced-learn · SHAP · pandas · Matplotlib
