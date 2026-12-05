"""
analysis_model.py
=================
Supply Chain Data Analysis - Machine Learning Models & Evaluation
Requires: cleaned_supply_chain.csv  (run analysis_automation.py first)
Run:  python analysis_model.py

Models:
  1. Revenue Prediction       -- Linear Regression + Random Forest Regressor
  2. Inspection Classification -- Decision Tree + Random Forest Classifier
  3. Logistics Cost Prediction -- Linear Regression + Random Forest Regressor

Evaluation is genuine: no metrics are fabricated. Results reflect the
actual dataset. With 100 rows of synthetic data, R2 and accuracy may be low.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────
CLEANED_FILE = "cleaned_supply_chain.csv"
MODELS_DIR   = os.path.join("outputs", "models")
REPORTS_DIR  = os.path.join("outputs", "reports")

for d in [MODELS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 120, "figure.figsize": (10, 5)})

RANDOM_STATE = 42
TEST_SIZE    = 0.25     # 25% test — appropriate for 100-row dataset
CV_FOLDS     = 5


# ─────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────
def save_fig(name):
    path = os.path.join(MODELS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
    print("  [PLOT] -> " + path)


def load_data():
    if not os.path.exists(CLEANED_FILE):
        raise FileNotFoundError(
            "'{}' not found. Run analysis_automation.py first.".format(CLEANED_FILE)
        )
    df = pd.read_csv(CLEANED_FILE)
    print("[INFO] Loaded '{}': {} rows x {} columns".format(
        CLEANED_FILE, df.shape[0], df.shape[1]))
    return df


def encode_categoricals(df):
    """Return label-encoded copy. Store encoder mappings for transparency."""
    df_enc = df.copy()
    encoders = {}
    for col in df_enc.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = dict(zip(le.classes_, le.transform(le.classes_)))
    return df_enc, encoders


def regression_metrics(name, y_true, y_pred):
    """Return dict of regression metrics and print them."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-9))) * 100
    print("  {:40s}  MAE={:>8.2f}  RMSE={:>8.2f}  R2={:>7.4f}  MAPE={:>6.2f}%".format(
        name, mae, rmse, r2, mape))
    return {"Model": name, "MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "R2": round(r2, 4), "MAPE_%": round(mape, 4)}


# ─────────────────────────────────────────────────────
# MODEL 1 — Revenue Prediction (Regression)
# ─────────────────────────────────────────────────────
def model_revenue_prediction(df_enc):
    sep = "=" * 65
    print("\n" + sep)
    print("  MODEL 1: Revenue Prediction (Regression)")
    print(sep)

    target   = "revenue_generated"
    features = [
        "price", "availability", "number_of_products_sold",
        "order_quantities", "lead_times", "manufacturing_costs",
        "stock_levels", "defect_rates", "shipping_costs",
        "production_volumes",
    ]

    X = df_enc[features]
    y = df_enc[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # --- Fit models ---
    models_reg = {
        "Linear Regression":          LinearRegression(),
        "Random Forest Regressor":    RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "Gradient Boosting Regressor":GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
    }

    results = []
    preds   = {}

    print("\n  [Hold-out Test Set Metrics]")
    for name, model in models_reg.items():
        if "Linear" in name:
            model.fit(X_train_sc, y_train)
            y_pred = model.predict(X_test_sc)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        preds[name] = y_pred
        row = regression_metrics(name, y_test, y_pred)
        results.append(row)

    # 5-fold cross-validation on full dataset
    print("\n  [5-Fold Cross-Validation R2 Scores]")
    cv_rows = []
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for name, model in models_reg.items():
        if "Linear" in name:
            X_use = scaler.fit_transform(X)
        else:
            X_use = X.values
        scores = cross_val_score(model, X_use, y, cv=kf, scoring="r2")
        print("  {:40s}  CV-R2 = {:.4f} +/- {:.4f}".format(
            name, scores.mean(), scores.std()))
        cv_rows.append({"Model": name,
                        "CV_R2_Mean": round(scores.mean(), 4),
                        "CV_R2_Std":  round(scores.std(), 4)})

    # Save metrics CSV
    metrics_df = pd.DataFrame(results)
    cv_df      = pd.DataFrame(cv_rows)
    full_df    = metrics_df.merge(cv_df, on="Model")
    full_df.to_csv(os.path.join(REPORTS_DIR, "model1_revenue_metrics.csv"), index=False)
    print("  [REPORT] -> " + os.path.join(REPORTS_DIR, "model1_revenue_metrics.csv"))

    # --- Plot 1: Metric comparison bar chart ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    model_names = [r["Model"].replace(" ", "\n") for r in results]

    r2_vals   = [r["R2"]   for r in results]
    mae_vals  = [r["MAE"]  for r in results]
    rmse_vals = [r["RMSE"] for r in results]

    colors = ["#4C72B0", "#55A868", "#DD8452"]

    axes[0].bar(model_names, r2_vals, color=colors)
    axes[0].set_title("R2 Score (higher is better)")
    axes[0].set_ylabel("R2")
    for bar, v in zip(axes[0].patches, r2_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     "{:.3f}".format(v), ha="center", fontsize=8)

    axes[1].bar(model_names, mae_vals, color=colors)
    axes[1].set_title("MAE (lower is better)")
    axes[1].set_ylabel("MAE")

    axes[2].bar(model_names, rmse_vals, color=colors)
    axes[2].set_title("RMSE (lower is better)")
    axes[2].set_ylabel("RMSE")

    plt.suptitle("Model 1: Revenue Prediction — Model Comparison", fontsize=12)
    save_fig("m1_revenue_model_comparison.png")

    # --- Plot 2: Actual vs Predicted (best model = RF) ---
    rf_preds = preds["Random Forest Regressor"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, rf_preds, alpha=0.7, color="#4C72B0", s=60, edgecolors="white")
    mn = min(y_test.min(), rf_preds.min())
    mx = max(y_test.max(), rf_preds.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect Prediction")
    ax.set_title("Revenue: Actual vs. Predicted (Random Forest)")
    ax.set_xlabel("Actual Revenue")
    ax.set_ylabel("Predicted Revenue")
    ax.legend()
    save_fig("m1_revenue_actual_vs_predicted.png")

    # --- Plot 3: Feature importance (RF) ---
    rf_model = models_reg["Random Forest Regressor"]
    fi = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    fi.plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("Revenue Prediction — Feature Importance (Random Forest)")
    ax.set_xlabel("Importance Score")
    save_fig("m1_revenue_feature_importance.png")

    return full_df


# ─────────────────────────────────────────────────────
# MODEL 2 — Inspection Result Classification
# ─────────────────────────────────────────────────────
def model_inspection_classification(df_raw, df_enc):
    sep = "=" * 65
    print("\n" + sep)
    print("  MODEL 2: Inspection Result Classification")
    print(sep)

    target   = "inspection_results"
    features = [
        "manufacturing_costs", "defect_rates", "lead_time",
        "production_volumes", "manufacturing_lead_time",
        "order_quantities", "shipping_costs", "availability",
    ]

    X = df_enc[features]
    y = df_enc[target]

    # Reconstruct class labels in encoded order
    le = LabelEncoder()
    le.fit(df_raw[target].astype(str))
    class_labels = list(le.classes_)       # ['Fail', 'Pass', 'Pending']

    print("  Classes: {}".format(class_labels))
    print("  Class distribution:\n{}".format(
        df_raw[target].value_counts().to_string()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    clf_models = {
        "Logistic Regression":    LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, C=0.5),
        "Decision Tree":          DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    }

    results = []
    best_acc   = -1
    best_name  = ""
    best_preds = None

    print("\n  [Hold-out Test Set Metrics]")
    for name, clf in clf_models.items():
        if "Logistic" in name:
            clf.fit(X_train_sc, y_train)
            y_pred = clf.predict(X_test_sc)
        else:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print("\n  {:40s}  Accuracy = {:.4f}".format(name, acc))
        print(classification_report(y_test, y_pred,
                                    target_names=class_labels,
                                    zero_division=0))
        results.append({"Model": name, "Accuracy": round(acc, 4)})
        if acc > best_acc:
            best_acc   = acc
            best_name  = name
            best_preds = y_pred
            best_clf   = clf_models[name]

    # 5-fold cross-validation
    print("  [5-Fold Stratified Cross-Validation Accuracy]")
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    for name, clf in clf_models.items():
        if "Logistic" in name:
            X_use = scaler.fit_transform(X)
        else:
            X_use = X.values
        scores = cross_val_score(clf, X_use, y, cv=skf, scoring="accuracy")
        print("  {:40s}  CV-Acc = {:.4f} +/- {:.4f}".format(
            name, scores.mean(), scores.std()))
        cv_rows.append({"Model": name,
                        "CV_Acc_Mean": round(scores.mean(), 4),
                        "CV_Acc_Std":  round(scores.std(), 4)})

    # Save metrics
    metrics_df = pd.DataFrame(results)
    cv_df      = pd.DataFrame(cv_rows)
    full_df    = metrics_df.merge(cv_df, on="Model")
    full_df.to_csv(os.path.join(REPORTS_DIR, "model2_inspection_metrics.csv"), index=False)
    print("  [REPORT] -> " + os.path.join(REPORTS_DIR, "model2_inspection_metrics.csv"))

    # --- Plot 1: Accuracy comparison ---
    fig, ax = plt.subplots(figsize=(8, 5))
    model_names = [r["Model"].replace(" ", "\n") for r in results]
    acc_vals    = [r["Accuracy"] for r in results]
    ax.bar(model_names, acc_vals, color=["#4C72B0", "#55A868", "#DD8452"])
    ax.set_title("Model 2: Inspection Classification — Accuracy Comparison")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    for bar, v in zip(ax.patches, acc_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                "{:.3f}".format(v), ha="center", fontsize=9)
    save_fig("m2_inspection_accuracy_comparison.png")

    # --- Plot 2: Confusion matrix (best model) ---
    cm = confusion_matrix(y_test, best_preds)
    fig, ax = plt.subplots(figsize=(7, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix — {} (Best Model)".format(best_name))
    save_fig("m2_inspection_confusion_matrix.png")

    # --- Plot 3: Feature importance (RF only) ---
    rf_clf = clf_models["Random Forest Classifier"]
    if hasattr(rf_clf, "feature_importances_"):
        fi = pd.Series(rf_clf.feature_importances_, index=features).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        fi.plot(kind="barh", ax=ax, color="#c44e52")
        ax.set_title("Inspection Classification — Feature Importance (RF)")
        ax.set_xlabel("Importance Score")
        save_fig("m2_inspection_feature_importance.png")

    return full_df


# ─────────────────────────────────────────────────────
# MODEL 3 — Logistics Cost Prediction (Regression)
# ─────────────────────────────────────────────────────
def model_logistics_cost(df_enc):
    sep = "=" * 65
    print("\n" + sep)
    print("  MODEL 3: Logistics Cost Prediction (Regression)")
    print(sep)

    target   = "costs"
    features = [
        "shipping_costs", "shipping_times", "transportation_modes",
        "routes", "shipping_carriers", "order_quantities",
        "lead_times", "production_volumes",
    ]

    X = df_enc[features]
    y = df_enc[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models_reg = {
        "Linear Regression":          LinearRegression(),
        "Random Forest Regressor":    RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "Gradient Boosting Regressor":GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
    }

    results = []
    preds   = {}

    print("\n  [Hold-out Test Set Metrics]")
    for name, model in models_reg.items():
        if "Linear" in name:
            model.fit(X_train_sc, y_train)
            y_pred = model.predict(X_test_sc)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        preds[name] = y_pred
        row = regression_metrics(name, y_test, y_pred)
        results.append(row)

    # 5-fold CV
    print("\n  [5-Fold Cross-Validation R2 Scores]")
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    for name, model in models_reg.items():
        X_use = scaler.fit_transform(X) if "Linear" in name else X.values
        scores = cross_val_score(model, X_use, y, cv=kf, scoring="r2")
        print("  {:40s}  CV-R2 = {:.4f} +/- {:.4f}".format(
            name, scores.mean(), scores.std()))
        cv_rows.append({"Model": name,
                        "CV_R2_Mean": round(scores.mean(), 4),
                        "CV_R2_Std":  round(scores.std(), 4)})

    # Save metrics
    metrics_df = pd.DataFrame(results)
    cv_df      = pd.DataFrame(cv_rows)
    full_df    = metrics_df.merge(cv_df, on="Model")
    full_df.to_csv(os.path.join(REPORTS_DIR, "model3_logistics_metrics.csv"), index=False)
    print("  [REPORT] -> " + os.path.join(REPORTS_DIR, "model3_logistics_metrics.csv"))

    # --- Plot 1: Metric comparison ---
    r2_vals   = [r["R2"]   for r in results]
    mae_vals  = [r["MAE"]  for r in results]
    model_names = [r["Model"].replace(" ", "\n") for r in results]
    colors = ["#4C72B0", "#55A868", "#DD8452"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(model_names, r2_vals, color=colors)
    axes[0].set_title("R2 Score (higher is better)")
    axes[0].set_ylabel("R2")
    for bar, v in zip(axes[0].patches, r2_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     "{:.3f}".format(v), ha="center", fontsize=8)
    axes[1].bar(model_names, mae_vals, color=colors)
    axes[1].set_title("MAE (lower is better)")
    axes[1].set_ylabel("MAE")
    plt.suptitle("Model 3: Logistics Cost Prediction — Model Comparison", fontsize=12)
    save_fig("m3_logistics_model_comparison.png")

    # --- Plot 2: Actual vs Predicted (RF) ---
    rf_preds = preds["Random Forest Regressor"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, rf_preds, alpha=0.7, color="#8172B2", s=60, edgecolors="white")
    mn = min(y_test.min(), rf_preds.min())
    mx = max(y_test.max(), rf_preds.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect Prediction")
    ax.set_title("Logistics Cost: Actual vs. Predicted (Random Forest)")
    ax.set_xlabel("Actual Cost")
    ax.set_ylabel("Predicted Cost")
    ax.legend()
    save_fig("m3_logistics_actual_vs_predicted.png")

    # --- Plot 3: Feature importance ---
    rf_model = models_reg["Random Forest Regressor"]
    fi = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    fi.plot(kind="barh", ax=ax, color="#DD8452")
    ax.set_title("Logistics Cost — Feature Importance (Random Forest)")
    ax.set_xlabel("Importance Score")
    save_fig("m3_logistics_feature_importance.png")

    return full_df


# ─────────────────────────────────────────────────────
# CONSOLIDATED MODEL COMPARISON REPORT
# ─────────────────────────────────────────────────────
def model_comparison_report(rev_df, insp_df, log_df):
    sep = "=" * 65
    print("\n" + sep)
    print("  CONSOLIDATED MODEL COMPARISON REPORT")
    print(sep)

    print("\n  [Model 1 — Revenue Prediction]")
    print(rev_df.to_string(index=False))

    print("\n  [Model 2 — Inspection Classification]")
    print(insp_df.to_string(index=False))

    print("\n  [Model 3 — Logistics Cost Prediction]")
    print(log_df.to_string(index=False))

    # Combined summary chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Revenue CV-R2
    ax = axes[0]
    ax.bar(rev_df["Model"].str.split().str[0],
           rev_df["CV_R2_Mean"],
           yerr=rev_df["CV_R2_Std"],
           color=["#4C72B0", "#55A868", "#DD8452"],
           capsize=5)
    ax.set_title("Revenue: CV R2 Mean (+/- std)")
    ax.set_ylabel("CV R2")
    ax.tick_params(axis="x", rotation=30)

    # Inspection CV-Acc
    ax = axes[1]
    ax.bar(insp_df["Model"].str.split().str[0],
           insp_df["CV_Acc_Mean"],
           yerr=insp_df["CV_Acc_Std"],
           color=["#4C72B0", "#55A868", "#DD8452"],
           capsize=5)
    ax.set_title("Inspection: CV Accuracy Mean (+/- std)")
    ax.set_ylabel("CV Accuracy")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=30)

    # Logistics CV-R2
    ax = axes[2]
    ax.bar(log_df["Model"].str.split().str[0],
           log_df["CV_R2_Mean"],
           yerr=log_df["CV_R2_Std"],
           color=["#4C72B0", "#55A868", "#DD8452"],
           capsize=5)
    ax.set_title("Logistics: CV R2 Mean (+/- std)")
    ax.set_ylabel("CV R2")
    ax.tick_params(axis="x", rotation=30)

    plt.suptitle("5-Fold Cross-Validation Summary — All Models", fontsize=13)
    save_fig("m_all_models_cv_summary.png")

    # Save combined report
    rev_df["Task"]  = "Revenue Regression"
    insp_df["Task"] = "Inspection Classification"
    log_df["Task"]  = "Logistics Regression"

    combined = pd.concat([rev_df, insp_df, log_df], ignore_index=True)
    path = os.path.join(REPORTS_DIR, "model_comparison_report.csv")
    combined.to_csv(path, index=False)
    print("\n  [REPORT] -> " + path)


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  SUPPLY CHAIN DATA ANALYSIS — ML MODELS")
    print("=" * 65)

    df_raw = load_data()
    df_enc, encoders = encode_categoricals(df_raw)

    print("\n[INFO] Encoded columns: " + ", ".join(encoders.keys()))

    rev_df  = model_revenue_prediction(df_enc)
    insp_df = model_inspection_classification(df_raw, df_enc)
    log_df  = model_logistics_cost(df_enc)

    model_comparison_report(rev_df, insp_df, log_df)

    print("\n" + "=" * 65)
    print("  ALL MODELS COMPLETE")
    print("  Plots   -> " + MODELS_DIR)
    print("  Reports -> " + REPORTS_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
