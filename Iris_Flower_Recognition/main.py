"""Iris Flower Recognition: training, evaluation, clustering and reports.
Run from this folder with: python main.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, silhouette_score,
    adjusted_rand_score
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

from project_utils import load_and_clean_data, build_model_grids


def create_folders():
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("reports", exist_ok=True)


def save_dataset(X, y, target_names):
    """Save the cleaned dataset as a CSV file."""
    output = X.copy()
    output["species"] = [target_names[int(value)] for value in y]
    output.to_csv("iris.csv", index=False)


def train_and_evaluate_models(X_train, X_test, y_train, y_test, target_names):
    """Tune models, estimate CV with nested CV, and evaluate on held-out test data."""
    grids = build_model_grids()
    trained_models = {}
    results = {}
    predictions = {}
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, grid in grids.items():
        print("\nTraining", name, "...")
        # Nested CV: hyperparameter selection happens inside each outer fold.
        nested_scores = cross_val_score(
            grid, X_train, y_train, cv=outer_cv,
            scoring="accuracy", n_jobs=-1
        )
        # Fit the selected model on the complete training split only.
        grid.fit(X_train, y_train)
        model = grid.best_estimator_
        y_pred = model.predict(X_test)
        trained_models[name] = model
        predictions[name] = y_pred
        results[name] = {
            "best_params": grid.best_params_,
            "cv_mean": float(nested_scores.mean()),
            "cv_std": float(nested_scores.std()),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        }
        print("Best parameters:", grid.best_params_)
        print("Nested CV Accuracy:", round(results[name]["cv_mean"], 4))
        print("Test Accuracy:", round(results[name]["accuracy"], 4))
        print(classification_report(
            y_test, y_pred, target_names=target_names, zero_division=0
        ))

    best_name = max(results, key=lambda model_name: results[model_name]["cv_mean"])
    return trained_models, results, predictions, best_name


def save_classification_reports(results, predictions, y_test, best_name, target_names):
    """Export classification metrics and the recommended model confusion matrix."""
    pd.DataFrame(results).T.to_csv("reports/classification_report.csv")
    cm = confusion_matrix(y_test, predictions[best_name])
    pd.DataFrame(cm, index=target_names, columns=target_names).to_csv(
        "reports/best_model_confusion_matrix.csv"
    )
    return cm


def plot_confusion_matrix(cm, best_name, target_names):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Purples")
    plt.title("Confusion Matrix - " + best_name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(range(len(target_names)), target_names, rotation=15)
    plt.yticks(range(len(target_names)), target_names)
    for row in range(len(target_names)):
        for col in range(len(target_names)):
            plt.text(col, row, cm[row, col], ha="center", va="center")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150)
    plt.close()


def plot_model_comparison(results):
    names = list(results.keys())
    test_scores = [results[name]["accuracy"] for name in names]
    cv_scores = [results[name]["cv_mean"] for name in names]
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, test_scores, width, label="Test Accuracy")
    plt.bar(x + width / 2, cv_scores, width, label="Nested CV Accuracy")
    plt.xticks(x, names)
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy")
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/model_comparison.png", dpi=150)
    plt.close()


def run_clustering(X, y, target_names):
    """Fit K-Means without using species labels, then calculate cluster metrics."""
    kmeans_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KMeans(n_clusters=3, random_state=42, n_init=10))
    ])
    kmeans_pipe.fit(X)
    labels = kmeans_pipe.predict(X)
    scaled_X = kmeans_pipe.named_steps["scaler"].transform(X)
    sil_score = float(silhouette_score(scaled_X, labels))
    ari_score = float(adjusted_rand_score(y, labels))
    print("\nK-Means Silhouette Score:", round(sil_score, 4))
    print("K-Means Adjusted Rand Index (comparison only):", round(ari_score, 4))
    print("Cluster sizes:", np.bincount(labels))

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(scaled_X)
    plt.figure(figsize=(8, 5))
    for class_id, class_name in enumerate(target_names):
        mask = (y.to_numpy() == class_id)
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1], label=class_name, s=45)
    plt.title("Iris Dataset - PCA (2 Components)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/pca_visualization.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="viridis", s=45)
    plt.title("K-Means Clusters - PCA View")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.tight_layout()
    plt.savefig("reports/kmeans_clusters.png", dpi=150)
    plt.close()
    return kmeans_pipe, sil_score, ari_score


def calculate_feature_importance(best_model, X_test, y_test, feature_names):
    """Calculate and plot permutation feature importance on the test split."""
    permutation = permutation_importance(
        best_model, X_test, y_test,
        n_repeats=20, random_state=42, scoring="accuracy"
    )
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": permutation.importances_mean
    }).sort_values("Importance", ascending=False)
    importance.to_csv("reports/feature_importance.csv", index=False)
    plt.figure(figsize=(8, 5))
    plt.barh(importance["Feature"], importance["Importance"])
    plt.xlabel("Mean Accuracy Decrease")
    plt.title("Permutation Feature Importance")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("reports/feature_importance.png", dpi=150)
    plt.close()
    return importance


def save_model_bundle(models, results, best_name, feature_names, target_names,
                      kmeans_pipe, silhouette, ari, importance):
    bundle = {
        "models": models,
        "best_model": models[best_name],
        "best_name": best_name,
        "results": results,
        "feature_names": feature_names,
        "target_names": target_names,
        "kmeans": kmeans_pipe,
        "kmeans_silhouette": silhouette,
        "kmeans_ari": ari,
        "feature_importance": importance.to_dict(orient="records")
    }
    joblib.dump(bundle, "artifacts/iris_models.joblib")
    with open("artifacts/metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


def main():
    create_folders()
    X, y, feature_names, target_names, duplicate_count = load_and_clean_data()
    print("Dataset shape after cleaning:", X.shape)
    print("Removed duplicated rows:", duplicate_count)
    print("Feature names:", feature_names)
    print("Target classes:", target_names)
    print("Missing values after cleaning:", int(X.isnull().sum().sum()))
    save_dataset(X, y, target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    models, results, predictions, best_name = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, target_names
    )
    print("\nRecommended model based on nested CV:", best_name)
    cm = save_classification_reports(results, predictions, y_test, best_name, target_names)
    plot_confusion_matrix(cm, best_name, target_names)
    plot_model_comparison(results)

    kmeans_pipe, silhouette, ari = run_clustering(X, y, target_names)
    importance = calculate_feature_importance(
        models[best_name], X_test, y_test, feature_names
    )
    print("\nFeature Importance:")
    print(importance)
    save_model_bundle(
        models, results, best_name, feature_names, target_names,
        kmeans_pipe, silhouette, ari, importance
    )
    print("\nProject finished successfully!")
    print("Saved model: artifacts/iris_models.joblib")
    print("Charts and CSV reports saved inside reports/")


if __name__ == "__main__":
    main()
