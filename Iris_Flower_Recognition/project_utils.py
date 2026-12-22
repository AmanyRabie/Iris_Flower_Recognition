"""Reusable helper functions for the Iris Flower Recognition project."""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV


def load_and_clean_data():
    """Load Iris data, remove duplicates, and handle missing numeric values."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    feature_names = list(iris.feature_names)
    target_names = list(iris.target_names)
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    X = df[feature_names].copy()
    y = df["target"].copy()
    X = X.fillna(X.median(numeric_only=True))
    return X, y, feature_names, target_names, duplicate_count


def build_model_grids():
    """Create preprocessing/model pipelines and their hyperparameter grids."""
    knn_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ])
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ])
    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(random_state=42))
    ])

    return {
        "KNN": GridSearchCV(
            knn_pipe,
            {"model__n_neighbors": [3, 5, 7, 9, 11],
             "model__weights": ["uniform", "distance"]},
            cv=5, scoring="accuracy", n_jobs=-1
        ),
        "SVM": GridSearchCV(
            svm_pipe,
            {"model__kernel": ["linear", "rbf"],
             "model__C": [0.1, 1, 10, 100],
             "model__gamma": ["scale", "auto"]},
            cv=5, scoring="accuracy", n_jobs=-1
        ),
        "Random Forest": GridSearchCV(
            rf_pipe,
            {"model__n_estimators": [100, 200],
             "model__max_depth": [None, 3, 5]},
            cv=5, scoring="accuracy", n_jobs=-1
        )
    }
