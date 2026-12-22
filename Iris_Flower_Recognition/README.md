# Iris Flower Recognition System

**Course:** Pattern Recognition (PR-2026)  
**Teaching Assistant:** Dr. Al-Zhraa Ahmed  
**Project Supervisor:** Dr. Mina Younan  
**Team size:** 9 students

## 1. Project overview
A Python machine-learning system that classifies an Iris flower from four measurements and explores unsupervised groups in the Iris dataset. The dataset contains 150 original samples, four numeric measurements, and three species. The current cleaning workflow identifies and removes one duplicated row, leaving 149 rows for this run.

## 2. Dataset and source
The project uses Scikit-learn's built-in Fisher Iris dataset. A local CSV copy is included as `iris.csv`.
Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html

Features:
- sepal length (cm)
- sepal width (cm)
- petal length (cm)
- petal width (cm)

Classes: setosa, versicolor, virginica.

## 3. Implemented course requirements
- Data inspection, missing-value checks, duplicate detection/removal, and CSV export.
- Stratified 80/20 train-test split.
- Standardization inside Scikit-learn Pipelines.
- KNN and SVM classification, plus Random Forest as an additional comparison model.
- GridSearchCV hyperparameter tuning.
- Nested five-fold cross-validation on the training split: the outer folds estimate performance while GridSearchCV tunes parameters inside each fold.
- Accuracy, macro Precision, macro Recall, macro F1-score, classification report, and confusion matrix.
- K-Means clustering with three clusters.
- Silhouette Score and Adjusted Rand Index (ARI) for clustering analysis.
- Interactive Streamlit dashboard for manual prediction and batch CSV prediction.
- Saved trained models and metrics.

## 4. Bonus features
1. **Hyperparameter optimization:** GridSearchCV searches parameter combinations for KNN, SVM, and Random Forest.
2. **PCA dimensionality reduction:** projects the standardized measurements into two principal components for visualization.
3. **Permutation Feature Importance:** estimates the effect of each feature on the selected classifier's test accuracy.
4. **Automatic model recommendation:** chooses the model with the highest mean nested cross-validation accuracy.
5. **Batch prediction and export:** accepts a CSV containing multiple flower measurements and lets the user download predictions.

## 5. Results from the current reproducible run
The dataset was deduplicated before splitting (149 rows). The split contains 119 training rows and 30 test rows. Nested cross-validation was used on the training split to reduce the optimistic bias that can occur when hyperparameter selection and evaluation use the same folds.

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Mean Nested CV Accuracy |
|---|---:|---:|---:|---:|---:|
| KNN | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9572 |
| SVM | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9659 |
| Random Forest | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9319 |

The current model recommendation is **SVM**, selected by the highest mean nested cross-validation accuracy. K-Means produced a Silhouette Score of **0.4607** and an ARI of **0.6303** in this run. These values are dataset- and split-dependent; do not describe them as guaranteed results.

## 6. Data leakage prevention
For classification, the train/test split is created before model fitting. `StandardScaler` is inside each Pipeline, so it is fitted only on the relevant training fold. Nested cross-validation evaluates the complete tuning process using outer folds, while GridSearchCV selects parameters inside each outer training fold. The final model is tuned on the full training split; the held-out test set is used only for final evaluation. K-Means is an unsupervised exploratory analysis fitted separately to the feature matrix; species labels are used only for the post-hoc ARI comparison, not to fit clusters.

## 7. Project files
- `main.py` — main workflow with reusable functions for splitting, nested evaluation, plots, clustering, and saving results.
- `project_utils.py` — reusable modules/functions for loading/cleaning data and building model pipelines and search grids.
- `app.py` — Streamlit dashboard.
- `iris.csv` — local dataset copy.
- `sample_batch.csv` — sample input for batch prediction.
- `artifacts/iris_models.joblib` — trained model bundle.
- `artifacts/metrics.json` — model metrics.
- `reports/` — plots and exported evaluation tables.
- `project_report.pdf` — concise project report.
- `TEAM_CONTRIBUTIONS.md` and `team_contributions.csv` — proposed contribution allocation; confirm before submission.
- `requirements.txt` — Python dependencies.

## 8. Installation and execution
Use Python 3.10 or newer. Open a terminal in this folder:

```bash
python -m pip install -r requirements.txt
python main.py
streamlit run app.py
```

`main.py` regenerates the trained models, metrics, and plots. The dashboard opens in the browser after the Streamlit command.

## 9. Batch input format
Upload a CSV with these exact feature columns (additional columns are allowed):

```text
sepal length (cm)
sepal width (cm)
petal length (cm)
petal width (cm)
```

See `sample_batch.csv` for an example.

## 10. Team contribution record
See `TEAM_CONTRIBUTIONS.md`. The listed roles are a proposed distribution only and must be checked and corrected by the team to match actual work before submission.

## 11. GitHub and final submission checklist
- [ ] Create a GitHub repository and upload this project.
- [ ] Replace the GitHub placeholder in the submission details with the real repository URL.
- [ ] Register the project and update its stages on APMAS, as required by the course.
- [ ] Run `main.py` and `streamlit run app.py` on a clean environment.
- [ ] Capture actual dashboard screenshots (single prediction, batch prediction, evaluation, clustering) and add them to `reports/`.
- [ ] Confirm all nine contribution descriptions with the students.
- [ ] Include the real GitHub repository URL and verify sharing permissions.
- [ ] Review the final PDF and ZIP before uploading.

**GitHub Repository URL:** Not provided yet — add the team's actual repository link.

## 12. Limitations
Iris is a small, clean, well-known teaching dataset. High test accuracy on this dataset does not establish performance on real-world flower images or other populations. This project classifies numeric flower measurements; it does not perform image recognition from uploaded photographs.
