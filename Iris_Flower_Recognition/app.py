# Iris Flower Recognition - Streamlit Dashboard
# First run: python main.py
# Then: streamlit run app.py

import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Iris Flower Recognition", page_icon="🌸", layout="wide")

MODEL_PATH = "artifacts/iris_models.joblib"

st.title("🌸 Iris Flower Recognition System")
st.write("A machine learning system for flower classification and clustering.")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Please run: python main.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
models = bundle["models"]
best_name = bundle["best_name"]
best_model = bundle["best_model"]
feature_names = bundle["feature_names"]
target_names = bundle["target_names"]
results = bundle["results"]

tab1, tab2, tab3, tab4 = st.tabs([
    "Single Prediction", "Batch Prediction", "Model Evaluation", "Clustering"
])

with tab1:
    st.subheader("Predict a new flower")
    st.write("Enter the four measurements in centimeters.")

    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.number_input("Sepal length (cm)", 0.1, 10.0, 5.1, 0.1)
        sepal_width = st.number_input("Sepal width (cm)", 0.1, 10.0, 3.5, 0.1)
    with col2:
        petal_length = st.number_input("Petal length (cm)", 0.1, 10.0, 1.4, 0.1)
        petal_width = st.number_input("Petal width (cm)", 0.1, 10.0, 0.2, 0.1)

    model_choice = st.selectbox("Choose a model", list(models.keys()), index=list(models.keys()).index(best_name))
    if st.button("Predict Flower", type="primary"):
        input_data = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=feature_names
        )
        prediction = models[model_choice].predict(input_data)[0]
        st.success("Predicted species: " + target_names[int(prediction)])
        if hasattr(models[model_choice], "predict_proba"):
            probabilities = models[model_choice].predict_proba(input_data)[0]
            prob_df = pd.DataFrame({"Species": target_names, "Probability": probabilities})
            st.bar_chart(prob_df.set_index("Species"))

with tab2:
    st.subheader("Upload a CSV file for multiple predictions")
    st.write("The CSV must contain these columns:")
    st.code(", ".join(feature_names))
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            missing_columns = [col for col in feature_names if col not in batch_df.columns]
            if missing_columns:
                st.error("Missing columns: " + ", ".join(missing_columns))
            else:
                clean_batch = batch_df[feature_names].apply(pd.to_numeric, errors="coerce")
                if clean_batch.isnull().sum().sum() > 0:
                    st.error("Please check the file: some measurements are empty or not numeric.")
                else:
                    batch_model = st.selectbox("Model for batch prediction", list(models.keys()), key="batch_model")
                    predictions = models[batch_model].predict(clean_batch)
                    output_df = batch_df.copy()
                    output_df["Predicted Species"] = [target_names[int(p)] for p in predictions]
                    st.dataframe(output_df, use_container_width=True)
                    csv_data = output_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download predictions CSV",
                        data=csv_data,
                        file_name="iris_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as error:
            st.error("Could not read the file: " + str(error))

with tab3:
    st.subheader("Model comparison")
    metrics_df = pd.DataFrame(results).T
    st.dataframe(metrics_df, use_container_width=True)
    st.info("Recommended model based on the highest nested cross-validation accuracy: " + best_name)
    st.caption("Nested cross-validation is used for model selection; the held-out test set is reserved for final evaluation.")
    for image_path, title in [
        ("reports/model_comparison.png", "Model Comparison"),
        ("reports/confusion_matrix.png", "Confusion Matrix"),
        ("reports/feature_importance.png", "Feature Importance"),
        ("reports/pca_visualization.png", "PCA Visualization")
    ]:
        if os.path.exists(image_path):
            st.write("**" + title + "**")
            st.image(image_path, use_container_width=True)

with tab4:
    st.subheader("K-Means Clustering")
    st.write("K-Means groups flowers based on their measurements without using the species labels during training.")
    st.metric("Silhouette Score", round(bundle["kmeans_silhouette"], 4))
    st.metric("Adjusted Rand Index", round(bundle["kmeans_ari"], 4))
    st.caption("ARI compares the resulting groups with the known species labels after clustering; labels are not used to train K-Means.")
    if os.path.exists("reports/kmeans_clusters.png"):
        st.image("reports/kmeans_clusters.png", use_container_width=True)

st.divider()
st.caption("Dataset: Iris (Fisher, 1936) | Built with Python, Scikit-learn and Streamlit")
