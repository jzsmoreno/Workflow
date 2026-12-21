"""Streamlit app exploring the Iris dataset with a decision tree."""

import numpy as np
import pandas as pd
import streamlit as st
from figure import plotly_figure_2
from iris import iris_classifier
from sklearn.datasets import load_iris

st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸", layout="wide")

data = load_iris()
iris = pd.DataFrame(data.data, columns=data.feature_names)
classes = data.target_names
FEATURES = data.feature_names

models = {"Decision Tree": iris_classifier()}

st.title("🌸 Iris Species Prediction")
st.write(
    "Explore the Iris dataset and predict the species of a flower "
    "using a scikit-learn decision tree, right in your browser."
)

# Sidebar: model and feature inputs
st.sidebar.header("⚙️ Model settings")
model_name = st.sidebar.selectbox("Model to use:", list(models.keys()))
model = models[model_name]

st.sidebar.header("🌷 Flower measurements")
st.sidebar.caption("Set the measurements in centimeters:")
sepal_length = st.sidebar.slider("Sepal length (cm)", 0.0, 10.0, 5.0, 0.05)
sepal_width = st.sidebar.slider("Sepal width (cm)", 0.0, 5.0, 2.5, 0.05)
petal_length = st.sidebar.slider("Petal length (cm)", 0.0, 8.0, 4.0, 0.05)
petal_width = st.sidebar.slider("Petal width (cm)", 0.0, 3.0, 1.5, 0.05)

# Main area: dataset and prediction
data_tab, prediction_tab = st.tabs(["📊 Dataset", "🔮 Prediction"])

with data_tab:
    st.subheader("Dataset used")
    st.dataframe(iris, use_container_width=True)
    st.subheader("3D view of the three species")
    st.plotly_chart(plotly_figure_2(iris), use_container_width=True)

with prediction_tab:
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    st.header(f"{classes[prediction]}")
    st.success(f"**Predicted species: {classes[prediction]}**", icon="✅")

    st.subheader("Class probabilities")
    prob_df = pd.DataFrame({"Class": classes, "Probability": probabilities}).sort_values(
        "Probability", ascending=False
    )
    st.bar_chart(prob_df.set_index("Class"), use_container_width=True)

    st.subheader("Input features")
    st.table(
        pd.DataFrame(
            {"Feature": FEATURES, "Value (cm)": features[0]},
        )
    )
