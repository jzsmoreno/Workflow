"""Streamlit app for multi-step time series forecasting."""

import os
import sys

# Make the repository root importable regardless of the directory
# ``streamlit run`` is launched from (this file lives in forecasting/).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from likelihood.tools import *
from workflow.forecasting.figure import *
from workflow.forecasting.series import *

# SimpleNetRNN lives in forecasting/model_tensor.py; make it importable.
if os.path.join(_REPO_ROOT, "forecasting") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "forecasting"))
from model_tensor import SimpleNetRNN


def _load_trainable_model(saved_path, n_neurons=10):
    """
    Rebuild a trainable SimpleNetRNN from a SavedModel's weights.

    The SavedModel itself is inference-only, but its variables can be
    loaded into a freshly constructed model with the same architecture,
    which then supports ``fit`` / ``predict`` / ``evaluate``.
    """
    import shutil
    import tempfile

    saved = tf.saved_model.load(saved_path)
    fn = saved.signatures["serving_default"]
    out_spec = fn.structured_outputs["output_0"]
    output_units = int(out_spec.shape[-1])

    # The exported time dimension is dynamic (None), so any window length
    # builds the layers; the actual window comes from the data at inference.
    model = SimpleNetRNN(n_neurons=n_neurons, output_units=output_units)
    model(tf.zeros((1, 86, 1)), training=False)  # build the layers

    # TF's file_io cannot handle non-ASCII Windows paths (e.g. accented
    # usernames), so copy the variables to an ASCII temp dir first.
    tmp_vars = os.path.join(tempfile.gettempdir(), "model_tensor_vars")
    shutil.rmtree(tmp_vars, ignore_errors=True)
    shutil.copytree(os.path.join(saved_path, "variables"), tmp_vars)
    # The SavedModel variables dir has no checkpoint manifest; create one so
    # tf.train.list_variables can read it.
    with open(os.path.join(tmp_vars, "checkpoint"), "w") as f:
        f.write(
            'model_checkpoint_path: "variables"\n'
            'all_model_checkpoint_paths: "variables"\n'
        )

    available = [
        tf.train.load_variable(tmp_vars, name)
        for name, shape in tf.train.list_variables(tmp_vars)
        if shape  # skip non-variable entries like _CHECKPOINTABLE_OBJECT_GRAPH
    ]
    # Assign each weight of the rebuilt model in layer order, consuming each
    # variable at most once (several layers share identical shapes).
    pool = list(available)
    loaded = []
    for w in model.get_weights():
        idx = next((i for i, v in enumerate(pool) if v.shape == w.shape), None)
        if idx is None:
            raise RuntimeError(f"No SavedModel variable matches shape {w.shape}")
        loaded.append(np.asarray(pool.pop(idx)))
    model.set_weights(loaded)

    shutil.rmtree(tmp_vars, ignore_errors=True)
    return model


np.random.seed(0)
neural_network = _load_trainable_model(
    os.path.join(_REPO_ROOT, "forecasting", "models", "model_tensor")
)
neural_network.compile(loss="mse", optimizer="adam", metrics=["mae"])

models = {"Neural Network": neural_network}

# Sección de introducción
st.title("Predicción de Series Temporales usando Redes Neuronales")
st.write("""
    Bienvenid@ a este sencillo ejemplo que ejecuta un modelo entrenado 
    de IA usando redes neuronales recurrentes para predecir series de tiempo. 
    El modelo ha sido entrenado para hacer pronósticos precisos, basándose en datos históricos.
    """)

# Selector de modelo en el sidebar
model_selector = st.sidebar.selectbox("Selecciona el modelo a utilizar:", list(models.keys()))
# Especificación de datos en el sidebar
st.sidebar.markdown("# Parámetros de Entrada:")
n_steps = st.sidebar.slider("Número de pasos temporales de las series", 4, 200, 100, 2)
val = st.sidebar.radio("Inclinación", (False, True))
n = st.sidebar.slider("Número total de series", 2, 200, 25, 1)
i_serie = st.sidebar.slider("Serie a considerar", 0, n - 1, 0, 1)
steps = st.sidebar.slider("Número de pasos del modelo", 2, n_steps - 2, 16, 2)

# The loaded head predicts the SavedModel's horizon (14). If the user picks a
# different number of steps, swap in a fresh output layer of that size (the
# recurrent weights are kept; only the head is randomly initialized).
if steps != getattr(neural_network, "output_units", None):
    # Keras 3 does not allow swapping layers on a built model, so build a
    # fresh model with the requested horizon and copy the recurrent weights
    # (only the output head is newly initialized).
    resized = SimpleNetRNN(n_neurons=neural_network.n_neurons, output_units=steps)
    resized(tf.zeros((1, 86, 1)), training=False)
    old_w = neural_network.get_weights()
    new_w = old_w[:-2] + [
        np.random.uniform(-0.5, 0.5, (neural_network.n_neurons, steps)).astype("float32"),
        np.zeros(steps, dtype="float32"),
    ]
    resized.set_weights(new_w)
    neural_network = resized
    neural_network.compile(loss="mse", optimizer="adam", metrics=["mae"])
val_train = st.sidebar.radio("Re-entrenamiento", (False, True))
p_train = st.sidebar.slider("Proporción de entrenamiento", 0.2, 1.0, 0.7, 0.1)
epochs = st.sidebar.slider("Épocas de entrenamiento", 2, 100, 10, 2)

# Generación de los datos
data_ = generate_series(n, n_steps=n_steps, incline=val)
scaler = DataScaler(np.copy(data_))
data_scale = scaler.rescale()
series = convert_to_df(np.copy(data_)).describe()

train, test = create_train_test_set(np.copy(data_scale), p_train=p_train, steps=steps)
if val_train:
    neural_network.fit(train[0][:, :, np.newaxis], train[1], epochs=epochs, verbose=0)
    models = {"Neural Network": neural_network}

# Sección de estadísticas descriptivas de los datos
st.header("Estadísticas Descriptivas de los Datos")
st.write("Aquí puedes ver las estadísticas de las series temporales generadas:")
st.dataframe(series)

# Sección de visualización de la serie temporal
st.header("Gráfico de la Serie Temporal Seleccionada")
st.write("A continuación, se muestra un gráfico de la serie temporal seleccionada:")
fig1 = plot_time_series(convert_to_df(data_), i=i_serie)
st.plotly_chart(fig1)

# Selección del modelo y predicción
model = models[model_selector]
st.header("Predicción del Modelo")
st.write("La siguiente es la predicción generada por el modelo para la serie seleccionada:")
# Forecast every series from its FIRST (n_steps - steps) points, so the
# forecast covers the last ``steps`` columns of the (n_steps-long) series and
# the scaler's polynomial detrend (which assumes the series starts at index 0)
# stays consistent.
window_len = data_.shape[1] - steps
prediction = forecasting(model, data_scale[:, :window_len], data_.shape[1], scaler)

fig2 = plot_series(convert_to_df(data_), prediction, i=i_serie)
st.plotly_chart(fig2)

if val_train:
    # Error cuadrático medio (RMSE)
    st.header("Evaluación del Modelo")
    st.write("A continuación se muestra el error cuadrático medio de la predicción:")
    rmse = model.evaluate(train[0][:, :, np.newaxis], train[1], verbose=0)
    st.write(f"Error Cuadrático Medio (RMSE): {round(float(rmse[0]), 4)}")

# Gráfico de la desviación
st.header("Desviación de la Predicción")
st.write("Aquí mostramos cómo la predicción difiere de la serie temporal original:")
fig3 = plot_displot(convert_to_df(data_), prediction, i=i_serie)
st.plotly_chart(fig3)

# Footer con más detalles
st.markdown("---")
st.write("Desarrollado por jzsmoreno. Para más información, visita nuestra documentación.")
