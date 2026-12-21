"""Custom Keras models for multi-step time series forecasting."""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from likelihood.tools import *


@tf.keras.utils.register_keras_serializable(package="Custom", name="SimpleNetRNN")
class SimpleNetRNN(tf.keras.models.Model):
    """Simple stacked RNN model for sequence prediction."""

    def __init__(self, n_neurons, output_units, **kwargs):
        """
        Initialize the RNN layers of the model.

        Parameters
        ----------
        - n_neurons: int, number of neurons in the recurrent layers
        - output_units: int, number of output neurons
        - **kwargs: model configuration passed to tf.keras.models.Model
        """
        super().__init__(**kwargs)
        self.n_neurons = n_neurons
        self.output_units = output_units
        self.network = tf.keras.Sequential(
            [
                tf.keras.layers.SimpleRNN(
                    self.n_neurons, return_sequences=True, input_shape=[None, 1]
                ),
                tf.keras.layers.SimpleRNN(self.n_neurons),
                tf.keras.layers.Dense(self.output_units, activation="tanh"),
            ]
        )

    # NOTE: no @tf.function(input_signature=...) decorator here. Keras adds a
    # 'training' flag to the exported signature when the decorator is present,
    # which breaks TFSMLayer (keyword-only signature) and prevents the model
    # from being reloaded/trained from a plain .keras export.
    def call(self, x):
        """
        Forward the input sequence through the RNN layers.

        Parameters
        ----------
        - x: Tensor of shape (batch_size, time_steps, 1), input sequence

        Returns
        -------
        - Tensor of shape (batch_size, output_units), predictions
        """
        x = self.network(x)
        return x

    def get_config(self):
        """Return the model configuration for serialization."""
        config = super().get_config()

        config.update(
            {
                "n_neurons": self.n_neurons,
                "output_units": self.output_units,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="Custom", name="SimpleNetGRU")
class SimpleNetGRU(tf.keras.Model):
    """
    CNN-BiGRU architecture with multi-head attention for temporal
    feature extraction and sequence prediction.

    Parameters
    ----------
    - filters: int, number of convolutional filters
    - kernel_size: int, convolutional kernel size
    - n_units: int, number of GRU hidden units
    - output_units: int, number of output neurons
    - dropout_rate: float, dropout probability
    - recurrent_dropout_rate: float, recurrent dropout probability
    - l2_reg: float, L2 regularization coefficient
    - bidirectional: bool, whether to use a bidirectional GRU
    - output_activation: str or callable, output activation function
    - num_heads: int, number of attention heads

    Returns
    -------
    - SimpleNetGRU: initialized temporal prediction model
    """

    def __init__(
        self,
        filters=64,
        kernel_size=3,
        n_units=64,
        output_units=1,
        dropout_rate=0.2,
        recurrent_dropout_rate=0.0,
        l2_reg=1e-4,
        bidirectional=True,
        output_activation="linear",
        num_heads=4,
        **kwargs,
    ):
        """Initialize the convolutional, recurrent, attention, and output layers."""
        super().__init__(**kwargs)

        if n_units % num_heads != 0:
            raise ValueError("n_units must be divisible by num_heads.")

        self.filters = filters
        self.kernel_size = kernel_size
        self.n_units = n_units
        self.output_units = output_units
        self.dropout_rate = dropout_rate
        self.recurrent_dropout_rate = recurrent_dropout_rate
        self.l2_reg = l2_reg
        self.bidirectional = bidirectional
        self.output_activation = output_activation
        self.num_heads = num_heads

        reg = tf.keras.regularizers.l2(l2_reg)

        self.conv = tf.keras.layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            padding="same",
            activation="relu",
            kernel_regularizer=reg,
        )

        self.batch_norm = tf.keras.layers.BatchNormalization()

        gru = tf.keras.layers.GRU(
            n_units,
            return_sequences=True,
            dropout=dropout_rate,
            recurrent_dropout=recurrent_dropout_rate,
            kernel_regularizer=reg,
        )

        self.gru = tf.keras.layers.Bidirectional(gru) if bidirectional else gru

        self.projection = tf.keras.layers.Dense(n_units)

        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=n_units // num_heads, dropout=dropout_rate
        )

        self.norm = tf.keras.layers.LayerNormalization()

        self.pooling = tf.keras.layers.GlobalAveragePooling1D()

        self.dropout = tf.keras.layers.Dropout(dropout_rate)

        self.output_layer = tf.keras.layers.Dense(
            output_units, activation=output_activation, kernel_regularizer=reg
        )

    def call(self, inputs, training=None):
        """
        Extract temporal features using convolutional and recurrent layers,
        refine them with self-attention, and generate predictions.

        Parameters
        ----------
        - inputs: Tensor of shape (batch_size, time_steps, features)
        - training: bool, indicates whether the model is training

        Returns
        -------
        - Tensor of shape (batch_size, output_units), containing predictions
        """
        x = self.conv(inputs)
        x = self.batch_norm(x, training=training)

        x = self.gru(x, training=training)
        x = self.projection(x)

        attention = self.attention(x, x, training=training)

        x = self.norm(x + attention)

        x = self.pooling(x)
        x = self.dropout(x, training=training)

        return self.output_layer(x)

    def get_config(self):
        """
        Retrieve the model configuration for serialization
        and reconstruction.

        Parameters
        ----------
        - None

        Returns
        -------
        - config: dict, model configuration parameters
        """
        config = super().get_config()

        config.update(
            {
                "filters": self.filters,
                "kernel_size": self.kernel_size,
                "n_units": self.n_units,
                "output_units": self.output_units,
                "dropout_rate": self.dropout_rate,
                "recurrent_dropout_rate": self.recurrent_dropout_rate,
                "l2_reg": self.l2_reg,
                "bidirectional": self.bidirectional,
                "output_activation": self.output_activation,
                "num_heads": self.num_heads,
            }
        )

        return config


class PrintDot(tf.keras.callbacks.Callback):
    """Callback that prints a dot at the end of every training epoch."""

    def on_epoch_end(self, epoch, logs):
        """
        Print a dot, adding a line break every 100 epochs.

        Parameters
        ----------
        - epoch: int, current training epoch
        - logs: dict, metrics of the current epoch (unused)
        """
        if epoch % 100 == 0:
            print("")
        print(".", end="")


def make_predictions(model, input_model, n_steps):
    """
    Generate multi-step-ahead predictions with a trained model.

    At each iteration the model is fed the LAST ``n`` timesteps of the
    (augmented) series -- the window it was trained on -- and its
    prediction is appended; the process repeats until the series has been
    extended by ``n_steps`` columns.

    Parameters
    ----------
    - model: keras.Model, trained forecasting model
    - input_model: ndarray of shape (n_series, time_steps, 1), input series
    - n_steps: int, number of timesteps to extend the series by

    Returns
    -------
    - ndarray of shape (n_series, time_steps + n_steps), extended series
    """
    X = np.copy(input_model)
    if X.ndim == 2:
        X = X[:, :, np.newaxis]
    n = X.shape[1]
    target = X.shape[1] + n_steps

    while X.shape[1] < target:
        # Feed the last ``n`` timesteps (the training window), not a prefix.
        y_pred_one = model.predict(X[:, -n:], verbose=0)
        y_pred_one = y_pred_one[:, :, np.newaxis]
        X = np.concatenate((X, y_pred_one), axis=1)

    return X[:, :target, 0]


if __name__ == "__main__":
    num_series = 800
    series_size = 100
    n_steps = 14

    input_serie = generate_series(num_series, series_size, incline=False)
    y_new = input_serie.copy()
    print(y_new.shape)
    scaler = DataScaler(y_new, n=None)
    y_new = scaler.rescale()
    size_ = int(0.8 * y_new.shape[0])
    x_train = y_new[:size_, :-n_steps]
    y_train = y_new[:size_, -n_steps:]
    x_test = y_new[size_:, :-n_steps]
    y_test = y_new[size_:, -n_steps:]

    print(x_train.shape, y_train.shape)

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
    # optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
    )

    callbacks = [PrintDot(), early_stopping, reduce_lr]

    # --- Train the SimpleNetRNN variant and export it as the SavedModel at
    # ./models/model_tensor, replacing the previous export. Since the
    # @tf.function decorator was removed from SimpleNetRNN.call, the exported
    # signature accepts a single positional input, so TFSMLayer can load it.
    rnn_model = SimpleNetRNN(n_neurons=10, output_units=n_steps)
    # Keras 3 ties an optimizer instance to the variables it was first built
    # with, so each model needs its own optimizer instance.
    rnn_model.compile(
        loss="mse", optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), metrics=["mae"]
    )
    rnn_model.fit(
        x_train[:, :, np.newaxis],
        y_train,
        epochs=10_000,
        validation_split=0.2,
        callbacks=callbacks,
    )
    # Export relative to this file, replacing any previous export.
    # TF's file_io fails on non-ASCII paths (e.g. usernames with accents),
    # so export to an ASCII-safe temporary dir first and then move it.
    import shutil
    import tempfile

    export_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "model_tensor")
    if os.path.exists(export_dir):
        shutil.rmtree(export_dir)
    tmp_export = os.path.join(tempfile.gettempdir(), "model_tensor_export")
    if os.path.exists(tmp_export):
        shutil.rmtree(tmp_export)
    # Export with a fully dynamic time dimension: without an explicit
    # input_signature, Keras bakes the shape seen during fit (e.g. 93
    # timesteps) into the SavedModel, and the model then rejects any other
    # window length with a TensorArrayV2Read error.
    rnn_model.export(
        tmp_export,
        input_signature=[tf.TensorSpec([None, None, 1], tf.float32)],
    )
    os.makedirs(os.path.dirname(export_dir), exist_ok=True)
    shutil.move(tmp_export, export_dir)

    # --- Train the SimpleNetGRU variant. ---
    model = SimpleNetGRU(
        filters=64,
        kernel_size=3,
        n_units=64,
        output_units=n_steps,
        dropout_rate=0.2,
        recurrent_dropout_rate=0.0,
        l2_reg=1e-4,
        bidirectional=True,
        num_heads=4,
    )
    model(x_train[:, :, np.newaxis])

    model.compile(
        loss="mse", optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), metrics=["mae"]
    )
    history = model.fit(
        x_train[:, :, np.newaxis],
        y_train,
        epochs=10_000,
        validation_split=0.2,
        callbacks=callbacks,
    )

    # savel model
    model.save("./model_tensor.keras")
    model = tf.keras.models.load_model("model_tensor.keras")

    hist = pd.DataFrame(history.history)
    hist["epoch"] = history.epoch
    hist.tail()

    # plot history
    plt.plot(history.history["loss"], label="Train Error")
    plt.plot(history.history["val_loss"], label="Validation Error")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()
    n_pred = 56
    X = make_predictions(model, x_train[:, :, np.newaxis], n_steps=n_pred)
    print(X.shape)
    X = scaler.scale(X)

    for i in range(5):
        plt.plot(range(len(input_serie[i, :])), input_serie[i, :], "o-", label="real value")
        plt.plot(
            range(len(X[i, :]))[-n_pred:],
            X[i, :][-n_pred:],
            "-r",
            label="prediction",
        )
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.show()
