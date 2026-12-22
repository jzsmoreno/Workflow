"""Credit card fraud detection with self-organizing maps (SOM).

Created on Tue Jan 12 18:44:38 2021

@author: J. Ivan Avalos
"""

import pickle

import numpy as np
import pandas as pd

# `likelihood`, `minisom` and `sklearn` are heavy/optional dependencies;
# they are imported lazily inside the functions that use them, so importing
# this module (and `workflow.fraud_detection`) stays cheap.


#################### Importamos el data set ####################
def getData():
    """
    Load the credit card applications dataset.

    Returns
    -------
    - dataset: pandas.DataFrame, full dataset
    - features: ndarray, feature matrix (all columns but the last)
    - isFraud: ndarray, fraud labels (last column)
    """
    dataset = pd.read_csv("fraud_detection/data/Credit_Card_Applications.csv")
    # Obtenemos las caracteristicas
    features = dataset.iloc[:, :-1].values
    # Obtenemos las etiquetas
    isFraud = dataset.iloc[:, -1].values
    return dataset, features, isFraud


#################### Preprocesamiento de los datos ####################
def transformData(features):
    """
    Transform features to the [0, 1] range with a MinMax scaler.

    Parameters
    ----------
    - features: ndarray, feature matrix to scale

    Returns
    -------
    - features: ndarray, scaled features in [0, 1]
    - sc: MinMaxScaler, fitted scaler for inverse transformation
    """
    from sklearn.preprocessing import MinMaxScaler

    sc = MinMaxScaler(feature_range=(0, 1))
    # Transformamos los datos en el rango [0,1]
    features = sc.fit_transform(features)
    return features, sc


#################### SOM training ####################
def somTrained(features, x=10, y=10, sigma=0.5, learning_rate=0.01, num_iteration=1000):
    """
    Train a self-organizing map on the given features.

    Parameters
    ----------
    - features: ndarray, training instances
    - x: int, number of SOM neurons per row
    - y: int, number of SOM neurons per column
    - sigma: float, neighborhood radius
    - learning_rate: float, learning rate, controls how fast the radius decreases
    - num_iteration: int, number of training iterations

    Returns
    -------
    - som: MiniSom, trained self-organizing map
    """
    from minisom import MiniSom

    num_features = features.shape[1]
    som = MiniSom(x=x, y=y, input_len=num_features, sigma=sigma, learning_rate=learning_rate)
    som.random_weights_init(features)
    som.train_random(data=features, num_iteration=num_iteration)
    return som


def getFrauds(som, features, dist_int, sc):
    """
    Return the potential frauds found in the SOM mapping.

    Parameters
    ----------
    - som: MiniSom, trained self-organizing map
    - features: ndarray, feature matrix to map
    - dist_int: float, minimum distance to the nearest neuron to consider a fraud
    - sc: MinMaxScaler, scaler used to inverse-transform the results

    Returns
    -------
    - ndarray: potential frauds in the original feature space
    """
    # Obtención los clusters
    mappings = som.win_map(features)

    # Obtengo los indices de los clusters
    distance_map = som.distance_map().round(2)
    n = distance_map.shape[0]
    bestIdx = [[i, j] for i in range(n) for j in range(n) if (distance_map[i, j] >= dist_int)]

    # Collect potential frauds
    fraud_list = []  # List of numpy arrays with the potential frauds
    for x in bestIdx:
        fraud_list.append(mappings[(x[0], x[1])])

    Possiblefrauds = []
    for frauds in fraud_list:
        for fraud in frauds:
            Possiblefrauds.append(fraud)

    fraud_inverse_transformed = sc.inverse_transform(Possiblefrauds)

    return fraud_inverse_transformed


def getMetrics(dataset, fraud_id):
    """
    Compute accuracy, precision, recall and F1-score for the fraud predictions.

    Parameters
    ----------
    - dataset: pandas.DataFrame, dataset with CustomerID and Class columns
    - fraud_id: ndarray, predicted fraud customer ids

    Returns
    -------
    - list of float: [accuracy, precision, recall, f1_score] in percent
    """
    # Variables to keep track of the number of correct and total predictions
    true_positives = 0  # Correctly predicted frauds
    true_negatives = 0  # Correctly predicted non-frauds
    false_positives = 0  # Non-frauds predicted as frauds
    false_negatives = 0  # Frauds predicted as non-frauds
    total_predictions = len(dataset)

    for index, customer_id in enumerate(dataset["CustomerID"]):
        actual_class = dataset["Class"][index]

        # Check if the current customer is a fraud
        is_fraud = customer_id in fraud_id

        # Update confusion matrix counts
        if actual_class == 1 and is_fraud:  # True positive
            true_positives += 1
        elif actual_class == 0 and not is_fraud:  # True negative
            true_negatives += 1
        elif actual_class == 0 and is_fraud:  # False positive
            false_positives += 1
        elif actual_class == 1 and not is_fraud:  # False negative
            false_negatives += 1

    # Calculate accuracy
    accuracy = (true_positives + true_negatives) / total_predictions * 100

    # Calculate precision
    if true_positives + false_positives > 0:
        precision = true_positives / (true_positives + false_positives) * 100
    else:
        precision = 0  # Avoid division by zero

    # Calculate recall
    if true_positives + false_negatives > 0:
        recall = true_positives / (true_positives + false_negatives) * 100
    else:
        recall = 0  # Avoid division by zero

    # Calculate F1-Score
    if precision + recall > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0  # Avoid division by zero

    # Output the metrics
    # print("MinSom accuracy : ", accuracy)
    # print("MinSom precision : ", precision)
    # print("MinSom recall : ", recall)
    # print("MinSom F1-score : ", f1_score)

    return [accuracy, precision, recall, f1_score]


def load_model(filepath):
    """
    Load a trained SOM model from a pickle file.

    Parameters
    ----------
    - filepath: str, path to the pickle file

    Returns
    -------
    - MiniSom: trained self-organizing map
    """
    # Load the trained model from the file
    model = pickle.load(open(filepath, "rb"))
    return model


def model(x, theta, sc=None, dataset=None):
    """
    Evaluate a SOM parameter configuration and return its metrics.

    Parameters
    ----------
    - x: ndarray, feature matrix
    - theta: ndarray, [nx, ny, sigma, learning_rate, num_iterations, dist_int]
    - sc: MinMaxScaler or None, scaler used to inverse-transform the results
    - dataset: pandas.DataFrame or None, dataset used to compute the metrics

    Returns
    -------
    - ndarray: [accuracy, precision, recall, f1_score] of the configuration
    """
    # Apply the MinSom model to the input data
    nx = int(round(theta[0], 0))
    ny = int(round(theta[1], 0))
    sigma = theta[2]
    learning_rate = abs(theta[3])
    num_iterations = int(round(theta[4], 0))
    dist_int = theta[5]
    som = somTrained(x, nx, ny, sigma, learning_rate, num_iterations)
    try:
        fraud_id = getFrauds(som, x, dist_int, sc)
        metrics = getMetrics(dataset, fraud_id)
        return np.array(metrics)
    except Exception:
        return np.array([0.0, 0.0, 0.0, 0.0])


def getBestModel(
    x, model, iterations: int = 100, num_models: int = 10, sc=None, dataset=None, patience: int = 5
) -> MiniSom:
    """
    Search for the best SOM hyperparameters using random walkers.

    Parameters
    ----------
    - x: ndarray, feature matrix
    - model: callable, evaluation function of a SOM configuration
    - iterations: int, maximum number of iterations per walker
    - num_models: int, number of random-walker runs
    - sc: MinMaxScaler or None, scaler used to inverse-transform the results
    - dataset: pandas.DataFrame or None, dataset used to compute the metrics
    - patience: int, consecutive runs without improvement before stopping

    Returns
    -------
    - best_model: MiniSom or None, best trained self-organizing map
    - mean_performance: list of lists, metrics of the evaluated models
    - best_parameters: ndarray, hyperparameters of the best model
    """
    # Initialize the best model and its performance
    best_model = None
    mean_performance = []
    best_metric_f1 = 0
    best_metric_acc = 0
    min_error_so_far = np.inf
    y = np.array([100.0, 100.0, 100.0, 100.0])
    theta = np.array([5.0, 5.0, 0.5, 0.01, 50, 0.75])
    conditions = [
        2.0,
        10.0,
        2.0,
        10.0,
        0.01,
        0.95,
        0.001,
        0.95,
        10.0,
        100.0,
        0.1,
        0.95,
    ]
    from functools import partial

    from likelihood import walkers

    partial_model = partial(model, sc=sc, dataset=dataset)

    # Variable to track the number of consecutive iterations without improvement
    no_improvement_counter = 0

    for i in range(num_models):
        print("model ", i)
        # Initialize the model with random parameters
        par, error = walkers(
            20,
            x,
            y,
            partial_model,
            theta,
            conditions,
            0.05,
            iterations,
            0.25,
            1.0 * 10**-3,
            False,
            None,
        )
        try:
            n = np.where(error == min(error))[0][0]
        except (IndexError, TypeError):
            print(error)
        _parameters = par[n]
        print("min_error_so_far : ", min_error_so_far)
        _model = somTrained(
            x,
            int(round(_parameters[0], 0)),
            int(round(_parameters[1], 0)),
            _parameters[2],
            abs(_parameters[3]),
            int(round(_parameters[4], 0)),
        )
        try:
            fraud_id = getFrauds(som, x, _parameters[5], sc)
            metrics = getMetrics(dataset, fraud_id)

            # Check if the model's performance improves
            if (best_metric_f1 < metrics[-1]) or (best_metric_acc < metrics[0]):
                best_metric_f1 = metrics[-1]
                best_metric_acc = metrics[0]
                min_error_so_far = error[n]
                best_model = _model
                best_parameters = _parameters
                mean_performance.append(metrics)
                print("MinSom accuracy : ", mean_performance[-1][-4])
                print("MinSom precision : ", mean_performance[-1][-3])
                print("MinSom recall : ", mean_performance[-1][-2])
                print("MinSom F1-score : ", mean_performance[-1][-1])

                # Reset the no-improvement counter since we found a better model
                no_improvement_counter = 0
            else:
                # Increment the no-improvement counter
                no_improvement_counter += 1

            # Early stopping: If no improvement for `patience` consecutive iterations, stop
            if no_improvement_counter >= patience:
                print(
                    f"Early stopping after {no_improvement_counter} iterations without improvement."
                )
                break

        except Exception as exc:
            print(f"error in getFrauds: {exc}")
            continue

    return best_model, mean_performance, best_parameters


if __name__ == "__main__":
    # Cargar datos
    dataset, features, isFraud = getData()
    features_transformed, sc = transformData(features)
    # Obtener los clusters
    som = somTrained(features_transformed, 3, 3, 1)
    # Obtener los posibles fraudes
    fraud_id = getFrauds(som, features_transformed, 0.75, sc)
    # Obtener la precisión
    metrics = getMetrics(dataset, fraud_id)
    filepath = "./fraud_detection/som.p"
    with open(filepath, "wb") as outfile:
        pickle.dump(som, outfile)

    som = load_model(filepath)
    print("\nSearching for the best model...")
    best_model, mean_performance, best_parameters = getBestModel(
        features_transformed, model, num_models=30, sc=sc, dataset=dataset
    )
    print("Best model MinSom F1-score : ", mean_performance[-1][-1])
