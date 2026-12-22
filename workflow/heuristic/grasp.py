"""GRASP algorithm implementation for the delivery routing problem."""

import random
from typing import List, Union

import numpy as np
import pandas as pd

# NOTE: numba is intentionally not used here: `centros` needs Python's
# `random`/`list.index` and `clientes` mutates shared state (`asig`/`frec`)
# across days, so neither can be JIT-compiled with `prange`.

# Definir constante como parámetros al inicio
THRESHOLD_1 = 0.7  # Umbral para distancia (70%)
THRESHOLD_2 = 0.9  # Umbral para distancia (90%)
VOLUME_FACTOR = 1.1  # Factor de volumen límite (110%)
CLIENT_LIMIT_FACTOR = 1.1  # Factor de límite de clientes (110%)


# Función para elegir centros de distribución
def centros(
    X: Union[List, np.ndarray],
    evalu: List[List[float]],
    n_days: int,
    threshold_1: float = THRESHOLD_1,
    threshold_2: float = THRESHOLD_2,
) -> List[int]:
    """
    Select distribution centers for the GRASP construction phase.

    This function builds a list of center customer IDs by randomly choosing an initial
    customer with frequency equal to 1, then iteratively selecting subsequent centers
    based on distance thresholds.

    Parameters
    ----------
    - X: list or numpy.ndarray, customers where each element is [Id_Cliente, Frecuencia, Vol_Entrega, lat, lon]
    - evalu: list of lists, distance/cost matrix where evalu[i] contains distances from center i
    - n_days: int, number of delivery days (number of centers to select)
    - threshold_1: float, threshold multiplier used to choose the second center
    - threshold_2: float, threshold multiplier used for subsequent centers

    Returns
    -------
    - list of int: selected center IDs (1-based IDs as stored in X[...][0])
    """
    if n_days < 2:
        raise ValueError("centros requires at least 2 delivery days")
    if n_days > len(X):
        raise ValueError("n_days cannot exceed the number of customers")
    # First center: a customer visited once a week (frecuencia == 1).
    first = [row for row in X if row[1] == 1]
    if not first:
        raise ValueError("no customer with Frecuencia == 1 to use as first center")
    C = [int(random.choice(first)[0])]

    def _pick(dist, threshold):
        # Uniform choice among customers farther than `threshold * mean(dist)`;
        # fall back to the farthest customers if none clears the bar (the old
        # resample-until loop could spin forever when threshold >= 1).
        above = [i for i, d in enumerate(dist) if d > np.mean(dist) * threshold]
        if not above:
            above = list(np.argsort(dist)[::-1][: max(1, len(dist) // 2)])
        return random.choice(above)

    dist = list(evalu[C[0] - 1])
    # The first center itself is distance 0; exclude it from candidates.
    dist[C[0] - 1] = -np.inf
    indx = _pick(dist, threshold_1)
    C.append(int(X[indx][0]))

    for i in range(n_days - 2):
        dist = [d + evalu[C[i + 1] - 1][j] for j, d in enumerate(dist)]
        for c in C:  # never re-select an existing center
            dist[c - 1] = -np.inf
        indx = _pick(dist, threshold_2)
        C.append(int(X[indx][0]))

    return C


# Función para asignar clientes a los centros de distribución
def clientes(
    C: List[int],
    X: Union[List, np.ndarray],
    asig: List[List[int]],
    frec: List[int],
    data: pd.DataFrame,
    evalu: List[List[float]],
    n_days: int,
    c1: float = 10**9,
    volume_limit_factor: float = VOLUME_FACTOR,
    client_limit_factor: float = CLIENT_LIMIT_FACTOR,
) -> None:
    """
    Assign customers to selected centers respecting frequency and capacity limits.

    Parameters
    ----------
    - C: list of int, selected centers IDs (1-based, matching customer IDs in X)
    - X: list or numpy.ndarray, customers where each element is [Id_Cliente, Frecuencia, Vol_Entrega, lat, lon]
    - asig: list of lists, assignment matrix [n_days][len(X)] filled with 1s in-place
    - frec: list of int, mutable remaining delivery frequency per customer index
    - data: pandas.DataFrame, source customer data with Frecuencia and Vol_Entrega columns
    - evalu: list of lists, distance/cost matrix used to select the next customer
    - n_days: int, number of delivery days/centers
    - c1: float, large penalty value used in the selection process
    - volume_limit_factor: float, multiplier applied to the average per-day volume limit
    - client_limit_factor: float, multiplier applied to the average per-day customer limit

    Returns
    -------
    - None: the function updates asig and frec in-place
    """
    ntotal = len(X)
    climit = data.Frecuencia.sum() / n_days
    vmax = data.Frecuencia * data.Vol_Entrega
    vlim = vmax.sum() / n_days

    def _nearest(dist, min_frec):
        """Nearest still-unassigned customer with ``frec >= min_frec``."""
        best, best_d = None, None
        for k in range(ntotal):
            if frec[k] >= min_frec and (best_d is None or dist[k] < best_d):
                best, best_d = k, dist[k]
        return best

    # Sequential on purpose: days share `asig`/`frec`, so `prange` (which
    # would race) must not be used here.
    for i in range(n_days):
        dist = list(evalu[C[i] - 1])
        asig[i][C[i] - 1] = 1
        frec[C[i] - 1] -= 1
        dist[C[i] - 1] = c1
        maxv = X[C[i] - 1][2]
        j = 1

        # First pass: customers still needing several visits (frec > 1).
        while True:
            indx = _nearest(dist, min_frec=2)
            if indx is None:
                break
            dist[indx] = c1
            asig[i][indx] = 1
            frec[indx] -= 1
            maxv += X[indx][2]
            j += 1

        # Second pass: any remaining customer, up to the capacity limits.
        while sum(frec) >= 1:
            indx = _nearest(dist, min_frec=1)
            if indx is None:
                break
            dist[indx] = c1
            asig[i][indx] = 1
            frec[indx] -= 1
            maxv += X[indx][2]
            j += 1
            if maxv >= vlim * volume_limit_factor:
                break
            if j >= climit * client_limit_factor:
                break


def grasp(
    data: pd.DataFrame,
    evalu: List[List[float]],
    n_days: int,
    threshold_1: float = THRESHOLD_1,
    threshold_2: float = THRESHOLD_2,
    volume_limit_factor: float = VOLUME_FACTOR,
    client_limit_factor: float = CLIENT_LIMIT_FACTOR,
) -> List[List[int]]:
    """
    Run the GRASP algorithm and return the per-day customer assignment.

    Parameters
    ----------
    - data: pandas.DataFrame, customer data with Id_Cliente, Frecuencia, Vol_Entrega, lat, lon columns
    - evalu: list of lists, distance/cost matrix between customers
    - n_days: int, number of delivery days
    - threshold_1: float, threshold multiplier used to choose the second center
    - threshold_2: float, threshold multiplier used for subsequent centers
    - volume_limit_factor: float, multiplier applied to the average per-day volume limit
    - client_limit_factor: float, multiplier applied to the average per-day customer limit

    Returns
    -------
    - list of lists: assignment matrix [n_days][n_customers] with 1 for assigned customers
    """
    if n_days < 2:
        raise ValueError("grasp requires at least 2 delivery days")
    if len(evalu) != len(data):
        raise ValueError("evalu must be a square matrix with one row per customer")
    X = data[["Id_Cliente", "Frecuencia", "Vol_Entrega", "lat", "lon"]].to_numpy()
    ntotal = len(X)
    print("ntotal : ", ntotal)
    X = list(X)

    # Bounded retry: the old `while not k` loop spun forever when the
    # capacity limits made a complete assignment impossible.
    for _attempt in range(1000):
        asig = [[0] * ntotal for _ in range(n_days)]
        frec = list(np.array(data.Frecuencia))

        a = centros(X, evalu, n_days, threshold_1, threshold_2)
        clientes(
            a,
            X,
            asig,
            frec,
            data,
            evalu,
            n_days,
            volume_limit_factor=volume_limit_factor,
            client_limit_factor=client_limit_factor,
        )

        # Verificar si todos los clientes han sido asignados
        if all(v == 0 for v in frec):
            return asig

    raise RuntimeError(
        "grasp: no complete assignment found after 1000 attempts; "
        "loosen volume_limit_factor/client_limit_factor"
    )
