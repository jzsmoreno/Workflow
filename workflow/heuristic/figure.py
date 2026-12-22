"""Plotly figure for the GRASP delivery assignment."""

from typing import List

import pandas as pd
import plotly.express as px


def plotly_figure_1(data: pd.DataFrame, asig: List[List[int]]) -> "plotly.graph_objects.Figure":
    """Create a Plotly map figure for the GRASP assignment result.


    The function enriches the input DataFrame with the assigned "Reparto" (day index) and
    a human-readable "Día" label, then generates a scatter map.


    Parameters
    ----------
    data : `pandas.DataFrame`
        Customer data. Must contain at least: `lat`, `lon`, `Id_Cliente`, `Vol_Entrega`.
        The function will insert/overwrite columns `Reparto` and `Día`.
    asig : `list`
        Assignment matrix/list where `asig[i][j] == 1` means customer `j` is assigned to day `i`.

    Returns
    -------
    plotly.graph_objects.Figure
        Configured Plotly scatter map figure.
    """

    # Work on a copy and drop stale columns so re-plotting the same frame
    # does not fail with "column already exists".
    data = data.copy()
    data = data.drop(columns=["Reparto", "Día"], errors="ignore")
    data.insert(loc=len(data.columns), column="Reparto", value=0)
    data.insert(loc=len(data.columns), column="Día", value="")
    dia = ["Lunes", "Martes", "Miercoles", "Jueves", "Viernes", "Sabado"]
    for i in range(len(asig)):
        for j in range(len(asig[i])):
            if asig[i][j] == 1:
                data.loc[j:j, ("Reparto")] = i
                data.loc[j:j, ("Día")] = data["Día"][j] + " " + dia[i]

    fig = px.scatter_geo(
        data,
        lat="lat",
        lon="lon",
        hover_name="Id_Cliente",
        hover_data=["Vol_Entrega", "Día"],
        color="Reparto",
        height=300,
    )
    fig.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
    return fig
