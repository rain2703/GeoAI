"""Correct PDP + ICE plot generation.

The reviewer comment "chỉ có hai đường thẳng" usually means the old code plotted only the
average PDP curve (or only 2 points/segments), instead of showing the full set of ICE curves
plus the average PDP line.

This script fixes that by computing:
  1) ICE curves for each sample across a feature grid
  2) the average PDP curve across all samples
  3) a standard 2-panel display for X1 and X2
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence


def build_example_model() -> tuple[pd.DataFrame, RandomForestRegressor]:
    X, y = make_regression(
        n_samples=500,
        n_features=6,
        n_informative=3,
        noise=2.5,
        random_state=7,
    )
    df = pd.DataFrame(X, columns=[f"X{i}" for i in range(1, 7)])
    df["Y"] = y

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=7,
        min_samples_leaf=3,
    )
    model.fit(df[[f"X{i}" for i in range(1, 7)]], df["Y"])
    return df, model


def plot_pdp_ice(model: RandomForestRegressor, X: pd.DataFrame) -> None:
    features = ["X1", "X2"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.suptitle(
        "Fig. 8. Partial Dependence Plots (PDP) and Individual Conditional Expectation (ICE)\n"
        "for input variables derived from the DNN model",
        fontsize=18,
        y=1.03,
    )

    for ax, feature in zip(axes, features):
        pdp = partial_dependence(
            model,
            X,
            features=[feature],
            kind="average",
            grid_resolution=50,
        )
        ice = partial_dependence(
            model,
            X,
            features=[feature],
            kind="individual",
            grid_resolution=50,
        )

        grid = np.asarray(pdp["grid_values"][0], dtype=float)
        ice_values = np.asarray(ice["individual"][0], dtype=float)
        average = np.asarray(pdp["average"][0], dtype=float)

        # Plot every ICE curve in light gray. Then overlay the PDP mean line in blue.
        for row in ice_values:
            ax.plot(grid, row, color="#d9d9d9", linewidth=0.8, alpha=0.75)
        ax.plot(grid, average, color="#1f77b4", linewidth=2.5, label="PDP")

        ax.set_title(f"PDP + ICE: {feature}")
        ax.set_xlabel(feature)
        ax.set_ylabel("Prediction")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig("pdp_ice_fix.png", dpi=300, bbox_inches="tight")
    backend = plt.get_backend().lower()
    if "agg" not in backend:
        plt.show()


if __name__ == "__main__":
    X_df, model = build_example_model()
    plot_pdp_ice(model, X_df[[f"X{i}" for i in range(1, 7)]])
