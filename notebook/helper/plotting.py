"""Plotting helpers for model-recovery matrices."""

from __future__ import annotations

from collections.abc import Sequence


def plot_model_recovery(
    recovery,
    ax=None,
    *,
    models: Sequence[str] | None = None,
    title: str = "Model recovery rate",
):
    """Plot a recovery confusion matrix from ``model_recovery``.

    Rows are true generating models; columns are BIC-winning recovered models.
    Pass ``models`` to plot a subset, for example
    ``models=["StandardRL", "Hybrid"]``.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    if recovery is None or getattr(recovery, "empty", False):
        raise ValueError("recovery matrix is empty")

    if models is None:
        names = [str(name) for name in recovery.index]
    else:
        names = [str(name) for name in models]
        if not names:
            raise ValueError("models must contain at least one name")
        missing = [
            name
            for name in names
            if name not in recovery.index or name not in recovery.columns
        ]
        if missing:
            raise KeyError(
                f"model(s) {missing} not in recovery matrix; "
                f"available={list(recovery.index)}"
            )

    matrix = np.asarray(
        recovery.reindex(index=names, columns=names),
        dtype=float,
    )
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"expected square recovery matrix, got shape {matrix.shape}")

    owned = ax is None
    if owned:
        _, ax = plt.subplots(figsize=(7.0, 5.8))

    sns.heatmap(
        matrix,
        ax=ax,
        annot=True,
        fmt=".0%",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        square=True,
        xticklabels=names,
        yticklabels=names,
        cbar_kws={"label": "P(recover)"},
    )
    ax.set_xlabel("Recovered model (lowest BIC)")
    ax.set_ylabel("True generating model")
    ax.set_title(title)
    ax.set_xticklabels(names, rotation=35, ha="right")

    if owned:
        ax.figure.tight_layout()
        plt.show()
    return ax, matrix
