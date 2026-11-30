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
    ``models=["StandardRL", "Hybrid"]``. Cell text uses light/dark contrast
    from the underlying rate.
    """
    import numpy as np
    import matplotlib.pyplot as plt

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
        recovery = recovery.loc[names, names]

    # Force a dense float array in index/column order (avoids pandas/imshow quirks).
    matrix = np.asarray(
        recovery.reindex(index=names, columns=names),
        dtype=float,
    )
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"expected square recovery matrix, got shape {matrix.shape}")

    owned = ax is None
    if owned:
        _, ax = plt.subplots(figsize=(7.0, 5.8))

    image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    ticks = range(len(names))
    ax.set_xticks(list(ticks))
    ax.set_yticks(list(ticks))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Recovered model (lowest BIC)")
    ax.set_ylabel("True generating model")
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            rate = float(matrix[i, j])
            color = "white" if rate >= 0.55 else "black"
            ax.text(
                j,
                i,
                f"{rate:.0%}",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    colorbar = ax.figure.colorbar(
        image, ax=ax, fraction=0.046, pad=0.04, label="P(recover)"
    )
    colorbar.ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-0.5, matrix.shape[1] - 0.5)
    ax.set_ylim(matrix.shape[0] - 0.5, -0.5)

    if owned:
        ax.figure.tight_layout()
        plt.show()
    return ax, matrix
