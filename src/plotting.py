"""Utilitários compartilhados de visualização Matplotlib."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def configure_matplotlib_style() -> None:
    """Define estilo visual consistente em todas as figuras geradas."""
    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "legend.fontsize": 8.0,
            "figure.titlesize": 13.0,
            "figure.titleweight": "bold",
        }
    )


def create_five_var_grid(
    figsize: tuple[float, float] = (15.0, 9.0),
) -> tuple[Any, list[Any]]:
    """Cria uma grade 2x3 para as 5 variáveis e oculta o 6º painel vazio."""
    configure_matplotlib_style()
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes_flat = list(axes.ravel())
    axes_flat[5].axis("off")
    return fig, axes_flat


def save_figure(fig: Any, out_path: str | Path, dpi: int = 150) -> None:
    """Aplica layout, salva o gráfico e fecha a figura para liberar memória."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
