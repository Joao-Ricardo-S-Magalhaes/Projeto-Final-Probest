"""Análise Exploratória de Dados (EDA) — Seção 3.1 do projeto."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ANALYSIS_VARS, CLIENT_COLORS, SELECTED_CLIENTS, VAR_LABELS


def _compute_stats_for_df(df: pd.DataFrame, vars_list: list[str]) -> pd.DataFrame:
    rows = []
    for var in vars_list:
        s = df[var].dropna()
        rows.append(
            {
                "variable": var,
                "count": int(len(s)),
                "mean": float(s.mean()),
                "median": float(s.median()),
                "var": float(s.var(ddof=1)),
                "std": float(s.std(ddof=1)),
                "min": float(s.min()),
                "q10": float(s.quantile(0.10)),
                "q25": float(s.quantile(0.25)),
                "q50": float(s.quantile(0.50)),
                "q75": float(s.quantile(0.75)),
                "q90": float(s.quantile(0.90)),
                "q95": float(s.quantile(0.95)),
                "q99": float(s.quantile(0.99)),
                "max": float(s.max()),
            }
        )
    return pd.DataFrame(rows)


def compute_grouped_stats(
    df: pd.DataFrame,
    group_col: str,
    vars_list: list[str] = ANALYSIS_VARS,
) -> pd.DataFrame:
    """Calcula estatísticas descritivas por cliente ou por servidor."""
    frames = []
    for key in sorted(df[group_col].unique()):
        sub = df[df[group_col] == key]
        stats = _compute_stats_for_df(sub, vars_list)
        stats.insert(0, group_col, key)
        frames.append(stats)
    return pd.concat(frames, ignore_index=True)


def _plot_histograms_selected(df_sel: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.ravel()

    for idx, var in enumerate(ANALYSIS_VARS):
        ax = axes_flat[idx]
        vals_list = [df_sel[df_sel["client"] == c][var].to_numpy() for c in SELECTED_CLIENTS]
        combined = np.concatenate(vals_list)
        bins = np.histogram_bin_edges(combined, bins=30)

        for client, vals in zip(SELECTED_CLIENTS, vals_list):
            ax.hist(
                vals,
                bins=bins,
                density=True,
                alpha=0.55,
                color=CLIENT_COLORS[client],
                edgecolor="white",
                linewidth=0.4,
                label=f"{client} (n={len(vals)})",
            )
        ax.set_title(VAR_LABELS[var], fontsize=11, fontweight="bold")
        ax.set_xlabel(VAR_LABELS[var], fontsize=9)
        ax.set_ylabel("Densidade", fontsize=9)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8)

    axes_flat[5].axis("off")
    fig.suptitle(
        f"EDA: Histogramas Comparativos ({SELECTED_CLIENTS[0]} vs {SELECTED_CLIENTS[1]})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_boxplots_selected(df_sel: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.5))
    for idx, var in enumerate(ANALYSIS_VARS):
        ax = axes[idx]
        data = [df_sel[df_sel["client"] == c][var].to_numpy() for c in SELECTED_CLIENTS]
        bp = ax.boxplot(data, tick_labels=list(SELECTED_CLIENTS), patch_artist=True)
        for patch, client in zip(bp["boxes"], SELECTED_CLIENTS):
            patch.set_facecolor(CLIENT_COLORS[client])
            patch.set_alpha(0.65)
        ax.set_title(VAR_LABELS[var], fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.suptitle(
        f"EDA: Boxplots por Variável ({SELECTED_CLIENTS[0]} vs {SELECTED_CLIENTS[1]})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_boxplots_all_groups(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    clients = sorted(df["client"].unique())
    servers = sorted(df["server"].unique())

    panels = [
        (axes[0, 0], "client", clients, "download_throughput_mbps", "Throughput Download por Cliente (Mbps)"),
        (axes[0, 1], "server", servers, "download_throughput_mbps", "Throughput Download por Servidor (Mbps)"),
        (axes[1, 0], "client", clients, "rtt_download_sec", "RTT Download por Cliente (s)"),
        (axes[1, 1], "server", servers, "rtt_download_sec", "RTT Download por Servidor (s)"),
    ]
    for ax, group_col, labels, var, title in panels:
        data = [df[df[group_col] == g][var].to_numpy() for g in labels]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, lbl in zip(bp["boxes"], labels):
            color = CLIENT_COLORS.get(lbl, "#4c72b0")
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=40)
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle("EDA: Visão Geral entre Todos os Clientes e Servidores (sem outliers)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_scatter_selected(df_sel: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    pairs = [
        ("rtt_download_sec", "download_throughput_mbps", "RTT Download (s) vs Throughput Download (Mbps)"),
        ("download_throughput_mbps", "upload_throughput_mbps", "Throughput Download vs Upload (Mbps)"),
        ("packet_loss_frac", "download_throughput_mbps", "Fração de Perda vs Throughput Download (Mbps)"),
    ]
    for ax, (x_var, y_var, title) in zip(axes, pairs):
        for client in SELECTED_CLIENTS:
            sub = df_sel[df_sel["client"] == client]
            ax.scatter(
                sub[x_var],
                sub[y_var],
                s=18,
                alpha=0.55,
                color=CLIENT_COLORS[client],
                label=client,
                edgecolors="none",
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(VAR_LABELS[x_var], fontsize=9)
        ax.set_ylabel(VAR_LABELS[y_var], fontsize=9)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"EDA: Relações Bivariadas ({SELECTED_CLIENTS[0]} vs {SELECTED_CLIENTS[1]})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    df: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
) -> dict:
    """Executa toda a EDA, salva tabelas CSV e gera os gráficos exploratórios."""
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    overall = _compute_stats_for_df(df, ANALYSIS_VARS)
    by_client = compute_grouped_stats(df, "client", ANALYSIS_VARS)
    by_server = compute_grouped_stats(df, "server", ANALYSIS_VARS)

    overall.to_csv(tables_path / "eda_overall.csv", index=False)
    by_client.to_csv(tables_path / "eda_by_client.csv", index=False)
    by_server.to_csv(tables_path / "eda_by_server.csv", index=False)

    df_sel = df[df["client"].isin(SELECTED_CLIENTS)].copy()
    _plot_histograms_selected(df_sel, figures_path / "histograms_selected_clients.png")
    _plot_boxplots_selected(df_sel, figures_path / "boxplots_selected_clients.png")
    _plot_boxplots_all_groups(df, figures_path / "boxplots_all_clients_servers.png")
    _plot_scatter_selected(df_sel, figures_path / "scatter_selected_clients.png")

    selected_summary = by_client[by_client["client"].isin(SELECTED_CLIENTS)].copy()
    return {
        "selected_clients": list(SELECTED_CLIENTS),
        "overall": overall,
        "by_client": by_client,
        "by_server": by_server,
        "selected_summary": selected_summary,
    }
