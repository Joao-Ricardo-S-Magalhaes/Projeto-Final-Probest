"""Análise Exploratória de Dados (EDA) — Seção 3.1 do projeto."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ANALYSIS_VARS, SELECTED_CLIENTS, VAR_LABELS, get_group_color
from src.plotting import configure_matplotlib_style, create_five_var_grid, save_figure

QUANTILE_LEVELS = (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def _compute_stats_for_df(df: pd.DataFrame, vars_list: list[str]) -> pd.DataFrame:
    rows = []
    for var in vars_list:
        arr = df[var].dropna().to_numpy(dtype=np.float64)
        q10, q25, q50, q75, q90, q95, q99 = np.quantile(arr, QUANTILE_LEVELS)
        var_val = float(np.var(arr, ddof=1)) if len(arr) > 1 else 0.0
        rows.append(
            {
                "variable": var,
                "count": int(len(arr)),
                "mean": float(np.mean(arr)),
                "median": float(q50),
                "var": var_val,
                "std": float(np.sqrt(var_val)),
                "min": float(np.min(arr)),
                "q10": float(q10),
                "q25": float(q25),
                "q50": float(q50),
                "q75": float(q75),
                "q90": float(q90),
                "q95": float(q95),
                "q99": float(q99),
                "max": float(np.max(arr)),
            }
        )
    return pd.DataFrame(rows)


def compute_grouped_stats(
    df: pd.DataFrame,
    group_col: str,
    vars_list: list[str] = ANALYSIS_VARS,
) -> pd.DataFrame:
    """Calcula estatísticas descritivas por cliente ou por servidor em passada única."""
    frames = []
    for key, sub in df.groupby(group_col, sort=True):
        stats_df = _compute_stats_for_df(sub, vars_list)
        stats_df.insert(0, group_col, key)
        frames.append(stats_df)
    return pd.concat(frames, ignore_index=True)


def _plot_histograms_selected(
    client_groups: dict[str, pd.DataFrame],
    selected_clients: tuple[str, str],
    out_path: Path,
) -> None:
    fig, axes_flat = create_five_var_grid()
    colors = {c: get_group_color(c, i) for i, c in enumerate(selected_clients)}

    for idx, var in enumerate(ANALYSIS_VARS):
        ax = axes_flat[idx]
        vals_list = [client_groups[c][var].to_numpy() for c in selected_clients]
        bins = np.histogram_bin_edges(np.concatenate(vals_list), bins=30)

        for client, vals in zip(selected_clients, vals_list):
            ax.hist(
                vals,
                bins=bins,
                density=True,
                alpha=0.55,
                color=colors[client],
                edgecolor="white",
                linewidth=0.4,
                label=f"{client} (n={len(vals)})",
            )
        ax.set_title(VAR_LABELS[var])
        ax.set_xlabel(VAR_LABELS[var])
        ax.set_ylabel("Densidade")
        ax.legend()

    fig.suptitle(
        f"EDA: Histogramas Comparativos ({selected_clients[0]} vs {selected_clients[1]})"
    )
    save_figure(fig, out_path)


def _plot_boxplots_selected(
    client_groups: dict[str, pd.DataFrame],
    selected_clients: tuple[str, str],
    out_path: Path,
) -> None:
    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.5))
    colors = [get_group_color(c, i) for i, c in enumerate(selected_clients)]

    for idx, var in enumerate(ANALYSIS_VARS):
        ax = axes[idx]
        data = [client_groups[c][var].to_numpy() for c in selected_clients]
        bp = ax.boxplot(data, tick_labels=list(selected_clients), patch_artist=True)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        ax.set_title(VAR_LABELS[var], fontsize=10)
        ax.grid(axis="x", visible=False)

    fig.suptitle(
        f"EDA: Boxplots por Variável ({selected_clients[0]} vs {selected_clients[1]})"
    )
    save_figure(fig, out_path)


def _plot_boxplots_all_groups(
    df: pd.DataFrame,
    selected_clients: tuple[str, str],
    out_path: Path,
) -> None:
    configure_matplotlib_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    client_groups = dict(tuple(df.groupby("client", sort=True)))
    server_groups = dict(tuple(df.groupby("server", sort=True)))
    clients = list(client_groups.keys())
    servers = list(server_groups.keys())
    sel_colors = {c: get_group_color(c, i) for i, c in enumerate(selected_clients)}

    panels = [
        (axes[0, 0], client_groups, clients, "download_throughput_mbps", "Throughput Download por Cliente (Mbps)"),
        (axes[0, 1], server_groups, servers, "download_throughput_mbps", "Throughput Download por Servidor (Mbps)"),
        (axes[1, 0], client_groups, clients, "rtt_download_sec", "RTT Download por Cliente (s)"),
        (axes[1, 1], server_groups, servers, "rtt_download_sec", "RTT Download por Servidor (s)"),
    ]
    for ax, groups_map, labels, var, title in panels:
        data = [groups_map[g][var].to_numpy() for g in labels]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, lbl in zip(bp["boxes"], labels):
            patch.set_facecolor(sel_colors.get(lbl, "#4c72b0"))
            patch.set_alpha(0.65)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", rotation=40)
        ax.grid(axis="x", visible=False)

    fig.suptitle("EDA: Visão Geral entre Todos os Clientes e Servidores (sem outliers)")
    save_figure(fig, out_path)


def _plot_scatter_selected(
    client_groups: dict[str, pd.DataFrame],
    selected_clients: tuple[str, str],
    out_path: Path,
) -> None:
    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {c: get_group_color(c, i) for i, c in enumerate(selected_clients)}
    pairs = [
        ("rtt_download_sec", "download_throughput_mbps", "RTT Download (s) vs Throughput Download (Mbps)"),
        ("download_throughput_mbps", "upload_throughput_mbps", "Throughput Download vs Upload (Mbps)"),
        ("packet_loss_frac", "download_throughput_mbps", "Fração de Perda vs Throughput Download (Mbps)"),
    ]
    for ax, (x_var, y_var, title) in zip(axes, pairs):
        for client in selected_clients:
            sub = client_groups[client]
            ax.scatter(
                sub[x_var],
                sub[y_var],
                s=18,
                alpha=0.55,
                color=colors[client],
                label=client,
                edgecolors="none",
            )
        ax.set_title(title)
        ax.set_xlabel(VAR_LABELS[x_var])
        ax.set_ylabel(VAR_LABELS[y_var])
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"EDA: Relações Bivariadas ({selected_clients[0]} vs {selected_clients[1]})"
    )
    save_figure(fig, out_path)


def run_eda(
    df: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
    selected_clients: tuple[str, str] = SELECTED_CLIENTS,
    skip_plots: bool = False,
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

    if not skip_plots:
        df_sel = df[df["client"].isin(selected_clients)]
        client_groups = {c: df_sel[df_sel["client"] == c] for c in selected_clients}
        _plot_histograms_selected(
            client_groups, selected_clients, figures_path / "histograms_selected_clients.png"
        )
        _plot_boxplots_selected(
            client_groups, selected_clients, figures_path / "boxplots_selected_clients.png"
        )
        _plot_boxplots_all_groups(
            df, selected_clients, figures_path / "boxplots_all_clients_servers.png"
        )
        _plot_scatter_selected(
            client_groups, selected_clients, figures_path / "scatter_selected_clients.png"
        )

    selected_summary = by_client[by_client["client"].isin(selected_clients)].copy()
    return {
        "selected_clients": list(selected_clients),
        "overall": overall,
        "by_client": by_client,
        "by_server": by_server,
        "selected_summary": selected_summary,
    }
