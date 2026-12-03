"""Estimação por Máxima Verossimilhança (MLE) e diagnóstico de ajuste — Seção 3.2."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import ANALYSIS_VARS, CLIENT_COLORS, LOSS_FIXED_PACKETS, SELECTED_CLIENTS, VAR_LABELS


def fit_gamma_mle(x: np.ndarray) -> dict:
    """Ajusta Gamma(shape=k, rate=beta) por MLE com loc=0."""
    k_hat, _, scale_hat = stats.gamma.fit(x, floc=0)
    beta_hat = 1.0 / scale_hat
    loglik = float(np.sum(stats.gamma.logpdf(x, a=k_hat, scale=scale_hat)))
    ks_res = stats.kstest(x, stats.gamma(a=k_hat, scale=scale_hat).cdf)
    return {
        "model": "Gamma(k, beta)",
        "param1_name": "k_shape",
        "param1_value": float(k_hat),
        "param2_name": "beta_rate_mbps",
        "param2_value": float(beta_hat),
        "scale_hat": float(scale_hat),
        "beta_rate_bps": float(beta_hat / 1e6),
        "log_likelihood": loglik,
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
    }


def fit_normal_mle(x: np.ndarray) -> dict:
    """Ajusta Normal(mu, sigma^2) por MLE exata."""
    mu_hat = float(np.mean(x))
    sigma2_hat = float(np.var(x, ddof=0))
    sigma_hat = float(np.sqrt(sigma2_hat))
    loglik = float(np.sum(stats.norm.logpdf(x, loc=mu_hat, scale=sigma_hat)))
    ks_res = stats.kstest(x, stats.norm(loc=mu_hat, scale=sigma_hat).cdf)
    return {
        "model": "Normal(mu, sigma^2)",
        "param1_name": "mu",
        "param1_value": mu_hat,
        "param2_name": "sigma2",
        "param2_value": sigma2_hat,
        "sigma_hat": sigma_hat,
        "beta_rate_bps": np.nan,
        "log_likelihood": loglik,
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
    }


def fit_binomial_mle(frac: np.ndarray, n_packets: int = LOSS_FIXED_PACKETS) -> dict:
    """Ajusta Binomial(n_t, p) convertendo fração de perda em contagem de pacotes."""
    x_counts = np.rint(n_packets * frac).astype(int)
    p_hat = float(np.sum(x_counts) / (len(x_counts) * n_packets))
    loglik = float(np.sum(stats.binom.logpmf(x_counts, n=n_packets, p=p_hat)))
    ks_res = stats.kstest(x_counts, stats.binom(n=n_packets, p=p_hat).cdf)
    return {
        "model": f"Binomial(n_t={n_packets}, p)",
        "param1_name": "p",
        "param1_value": p_hat,
        "param2_name": "n_t",
        "param2_value": float(n_packets),
        "x_counts": x_counts,
        "beta_rate_bps": np.nan,
        "log_likelihood": loglik,
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
    }


def fit_variable_mle(values: np.ndarray, var_name: str) -> dict:
    """Despacha o ajuste MLE de acordo com a variável de rede."""
    if var_name in ("download_throughput_mbps", "upload_throughput_mbps"):
        return fit_gamma_mle(values)
    if var_name in ("rtt_download_sec", "rtt_upload_sec"):
        return fit_normal_mle(values)
    if var_name == "packet_loss_frac":
        return fit_binomial_mle(values, n_packets=LOSS_FIXED_PACKETS)
    raise ValueError(f"Variável desconhecida para MLE: {var_name}")


def _plot_mle_fit_for_client(
    df_client: pd.DataFrame,
    client: str,
    fits: dict[str, dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.ravel()
    color = CLIENT_COLORS.get(client, "#1f77b4")

    for idx, var in enumerate(ANALYSIS_VARS):
        ax = axes_flat[idx]
        fit = fits[var]
        raw = df_client[var].to_numpy()

        if var in ("download_throughput_mbps", "upload_throughput_mbps"):
            ax.hist(raw, bins=28, density=True, alpha=0.55, color=color, edgecolor="white", label="Dados reais")
            grid = np.linspace(max(1e-6, raw.min() * 0.9), raw.max() * 1.05, 400)
            pdf = stats.gamma.pdf(grid, a=fit["param1_value"], scale=fit["scale_hat"])
            ax.plot(grid, pdf, "k-", lw=2.0, label=f"Gamma MLE (k={fit['param1_value']:.2f}, β={fit['param2_value']:.4f})")
            ax.set_ylabel("Densidade", fontsize=9)
        elif var in ("rtt_download_sec", "rtt_upload_sec"):
            ax.hist(raw, bins=28, density=True, alpha=0.55, color=color, edgecolor="white", label="Dados reais")
            grid = np.linspace(raw.min() - 0.1 * raw.std(), raw.max() + 0.1 * raw.std(), 400)
            pdf = stats.norm.pdf(grid, loc=fit["param1_value"], scale=fit["sigma_hat"])
            ax.plot(grid, pdf, "k-", lw=2.0, label=f"Normal MLE (μ={fit['param1_value']:.4f}, σ={fit['sigma_hat']:.4f})")
            ax.set_ylabel("Densidade", fontsize=9)
        else:
            x_counts = fit["x_counts"]
            max_k = int(max(x_counts.max(), LOSS_FIXED_PACKETS * fit["param1_value"] + 15))
            bins = np.arange(-0.5, max_k + 1.5, 1.0)
            ax.hist(x_counts, bins=bins, density=True, alpha=0.55, color=color, edgecolor="white", label="Contagens X_t")
            ks = np.arange(0, max_k + 1)
            pmf = stats.binom.pmf(ks, n=LOSS_FIXED_PACKETS, p=fit["param1_value"])
            ax.plot(ks, pmf, "ko-", ms=3, lw=1.4, label=f"Binomial MLE (p={fit['param1_value']:.5f})")
            ax.set_xlabel("Pacotes perdidos X_t (em n_t=1000)", fontsize=9)
            ax.set_ylabel("Massa / Frequência relativa", fontsize=9)

        if var != "packet_loss_frac":
            ax.set_xlabel(VAR_LABELS[var], fontsize=9)
        ax.set_title(f"{VAR_LABELS[var]}", fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8)

    axes_flat[5].axis("off")
    fig.suptitle(f"MLE: Ajuste Paramétrico vs Dados Reais — {client}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_mle_qq_for_client(
    df_client: pd.DataFrame,
    client: str,
    fits: dict[str, dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.ravel()
    color = CLIENT_COLORS.get(client, "#1f77b4")

    for idx, var in enumerate(ANALYSIS_VARS):
        ax = axes_flat[idx]
        fit = fits[var]

        if var == "packet_loss_frac":
            empirical = np.sort(fit["x_counts"])
            probs = (np.arange(1, len(empirical) + 1) - 0.5) / len(empirical)
            theoretical = stats.binom.ppf(probs, n=LOSS_FIXED_PACKETS, p=fit["param1_value"])
            unit_note = "Contagem X_t"
        else:
            empirical = np.sort(df_client[var].to_numpy())
            probs = (np.arange(1, len(empirical) + 1) - 0.5) / len(empirical)
            if var in ("download_throughput_mbps", "upload_throughput_mbps"):
                theoretical = stats.gamma.ppf(probs, a=fit["param1_value"], scale=fit["scale_hat"])
            else:
                theoretical = stats.norm.ppf(probs, loc=fit["param1_value"], scale=fit["sigma_hat"])
            unit_note = VAR_LABELS[var]

        lo = float(min(theoretical.min(), empirical.min()))
        hi = float(max(theoretical.max(), empirical.max()))
        ax.scatter(theoretical, empirical, s=14, alpha=0.65, color=color, edgecolors="none")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.4, label="Linha y = x")
        ax.set_title(f"QQ-Plot: {VAR_LABELS[var]}", fontsize=10, fontweight="bold")
        ax.set_xlabel(f"Quantis Teóricos ({fit['model']})", fontsize=8.5)
        ax.set_ylabel(f"Quantis Empíricos ({unit_note})", fontsize=8.5)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8)

    axes_flat[5].axis("off")
    fig.suptitle(f"MLE: QQ-Plots Diagnósticos — {client}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_mle(
    df: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
) -> dict:
    """Executa o ajuste MLE completo para os clientes selecionados."""
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    records = []
    fitted_by_client: dict[str, dict[str, dict]] = {}

    for client in SELECTED_CLIENTS:
        df_c = df[df["client"] == client].copy()
        fitted_by_client[client] = {}
        for var in ANALYSIS_VARS:
            vals = df_c[var].to_numpy()
            fit = fit_variable_mle(vals, var)
            fitted_by_client[client][var] = fit
            records.append(
                {
                    "client": client,
                    "n": int(len(vals)),
                    "variable": var,
                    "model": fit["model"],
                    "param1_name": fit["param1_name"],
                    "param1_value": fit["param1_value"],
                    "param2_name": fit["param2_name"],
                    "param2_value": fit["param2_value"],
                    "beta_rate_bps": fit["beta_rate_bps"],
                    "log_likelihood": fit["log_likelihood"],
                    "ks_stat": fit["ks_stat"],
                    "ks_pvalue": fit["ks_pvalue"],
                }
            )

        _plot_mle_fit_for_client(
            df_c, client, fitted_by_client[client], figures_path / f"mle_fit_{client}.png"
        )
        _plot_mle_qq_for_client(
            df_c, client, fitted_by_client[client], figures_path / f"mle_qq_{client}.png"
        )

    mle_df = pd.DataFrame(records)
    mle_df.to_csv(tables_path / "mle_estimates.csv", index=False)
    return {"table": mle_df, "fits": fitted_by_client}
