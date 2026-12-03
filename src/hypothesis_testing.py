"""Testes de Razão de Verossimilhança (LRT) — Seção 6 (Segunda Parte do Projeto)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import ALPHA_SIGNIFICANCE, CLIENT_COLORS, SELECTED_CLIENTS, VAR_LABELS
from src.mle import fit_gamma_mle


def lrt_gamma_rate(
    y_a: np.ndarray,
    y_b: np.ndarray,
    var_name: str,
    alpha: float = ALPHA_SIGNIFICANCE,
) -> dict:
    """LRT Gama-Gama para igualdade de taxas (H0: beta_A = beta_B) com shape k fixo via MLE."""
    n_a, n_b = len(y_a), len(y_b)
    y_pool = np.concatenate([y_a, y_b])
    k = fit_gamma_mle(y_pool)["param1_value"]

    mean_a = float(np.mean(y_a))
    mean_b = float(np.mean(y_b))
    mean_pool = float(np.mean(y_pool))

    beta_hat_pool = k / mean_pool
    beta_hat_a = k / mean_a
    beta_hat_b = k / mean_b

    # Fórmula fechada da Seção 6.1
    w_obs = float(
        2.0 * k * (n_a * np.log(mean_pool / mean_a) + n_b * np.log(mean_pool / mean_b))
    )

    # Verificação direta via -2 * (l_0 - l_1)
    loglik_h0 = float(np.sum(stats.gamma.logpdf(y_pool, a=k, scale=1.0 / beta_hat_pool)))
    loglik_h1 = float(
        np.sum(stats.gamma.logpdf(y_a, a=k, scale=1.0 / beta_hat_a))
        + np.sum(stats.gamma.logpdf(y_b, a=k, scale=1.0 / beta_hat_b))
    )
    w_direct = -2.0 * (loglik_h0 - loglik_h1)
    assert np.isclose(w_obs, w_direct, rtol=1e-6, atol=1e-6), (
        f"Divergência LRT Gama ({var_name}): W_obs={w_obs}, W_direct={w_direct}"
    )

    crit = float(stats.chi2.ppf(1.0 - alpha, df=1))
    pval = float(stats.chi2.sf(w_obs, df=1))
    reject = bool(w_obs > crit)

    return {
        "variable": var_name,
        "test_model": "Gamma-Gamma LRT (H0: beta_A = beta_B)",
        "client_A": SELECTED_CLIENTS[0],
        "client_B": SELECTED_CLIENTS[1],
        "n_A": int(n_a),
        "n_B": int(n_b),
        "mean_A": mean_a,
        "mean_B": mean_b,
        "mean_pooled": mean_pool,
        "nuisance_param_name": "k_MLE_pooled",
        "nuisance_param_value": float(k),
        "param_H0_hat": float(beta_hat_pool),
        "param_A_hat": float(beta_hat_a),
        "param_B_hat": float(beta_hat_b),
        "loglik_H0": loglik_h0,
        "loglik_H1": loglik_h1,
        "W_obs": w_obs,
        "W_direct_check": float(w_direct),
        "alpha": float(alpha),
        "chi2_critical": crit,
        "p_value": pval,
        "reject_H0": reject,
        "decision": "Rejeita H0" if reject else "Nao rejeita H0",
    }


def lrt_normal_mean(
    y_a: np.ndarray,
    y_b: np.ndarray,
    var_name: str,
    alpha: float = ALPHA_SIGNIFICANCE,
) -> dict:
    """LRT Normal-Normal para igualdade de médias (H0: mu_A = mu_B) com sigma^2 MLE conjunta."""
    n_a, n_b = len(y_a), len(y_b)
    y_pool = np.concatenate([y_a, y_b])
    sigma2 = float(np.var(y_pool, ddof=0))
    sigma = float(np.sqrt(sigma2))

    mean_a = float(np.mean(y_a))
    mean_b = float(np.mean(y_b))
    mean_pool = float(np.mean(y_pool))

    # Fórmula fechada da Seção 6.2
    w_obs = float((1.0 / sigma2) * ((n_a * n_b) / (n_a + n_b)) * ((mean_a - mean_b) ** 2))

    # Verificação direta via -2 * (l_0 - l_1)
    loglik_h0 = float(np.sum(stats.norm.logpdf(y_pool, loc=mean_pool, scale=sigma)))
    loglik_h1 = float(
        np.sum(stats.norm.logpdf(y_a, loc=mean_a, scale=sigma))
        + np.sum(stats.norm.logpdf(y_b, loc=mean_b, scale=sigma))
    )
    w_direct = -2.0 * (loglik_h0 - loglik_h1)
    assert np.isclose(w_obs, w_direct, rtol=1e-6, atol=1e-6), (
        f"Divergência LRT Normal ({var_name}): W_obs={w_obs}, W_direct={w_direct}"
    )

    crit = float(stats.chi2.ppf(1.0 - alpha, df=1))
    pval = float(stats.chi2.sf(w_obs, df=1))
    reject = bool(w_obs > crit)

    return {
        "variable": var_name,
        "test_model": "Normal-Normal LRT (H0: mu_A = mu_B)",
        "client_A": SELECTED_CLIENTS[0],
        "client_B": SELECTED_CLIENTS[1],
        "n_A": int(n_a),
        "n_B": int(n_b),
        "mean_A": mean_a,
        "mean_B": mean_b,
        "mean_pooled": mean_pool,
        "nuisance_param_name": "sigma2_MLE_pooled",
        "nuisance_param_value": sigma2,
        "param_H0_hat": mean_pool,
        "param_A_hat": mean_a,
        "param_B_hat": mean_b,
        "loglik_H0": loglik_h0,
        "loglik_H1": loglik_h1,
        "W_obs": w_obs,
        "W_direct_check": float(w_direct),
        "alpha": float(alpha),
        "chi2_critical": crit,
        "p_value": pval,
        "reject_H0": reject,
        "decision": "Rejeita H0" if reject else "Nao rejeita H0",
    }


def _plot_lrt_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    results: list[dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes.ravel()
    client_a, client_b = SELECTED_CLIENTS

    for ax, res in zip(axes_flat, results):
        var = res["variable"]
        va = df_a[var].to_numpy()
        vb = df_b[var].to_numpy()
        bins = np.histogram_bin_edges(np.concatenate([va, vb]), bins=30)

        ax.hist(
            va,
            bins=bins,
            density=True,
            alpha=0.55,
            color=CLIENT_COLORS[client_a],
            edgecolor="white",
            label=f"{client_a} (média={res['mean_A']:.4g})",
        )
        ax.hist(
            vb,
            bins=bins,
            density=True,
            alpha=0.55,
            color=CLIENT_COLORS[client_b],
            edgecolor="white",
            label=f"{client_b} (média={res['mean_B']:.4g})",
        )
        ax.axvline(res["mean_A"], color=CLIENT_COLORS[client_a], ls="--", lw=1.8)
        ax.axvline(res["mean_B"], color=CLIENT_COLORS[client_b], ls="--", lw=1.8)
        ax.axvline(res["mean_pooled"], color="black", ls=":", lw=1.5, label=f"Média conj.={res['mean_pooled']:.4g}")

        ax.set_title(
            f"{VAR_LABELS[var]}\nW_obs = {res['W_obs']:.2f} | χ²_crit = {res['chi2_critical']:.4f} | p = {res['p_value']:.2e} ({res['decision']})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel(VAR_LABELS[var], fontsize=9)
        ax.set_ylabel("Densidade", fontsize=9)
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8)

    fig.suptitle(
        f"Testes de Razão de Verossimilhança (LRT, α={ALPHA_SIGNIFICANCE}): {client_a} vs {client_b}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_lrt(
    df: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
    alpha: float = ALPHA_SIGNIFICANCE,
) -> dict:
    """Executa os LRTs Gama-Gama (throughput) e Normal-Normal (RTT) entre os dois clientes."""
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    client_a, client_b = SELECTED_CLIENTS
    df_a = df[df["client"] == client_a]
    df_b = df[df["client"] == client_b]

    results = [
        lrt_gamma_rate(
            df_a["download_throughput_mbps"].to_numpy(),
            df_b["download_throughput_mbps"].to_numpy(),
            "download_throughput_mbps",
            alpha=alpha,
        ),
        lrt_gamma_rate(
            df_a["upload_throughput_mbps"].to_numpy(),
            df_b["upload_throughput_mbps"].to_numpy(),
            "upload_throughput_mbps",
            alpha=alpha,
        ),
        lrt_normal_mean(
            df_a["rtt_download_sec"].to_numpy(),
            df_b["rtt_download_sec"].to_numpy(),
            "rtt_download_sec",
            alpha=alpha,
        ),
        lrt_normal_mean(
            df_a["rtt_upload_sec"].to_numpy(),
            df_b["rtt_upload_sec"].to_numpy(),
            "rtt_upload_sec",
            alpha=alpha,
        ),
    ]

    lrt_df = pd.DataFrame(results)
    lrt_df.to_csv(tables_path / "lrt_results.csv", index=False)
    _plot_lrt_comparison(df_a, df_b, results, figures_path / "lrt_comparison.png")

    return {"table": lrt_df, "results": results}
