"""Testes de Razão de Verossimilhança (LRT) — Seção 6 (Segunda Parte do Projeto)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import ALPHA_SIGNIFICANCE, SELECTED_CLIENTS, VAR_LABELS, get_group_color
from src.mle import fit_gamma_mle
from src.models import LRTResult
from src.plotting import configure_matplotlib_style, save_figure


def lrt_gamma_rate(
    y_a: np.ndarray,
    y_b: np.ndarray,
    var_name: str,
    alpha: float = ALPHA_SIGNIFICANCE,
    label_a: str = SELECTED_CLIENTS[0],
    label_b: str = SELECTED_CLIENTS[1],
) -> LRTResult:
    """LRT Gama-Gama para igualdade de taxas (H0: beta_A = beta_B) com shape k fixo via MLE."""
    y_a_arr = np.asarray(y_a, dtype=np.float64)
    y_b_arr = np.asarray(y_b, dtype=np.float64)
    n_a, n_b = len(y_a_arr), len(y_b_arr)
    y_pool = np.concatenate([y_a_arr, y_b_arr])
    k = fit_gamma_mle(y_pool).param1_value

    mean_a = float(np.mean(y_a_arr))
    mean_b = float(np.mean(y_b_arr))
    mean_pool = float(np.mean(y_pool))
    if mean_a <= 0.0 or mean_b <= 0.0 or mean_pool <= 0.0:
        raise ValueError(f"Médias devem ser positivas no LRT Gama ({var_name}).")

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
        np.sum(stats.gamma.logpdf(y_a_arr, a=k, scale=1.0 / beta_hat_a))
        + np.sum(stats.gamma.logpdf(y_b_arr, a=k, scale=1.0 / beta_hat_b))
    )
    w_direct = -2.0 * (loglik_h0 - loglik_h1)
    if not np.isclose(w_obs, w_direct, rtol=1e-6, atol=1e-6):
        raise ValueError(
            f"Divergência LRT Gama ({var_name}): W_obs={w_obs}, W_direct={w_direct}"
        )

    crit = float(stats.chi2.ppf(1.0 - alpha, df=1))
    pval = float(stats.chi2.sf(w_obs, df=1))
    reject = bool(w_obs > crit)

    return LRTResult(
        variable=var_name,
        test_model="Gamma-Gamma LRT (H0: beta_A = beta_B)",
        client_A=label_a,
        client_B=label_b,
        n_A=int(n_a),
        n_B=int(n_b),
        mean_A=mean_a,
        mean_B=mean_b,
        mean_pooled=mean_pool,
        nuisance_param_name="k_MLE_pooled",
        nuisance_param_value=float(k),
        param_H0_hat=float(beta_hat_pool),
        param_A_hat=float(beta_hat_a),
        param_B_hat=float(beta_hat_b),
        loglik_H0=loglik_h0,
        loglik_H1=loglik_h1,
        W_obs=w_obs,
        W_direct_check=float(w_direct),
        alpha=float(alpha),
        chi2_critical=crit,
        p_value=pval,
        reject_H0=reject,
        decision="Rejeita H0" if reject else "Nao rejeita H0",
    )


def lrt_normal_mean(
    y_a: np.ndarray,
    y_b: np.ndarray,
    var_name: str,
    alpha: float = ALPHA_SIGNIFICANCE,
    label_a: str = SELECTED_CLIENTS[0],
    label_b: str = SELECTED_CLIENTS[1],
) -> LRTResult:
    """LRT Normal-Normal para igualdade de médias (H0: mu_A = mu_B) com sigma^2 MLE conjunta."""
    y_a_arr = np.asarray(y_a, dtype=np.float64)
    y_b_arr = np.asarray(y_b, dtype=np.float64)
    n_a, n_b = len(y_a_arr), len(y_b_arr)
    y_pool = np.concatenate([y_a_arr, y_b_arr])
    sigma2 = float(np.var(y_pool, ddof=0))
    if sigma2 <= 0.0:
        raise ValueError(f"Variância conjunta nula no LRT Normal ({var_name}).")
    sigma = float(np.sqrt(sigma2))

    mean_a = float(np.mean(y_a_arr))
    mean_b = float(np.mean(y_b_arr))
    mean_pool = float(np.mean(y_pool))

    # Fórmula fechada da Seção 6.2
    w_obs = float((1.0 / sigma2) * ((n_a * n_b) / (n_a + n_b)) * ((mean_a - mean_b) ** 2))

    # Verificação direta via -2 * (l_0 - l_1)
    loglik_h0 = float(np.sum(stats.norm.logpdf(y_pool, loc=mean_pool, scale=sigma)))
    loglik_h1 = float(
        np.sum(stats.norm.logpdf(y_a_arr, loc=mean_a, scale=sigma))
        + np.sum(stats.norm.logpdf(y_b_arr, loc=mean_b, scale=sigma))
    )
    w_direct = -2.0 * (loglik_h0 - loglik_h1)
    if not np.isclose(w_obs, w_direct, rtol=1e-6, atol=1e-6):
        raise ValueError(
            f"Divergência LRT Normal ({var_name}): W_obs={w_obs}, W_direct={w_direct}"
        )

    crit = float(stats.chi2.ppf(1.0 - alpha, df=1))
    pval = float(stats.chi2.sf(w_obs, df=1))
    reject = bool(w_obs > crit)

    return LRTResult(
        variable=var_name,
        test_model="Normal-Normal LRT (H0: mu_A = mu_B)",
        client_A=label_a,
        client_B=label_b,
        n_A=int(n_a),
        n_B=int(n_b),
        mean_A=mean_a,
        mean_B=mean_b,
        mean_pooled=mean_pool,
        nuisance_param_name="sigma2_MLE_pooled",
        nuisance_param_value=sigma2,
        param_H0_hat=mean_pool,
        param_A_hat=mean_a,
        param_B_hat=mean_b,
        loglik_H0=loglik_h0,
        loglik_H1=loglik_h1,
        W_obs=w_obs,
        W_direct_check=float(w_direct),
        alpha=float(alpha),
        chi2_critical=crit,
        p_value=pval,
        reject_H0=reject,
        decision="Rejeita H0" if reject else "Nao rejeita H0",
    )


def _plot_lrt_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    results: list[LRTResult],
    label_a: str,
    label_b: str,
    alpha: float,
    out_path: Path,
) -> None:
    configure_matplotlib_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes.ravel()
    color_a = get_group_color(label_a, 0)
    color_b = get_group_color(label_b, 1)

    for ax, res in zip(axes_flat, results):
        var = res.variable
        va = df_a[var].to_numpy()
        vb = df_b[var].to_numpy()
        bins = np.histogram_bin_edges(np.concatenate([va, vb]), bins=30)

        ax.hist(
            va,
            bins=bins,
            density=True,
            alpha=0.55,
            color=color_a,
            edgecolor="white",
            label=f"{label_a} (média={res.mean_A:.4g})",
        )
        ax.hist(
            vb,
            bins=bins,
            density=True,
            alpha=0.55,
            color=color_b,
            edgecolor="white",
            label=f"{label_b} (média={res.mean_B:.4g})",
        )
        ax.axvline(res.mean_A, color=color_a, ls="--", lw=1.8)
        ax.axvline(res.mean_B, color=color_b, ls="--", lw=1.8)
        ax.axvline(res.mean_pooled, color="black", ls=":", lw=1.5, label=f"Média conj.={res.mean_pooled:.4g}")

        ax.set_title(
            f"{VAR_LABELS[var]}\nW_obs = {res.W_obs:.2f} | χ²_crit = {res.chi2_critical:.4f} | p = {res.p_value:.2e} ({res.decision})",
            fontsize=9.5,
        )
        ax.set_xlabel(VAR_LABELS[var])
        ax.set_ylabel("Densidade")
        ax.legend()

    fig.suptitle(
        f"Testes de Razão de Verossimilhança (LRT, α={alpha}): {label_a} vs {label_b}"
    )
    save_figure(fig, out_path)


def run_lrt(
    df: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
    alpha: float = ALPHA_SIGNIFICANCE,
    selected_groups: tuple[str, str] = SELECTED_CLIENTS,
    group_col: str = "client",
    skip_plots: bool = False,
) -> dict:
    """Executa os LRTs Gama-Gama (throughput) e Normal-Normal (RTT) entre dois grupos."""
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    label_a, label_b = selected_groups
    df_a = df[df[group_col] == label_a]
    df_b = df[df[group_col] == label_b]

    results = [
        lrt_gamma_rate(
            df_a["download_throughput_mbps"].to_numpy(),
            df_b["download_throughput_mbps"].to_numpy(),
            "download_throughput_mbps",
            alpha=alpha,
            label_a=label_a,
            label_b=label_b,
        ),
        lrt_gamma_rate(
            df_a["upload_throughput_mbps"].to_numpy(),
            df_b["upload_throughput_mbps"].to_numpy(),
            "upload_throughput_mbps",
            alpha=alpha,
            label_a=label_a,
            label_b=label_b,
        ),
        lrt_normal_mean(
            df_a["rtt_download_sec"].to_numpy(),
            df_b["rtt_download_sec"].to_numpy(),
            "rtt_download_sec",
            alpha=alpha,
            label_a=label_a,
            label_b=label_b,
        ),
        lrt_normal_mean(
            df_a["rtt_upload_sec"].to_numpy(),
            df_b["rtt_upload_sec"].to_numpy(),
            "rtt_upload_sec",
            alpha=alpha,
            label_a=label_a,
            label_b=label_b,
        ),
    ]

    lrt_df = pd.DataFrame([r.to_record() for r in results])
    lrt_df.to_csv(tables_path / "lrt_results.csv", index=False)

    if not skip_plots:
        _plot_lrt_comparison(
            df_a,
            df_b,
            results,
            label_a=label_a,
            label_b=label_b,
            alpha=alpha,
            out_path=figures_path / "lrt_comparison.png",
        )

    return {"table": lrt_df, "results": results}
