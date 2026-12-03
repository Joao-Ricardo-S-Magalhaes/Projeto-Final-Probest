"""Inferência Bayesiana com priors conjugadas e distribuição preditiva — Seções 3.3 e 4."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special, stats

from src.config import (
    ANALYSIS_VARS,
    CLIENT_COLORS,
    LOSS_FIXED_PACKETS,
    SELECTED_CLIENTS,
    TRAIN_FRACTION,
    VAR_LABELS,
)
from src.mle import fit_gamma_mle, fit_normal_mle


def _beta_prime_scaled_pdf(y: np.ndarray, k: float, a_n: float, b_n: float) -> np.ndarray:
    """PDF da Beta-prime escalada (Eq. 23) calculada em log-espaço para estabilidade numérica."""
    y = np.asarray(y, dtype=float)
    ratio = y / b_n
    log_pdf = (
        special.gammaln(k + a_n)
        - special.gammaln(k)
        - special.gammaln(a_n)
        - np.log(b_n)
        + (k - 1.0) * np.log(ratio)
        - (k + a_n) * np.log1p(ratio)
    )
    return np.exp(log_pdf)


def fit_normal_normal_bayes(r_train: np.ndarray, r_test: np.ndarray) -> dict:
    """Modelo Normal-Normal (Seção 4.1) com variância sigma^2 = sigma^2_MLE do treino."""
    mle_train = fit_normal_mle(r_train)
    mu_mle = mle_train["param1_value"]
    sigma2 = mle_train["param2_value"]
    n = len(r_train)
    r_bar = float(np.mean(r_train))

    # Prior fracamente informativa para RTT (em segundos)
    mu_0 = 0.05
    tau_0_sq = 0.01  # tau_0 = 0.10 s

    tau_n_sq = 1.0 / (1.0 / tau_0_sq + n / sigma2)
    mu_n = tau_n_sq * (mu_0 / tau_0_sq + (n * r_bar) / sigma2)

    pred_mean = float(mu_n)
    pred_var = float(sigma2 + tau_n_sq)
    test_mean = float(np.mean(r_test))
    test_var = float(np.var(r_test, ddof=1))

    return {
        "model": "Normal-Normal",
        "prior_desc": f"N(mu0={mu_0}, tau0^2={tau_0_sq})",
        "posterior_param1_name": "mu_n",
        "posterior_param1": float(mu_n),
        "posterior_param2_name": "tau_n^2",
        "posterior_param2": float(tau_n_sq),
        "fixed_param_name": "sigma^2_MLE",
        "fixed_param_value": float(sigma2),
        "target_param": "mu",
        "mle_train_est": float(mu_mle),
        "bayes_post_mean": float(mu_n),
        "pred_mean": pred_mean,
        "pred_var": pred_var,
        "test_mean": test_mean,
        "test_var": test_var,
        "pred_mean_count": np.nan,
        "pred_var_count": np.nan,
        "test_mean_count": np.nan,
        "test_var_count": np.nan,
        "predictive_spec": {"type": "normal", "loc": pred_mean, "scale": float(np.sqrt(pred_var))},
    }


def fit_beta_binomial_bayes(
    frac_train: np.ndarray,
    frac_test: np.ndarray,
    n_packets: int = LOSS_FIXED_PACKETS,
) -> dict:
    """Modelo Beta-Binomial (Seção 4.2) para fração de perda com n_t = n_star fixo."""
    x_train = np.rint(n_packets * frac_train).astype(int)
    x_test = np.rint(n_packets * frac_test).astype(int)

    x_tot = int(np.sum(x_train))
    n_tot = int(len(x_train) * n_packets)
    p_mle = float(x_tot / n_tot)

    # Prior não informativa Uniforme[0, 1] = Beta(1, 1)
    a_0, b_0 = 1.0, 1.0
    a_n = float(a_0 + x_tot)
    b_n = float(b_0 + (n_tot - x_tot))

    post_mean_p = float(a_n / (a_n + b_n))
    n_star = n_packets

    # Estatísticas preditivas (Eq. 13-15)
    pred_mean_count = float(n_star * post_mean_p)
    pred_var_count = float(
        n_star * (a_n * b_n * (a_n + b_n + n_star)) / (((a_n + b_n) ** 2) * (a_n + b_n + 1.0))
    )
    pred_mean_frac = post_mean_p
    pred_var_frac = float(pred_var_count / (n_star ** 2))

    test_mean_count = float(np.mean(x_test))
    test_var_count = float(np.var(x_test, ddof=1))
    test_mean_frac = float(np.mean(x_test / n_star))
    test_var_frac = float(np.var(x_test / n_star, ddof=1))

    return {
        "model": f"Beta-Binomial (n_t={n_packets})",
        "prior_desc": f"Beta(a0={a_0}, b0={b_0})",
        "posterior_param1_name": "a_n",
        "posterior_param1": a_n,
        "posterior_param2_name": "b_n",
        "posterior_param2": b_n,
        "fixed_param_name": "n_t=n_star",
        "fixed_param_value": float(n_packets),
        "target_param": "p",
        "mle_train_est": p_mle,
        "bayes_post_mean": post_mean_p,
        "pred_mean": pred_mean_frac,
        "pred_var": pred_var_frac,
        "test_mean": test_mean_frac,
        "test_var": test_var_frac,
        "pred_mean_count": pred_mean_count,
        "pred_var_count": pred_var_count,
        "test_mean_count": test_mean_count,
        "test_var_count": test_var_count,
        "predictive_spec": {
            "type": "betabinom",
            "n_star": n_star,
            "a_n": a_n,
            "b_n": b_n,
            "x_test": x_test,
        },
    }


def fit_gamma_gamma_bayes(y_train: np.ndarray, y_test: np.ndarray) -> dict:
    """Modelo Gama-Gama (Seção 4.3) com shape k = k_MLE do treino e prior Gamma no rate beta."""
    mle_train = fit_gamma_mle(y_train)
    k = mle_train["param1_value"]
    beta_mle = mle_train["param2_value"]
    n = len(y_train)

    # Prior conjugada Gamma(a0, b0) fracamente informativa sobre o parâmetro de taxa beta
    a_0, b_0 = 1.0, 1.0
    a_n = float(a_0 + n * k)
    b_n = float(b_0 + np.sum(y_train))

    beta_post_mean = float(a_n / b_n)

    # Média e variância preditivas da Beta-prime escalada (Eq. 24 e 25)
    pred_mean = float((k * b_n) / (a_n - 1.0)) if a_n > 1.0 else np.nan
    pred_var = (
        float((k * (k + a_n - 1.0) * (b_n ** 2)) / (((a_n - 1.0) ** 2) * (a_n - 2.0)))
        if a_n > 2.0
        else np.nan
    )
    test_mean = float(np.mean(y_test))
    test_var = float(np.var(y_test, ddof=1))

    return {
        "model": "Gama-Gama",
        "prior_desc": f"Gamma(a0={a_0}, b0={b_0}) em beta",
        "posterior_param1_name": "a_n",
        "posterior_param1": a_n,
        "posterior_param2_name": "b_n",
        "posterior_param2": b_n,
        "fixed_param_name": "k_MLE",
        "fixed_param_value": float(k),
        "target_param": "beta_rate_mbps",
        "mle_train_est": float(beta_mle),
        "bayes_post_mean": beta_post_mean,
        "pred_mean": pred_mean,
        "pred_var": pred_var,
        "test_mean": test_mean,
        "test_var": test_var,
        "pred_mean_count": np.nan,
        "pred_var_count": np.nan,
        "test_mean_count": np.nan,
        "test_var_count": np.nan,
        "predictive_spec": {"type": "betaprime", "k": float(k), "a_n": a_n, "b_n": b_n},
    }


def _fit_bayesian_variable(train_vals: np.ndarray, test_vals: np.ndarray, var_name: str) -> dict:
    if var_name in ("download_throughput_mbps", "upload_throughput_mbps"):
        return fit_gamma_gamma_bayes(train_vals, test_vals)
    if var_name in ("rtt_download_sec", "rtt_upload_sec"):
        return fit_normal_normal_bayes(train_vals, test_vals)
    if var_name == "packet_loss_frac":
        return fit_beta_binomial_bayes(train_vals, test_vals, n_packets=LOSS_FIXED_PACKETS)
    raise ValueError(f"Variável desconhecida para Inferência Bayesiana: {var_name}")


def _plot_posterior_predictive_client(
    test_df: pd.DataFrame,
    client: str,
    res_by_var: dict[str, dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.ravel()
    color = CLIENT_COLORS.get(client, "#1f77b4")

    for idx, var in enumerate(ANALYSIS_VARS):
        ax = axes_flat[idx]
        res = res_by_var[var]
        spec = res["predictive_spec"]
        raw_test = test_df[var].to_numpy()

        if spec["type"] == "betaprime":
            ax.hist(raw_test, bins=24, density=True, alpha=0.55, color=color, edgecolor="white", label="Dados de teste")
            grid = np.linspace(max(1e-6, raw_test.min() * 0.9), raw_test.max() * 1.05, 400)
            pdf = _beta_prime_scaled_pdf(grid, spec["k"], spec["a_n"], spec["b_n"])
            ax.plot(grid, pdf, "k-", lw=2.0, label="Preditiva Beta-prime")
            ax.axvline(res["pred_mean"], color="black", ls="--", lw=1.2, label=f"E[Y|y]={res['pred_mean']:.1f}")
            ax.axvline(res["test_mean"], color="red", ls=":", lw=1.4, label=f"Média teste={res['test_mean']:.1f}")
            ax.set_xlabel(VAR_LABELS[var], fontsize=9)
            ax.set_ylabel("Densidade", fontsize=9)
        elif spec["type"] == "normal":
            ax.hist(raw_test, bins=24, density=True, alpha=0.55, color=color, edgecolor="white", label="Dados de teste")
            grid = np.linspace(raw_test.min() - 0.1 * raw_test.std(), raw_test.max() + 0.1 * raw_test.std(), 400)
            pdf = stats.norm.pdf(grid, loc=spec["loc"], scale=spec["scale"])
            ax.plot(grid, pdf, "k-", lw=2.0, label="Preditiva Normal")
            ax.axvline(res["pred_mean"], color="black", ls="--", lw=1.2, label=f"E[R|r]={res['pred_mean']:.4f}")
            ax.axvline(res["test_mean"], color="red", ls=":", lw=1.4, label=f"Média teste={res['test_mean']:.4f}")
            ax.set_xlabel(VAR_LABELS[var], fontsize=9)
            ax.set_ylabel("Densidade", fontsize=9)
        else:
            x_test = spec["x_test"]
            n_star = spec["n_star"]
            max_k = int(max(x_test.max(), res["pred_mean_count"] + 15))
            bins = np.arange(-0.5, max_k + 1.5, 1.0)
            ax.hist(x_test, bins=bins, density=True, alpha=0.55, color=color, edgecolor="white", label="Contagens teste")
            ks = np.arange(0, max_k + 1)
            pmf = stats.betabinom.pmf(ks, n_star, spec["a_n"], spec["b_n"])
            ax.plot(ks, pmf, "ko-", ms=3, lw=1.4, label="Preditiva Beta-Binomial")
            ax.axvline(res["pred_mean_count"], color="black", ls="--", lw=1.2, label=f"E[X|D]={res['pred_mean_count']:.2f}")
            ax.axvline(res["test_mean_count"], color="red", ls=":", lw=1.4, label=f"Média teste={res['test_mean_count']:.2f}")
            ax.set_xlabel("Pacotes perdidos X_novo (em n*=1000)", fontsize=9)
            ax.set_ylabel("Massa / Frequência relativa", fontsize=9)

        ax.set_title(VAR_LABELS[var], fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=7.5)

    axes_flat[5].axis("off")
    fig.suptitle(
        f"Inferência Bayesiana: Distribuição Preditiva Posterior vs Conjunto de Teste (30%) — {client}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_mle_vs_bayes(bayes_df: pd.DataFrame, mle_vs_bayes_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Painel 1: Razão Bayes / MLE nos parâmetros estimados no treino
    ax1 = axes[0]
    labels = [f"{r.client}\n{r.variable.replace('_throughput_mbps', '_thr').replace('_sec', '')}" for r in mle_vs_bayes_df.itertuples()]
    ratios = mle_vs_bayes_df["bayes_post_mean"] / mle_vs_bayes_df["mle_train_est"]
    x = np.arange(len(labels))
    ax1.bar(x, ratios, color="#4c72b0", alpha=0.8)
    ax1.axhline(1.0, color="red", ls="--", lw=1.4, label="Razão = 1.0 (MLE == Bayes)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Razão E[θ | treino] / θ_MLE", fontsize=9.5)
    ax1.set_title("Comparação MLE vs Bayes (Razão das Estimativas no Treino)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0.95, 1.05)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(fontsize=8.5)

    # Painel 2: Erro relativo (%) da média preditiva bayesiana vs média observada no teste
    ax2 = axes[1]
    labels2 = [f"{r.client}\n{r.variable.replace('_throughput_mbps', '_thr').replace('_sec', '')}" for r in bayes_df.itertuples()]
    rel_err = ((bayes_df["pred_mean"] - bayes_df["test_mean"]) / bayes_df["test_mean"]) * 100.0
    x2 = np.arange(len(labels2))
    colors2 = [CLIENT_COLORS[c] for c in bayes_df["client"]]
    ax2.bar(x2, rel_err, color=colors2, alpha=0.8)
    ax2.axhline(0.0, color="black", ls="--", lw=1.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("Desvio Relativo (Preditiva - Teste) / Teste (%)", fontsize=9.5)
    ax2.set_title("Acurácia da Média Preditiva Posterior no Conjunto de Teste (30%)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_bayesian(
    df: pd.DataFrame,
    tables_dir: str | Path,
    figures_dir: str | Path,
) -> dict:
    """Executa inferência bayesiana conjugada (split 70/30) para os clientes selecionados."""
    tables_path = Path(tables_dir)
    figures_path = Path(figures_dir)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    bayes_rows = []
    comp_rows = []
    results_by_client: dict[str, dict[str, dict]] = {}

    for client in SELECTED_CLIENTS:
        df_c = df[df["client"] == client].sort_values("timestamp").reset_index(drop=True)
        split_idx = int(len(df_c) * TRAIN_FRACTION)
        train_df = df_c.iloc[:split_idx]
        test_df = df_c.iloc[split_idx:]
        results_by_client[client] = {}

        for var in ANALYSIS_VARS:
            res = _fit_bayesian_variable(
                train_df[var].to_numpy(), test_df[var].to_numpy(), var
            )
            results_by_client[client][var] = res

            abs_err = abs(res["pred_mean"] - res["test_mean"])
            rel_err = (abs_err / res["test_mean"] * 100.0) if res["test_mean"] != 0 else np.nan
            bayes_rows.append(
                {
                    "client": client,
                    "variable": var,
                    "model": res["model"],
                    "n_train": int(len(train_df)),
                    "n_test": int(len(test_df)),
                    "prior_desc": res["prior_desc"],
                    "fixed_param_name": res["fixed_param_name"],
                    "fixed_param_value": res["fixed_param_value"],
                    "posterior_param1_name": res["posterior_param1_name"],
                    "posterior_param1": res["posterior_param1"],
                    "posterior_param2_name": res["posterior_param2_name"],
                    "posterior_param2": res["posterior_param2"],
                    "pred_mean": res["pred_mean"],
                    "pred_var": res["pred_var"],
                    "test_mean": res["test_mean"],
                    "test_var": res["test_var"],
                    "abs_err_mean": abs_err,
                    "rel_err_mean_pct": rel_err,
                    "pred_mean_count": res["pred_mean_count"],
                    "pred_var_count": res["pred_var_count"],
                    "test_mean_count": res["test_mean_count"],
                    "test_var_count": res["test_var_count"],
                }
            )

            diff = res["bayes_post_mean"] - res["mle_train_est"]
            rel_diff = (diff / res["mle_train_est"] * 100.0) if res["mle_train_est"] != 0 else np.nan
            comp_rows.append(
                {
                    "client": client,
                    "variable": var,
                    "target_param": res["target_param"],
                    "mle_train_est": res["mle_train_est"],
                    "bayes_post_mean": res["bayes_post_mean"],
                    "diff_bayes_minus_mle": diff,
                    "rel_diff_pct": rel_diff,
                }
            )

        _plot_posterior_predictive_client(
            test_df,
            client,
            results_by_client[client],
            figures_path / f"posterior_predictive_{client}.png",
        )

    bayes_df = pd.DataFrame(bayes_rows)
    comp_df = pd.DataFrame(comp_rows)
    bayes_df.to_csv(tables_path / "bayesian_results.csv", index=False)
    comp_df.to_csv(tables_path / "mle_vs_bayes.csv", index=False)
    _plot_mle_vs_bayes(bayes_df, comp_df, figures_path / "mle_vs_bayes_comparison.png")

    return {"bayesian_table": bayes_df, "mle_vs_bayes": comp_df, "details": results_by_client}
