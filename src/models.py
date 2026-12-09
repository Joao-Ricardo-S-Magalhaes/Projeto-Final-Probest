"""Dataclasses tipadas para configuração e resultados estatísticos do pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class PriorConfig:
    """Hiperparâmetros das distribuições a priori conjugadas."""

    normal_mu0: float = 0.05
    normal_tau0_sq: float = 0.01
    beta_a0: float = 1.0
    beta_b0: float = 1.0
    gamma_a0: float = 1.0
    gamma_b0: float = 1.0


@dataclass(frozen=True)
class PipelineConfig:
    """Configuração global de execução do pipeline."""

    selected_clients: tuple[str, str] = ("client08", "client13")
    server_filter: Optional[str] = None
    loss_fixed_packets: int = 1000
    train_fraction: float = 0.70
    alpha: float = 0.05
    priors: PriorConfig = field(default_factory=PriorConfig)
    skip_plots: bool = False
    use_clean_cache: bool = False
    run_sensitivity: bool = True


@dataclass(frozen=True)
class MLEResult:
    """Resultado tipado de ajuste por Máxima Verossimilhança (MLE)."""

    model: str
    param1_name: str
    param1_value: float
    param2_name: str
    param2_value: float
    beta_rate_bps: float
    log_likelihood: float
    ks_stat: float
    ks_pvalue: float
    scale_hat: Optional[float] = None
    sigma_hat: Optional[float] = None
    x_counts: Optional[Any] = None

    def to_record(self, client: str, n: int, variable: str) -> dict[str, Any]:
        return {
            "client": client,
            "n": int(n),
            "variable": variable,
            "model": self.model,
            "param1_name": self.param1_name,
            "param1_value": float(self.param1_value),
            "param2_name": self.param2_name,
            "param2_value": float(self.param2_value),
            "beta_rate_bps": float(self.beta_rate_bps),
            "log_likelihood": float(self.log_likelihood),
            "ks_stat": float(self.ks_stat),
            "ks_pvalue": float(self.ks_pvalue),
        }


@dataclass(frozen=True)
class BayesianResult:
    """Resultado tipado da inferência bayesiana conjugada e preditiva."""

    model: str
    prior_desc: str
    posterior_param1_name: str
    posterior_param1: float
    posterior_param2_name: str
    posterior_param2: float
    fixed_param_name: str
    fixed_param_value: float
    target_param: str
    mle_train_est: float
    bayes_post_mean: float
    pred_mean: float
    pred_var: float
    test_mean: float
    test_var: float
    pred_mean_count: float
    pred_var_count: float
    test_mean_count: float
    test_var_count: float
    predictive_spec: dict[str, Any]

    def to_record(
        self, client: str, variable: str, n_train: int, n_test: int
    ) -> dict[str, Any]:
        abs_err = abs(self.pred_mean - self.test_mean)
        rel_err = (
            (abs_err / self.test_mean * 100.0) if self.test_mean != 0 else float("nan")
        )
        return {
            "client": client,
            "variable": variable,
            "model": self.model,
            "n_train": int(n_train),
            "n_test": int(n_test),
            "prior_desc": self.prior_desc,
            "fixed_param_name": self.fixed_param_name,
            "fixed_param_value": float(self.fixed_param_value),
            "posterior_param1_name": self.posterior_param1_name,
            "posterior_param1": float(self.posterior_param1),
            "posterior_param2_name": self.posterior_param2_name,
            "posterior_param2": float(self.posterior_param2),
            "pred_mean": float(self.pred_mean),
            "pred_var": float(self.pred_var),
            "test_mean": float(self.test_mean),
            "test_var": float(self.test_var),
            "abs_err_mean": float(abs_err),
            "rel_err_mean_pct": float(rel_err),
            "pred_mean_count": float(self.pred_mean_count),
            "pred_var_count": float(self.pred_var_count),
            "test_mean_count": float(self.test_mean_count),
            "test_var_count": float(self.test_var_count),
        }

    def to_comparison_row(self, client: str, variable: str) -> "MLEVsBayesRow":
        diff = self.bayes_post_mean - self.mle_train_est
        rel_diff = (
            (diff / self.mle_train_est * 100.0)
            if self.mle_train_est != 0
            else float("nan")
        )
        return MLEVsBayesRow(
            client=client,
            variable=variable,
            target_param=self.target_param,
            mle_train_est=float(self.mle_train_est),
            bayes_post_mean=float(self.bayes_post_mean),
            diff_bayes_minus_mle=float(diff),
            rel_diff_pct=float(rel_diff),
        )


@dataclass(frozen=True)
class MLEVsBayesRow:
    """Linha de comparação direta entre estimativa MLE e média da posterior."""

    client: str
    variable: str
    target_param: str
    mle_train_est: float
    bayes_post_mean: float
    diff_bayes_minus_mle: float
    rel_diff_pct: float

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LRTResult:
    """Resultado tipado de um Teste de Razão de Verossimilhança (LRT)."""

    variable: str
    test_model: str
    client_A: str
    client_B: str
    n_A: int
    n_B: int
    mean_A: float
    mean_B: float
    mean_pooled: float
    nuisance_param_name: str
    nuisance_param_value: float
    param_H0_hat: float
    param_A_hat: float
    param_B_hat: float
    loglik_H0: float
    loglik_H1: float
    W_obs: float
    W_direct_check: float
    alpha: float
    chi2_critical: float
    p_value: float
    reject_H0: bool
    decision: str

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
