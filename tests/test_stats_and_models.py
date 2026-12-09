"""Testes unitários para EDA, MLE, Inferência Bayesiana, LRT e JSON estrito."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import _sanitize_json
from src.bayesian import (
    _beta_prime_scaled_pdf,
    fit_beta_binomial_bayes,
    fit_gamma_gamma_bayes,
    fit_normal_normal_bayes,
)
from src.eda import _compute_stats_for_df
from src.hypothesis_testing import lrt_gamma_rate, lrt_normal_mean
from src.mle import fit_gamma_mle, fit_normal_mle
from src.models import PriorConfig


def test_eda_single_pass_quantiles_match_pandas():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"x": rng.gamma(shape=5.0, scale=20.0, size=300)})
    stats_df = _compute_stats_for_df(df, ["x"])
    row = stats_df.iloc[0]
    assert np.isclose(row["median"], df["x"].median())
    assert np.isclose(row["q10"], df["x"].quantile(0.10))
    assert np.isclose(row["q90"], df["x"].quantile(0.90))
    assert np.isclose(row["q99"], df["x"].quantile(0.99))


def test_mle_gamma_and_normal_identities_and_guards():
    rng = np.random.default_rng(7)
    g = rng.gamma(shape=10.0, scale=50.0, size=500)
    fit_g = fit_gamma_mle(g)
    assert np.isclose(fit_g.param2_value, fit_g.param1_value / np.mean(g), rtol=1e-4)

    n = rng.normal(loc=0.02, scale=0.005, size=200)
    fit_n = fit_normal_mle(n)
    assert np.isclose(fit_n.param1_value, np.mean(n))
    assert np.isclose(fit_n.param2_value, np.var(n, ddof=0))

    with pytest.raises(ValueError):
        fit_normal_mle(np.ones(20))


def test_beta_prime_pdf_integrates_to_one_and_shrinkage_holds():
    grid = np.linspace(1e-4, 2000.0, 20000)
    pdf = _beta_prime_scaled_pdf(grid, k=5.0, a_n=100.0, b_n=1000.0)
    integral = np.trapezoid(pdf, grid)
    assert np.isclose(integral, 1.0, atol=1e-3)

    r_train = np.array([0.01, 0.012, 0.009, 0.011, 0.013])
    weak = PriorConfig(normal_mu0=0.10, normal_tau0_sq=1.0)
    strong = PriorConfig(normal_mu0=0.10, normal_tau0_sq=1e-7)
    res_weak = fit_normal_normal_bayes(r_train, r_train, priors=weak)
    res_strong = fit_normal_normal_bayes(r_train, r_train, priors=strong)
    assert res_strong.bayes_post_mean > res_weak.bayes_post_mean > res_weak.mle_train_est

    res_bb = fit_beta_binomial_bayes(np.array([0.01, 0.02]), np.array([0.01]), n_packets=1000)
    assert res_bb.posterior_param1 == 1.0 + 30.0
    assert res_bb.posterior_param2 == 1.0 + (2000.0 - 30.0)

    res_gg = fit_gamma_gamma_bayes(np.array([500.0, 520.0, 510.0, 505.0]), np.array([500.0]))
    assert res_gg.pred_mean > 0


def test_lrt_closed_form_matches_direct_and_respects_labels_and_alpha():
    rng = np.random.default_rng(123)
    a_thr = rng.gamma(shape=12.0, scale=70.0, size=150)
    b_thr = rng.gamma(shape=12.0, scale=45.0, size=150)
    res_g = lrt_gamma_rate(
        a_thr, b_thr, "download_throughput_mbps", alpha=0.01, label_a="srvA", label_b="srvB"
    )
    assert res_g.client_A == "srvA"
    assert res_g.client_B == "srvB"
    assert res_g.alpha == 0.01
    assert np.isclose(res_g.W_obs, res_g.W_direct_check, rtol=1e-6)
    assert res_g.reject_H0 is True

    a_rtt = rng.normal(0.010, 0.002, size=120)
    b_rtt = rng.normal(0.0102, 0.002, size=120)
    res_n = lrt_normal_mean(a_rtt, b_rtt, "rtt_download_sec", alpha=0.05, label_a="cX", label_b="cY")
    assert res_n.client_A == "cX"
    assert res_n.client_B == "cY"
    assert np.isclose(res_n.W_obs, res_n.W_direct_check, rtol=1e-6)


def test_json_sanitizer_strips_nan_and_inf():
    payload = {
        "a": np.float64("nan"),
        "b": [1, np.int64(2), float("inf"), np.bool_(True)],
    }
    clean = _sanitize_json(payload)
    dumped = json.dumps(clean, allow_nan=False)
    parsed = json.loads(dumped)
    assert parsed["a"] is None
    assert parsed["b"] == [1, 2, None, True]
    assert not math.isnan(0.0)
