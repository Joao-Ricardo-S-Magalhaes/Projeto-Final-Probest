"""Orquestrador principal do Projeto Final de COE241/COS868 (M-Lab NDT)."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MPL_DIR = ROOT_DIR / "outputs" / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib

matplotlib.use("Agg")

from src.bayesian import run_bayesian
from src.config import SELECTED_CLIENTS
from src.eda import run_eda
from src.hypothesis_testing import run_lrt
from src.mle import run_mle
from src.preprocessing import load_and_clean_data


def main() -> None:
    raw_csv = ROOT_DIR / "data" / "ndt_tests_corrigido.csv"
    clean_csv = ROOT_DIR / "data" / "ndt_tests_limpo.csv"
    tables_dir = ROOT_DIR / "outputs" / "tables"
    figures_dir = ROOT_DIR / "outputs" / "figures"

    print("=== 1. Pré-processamento e Limpeza ===")
    df, meta = load_and_clean_data(raw_csv, clean_csv)
    print(
        f"Linhas brutas: {meta['n_raw']} | Removidas (sentinelas): {meta['n_dropped']} "
        f"| Limpas: {meta['n_clean']} | Clientes: {meta['n_clients']} | Servidores: {meta['n_servers']}"
    )
    print(f"Período: {meta['date_min']} até {meta['date_max']}")

    print(f"\n=== 2. Análise Exploratória de Dados (EDA) — Clientes: {SELECTED_CLIENTS} ===")
    eda_res = run_eda(df, tables_dir, figures_dir / "eda")
    print(eda_res["selected_summary"][["client", "variable", "count", "mean", "median", "std", "q90", "q99"]].to_string(index=False))

    print("\n=== 3. Estimação por Máxima Verossimilhança (MLE) ===")
    mle_res = run_mle(df, tables_dir, figures_dir / "mle")
    print(
        mle_res["table"][
            ["client", "variable", "model", "param1_name", "param1_value", "param2_name", "param2_value", "ks_stat"]
        ].to_string(index=False)
    )

    print("\n=== 4. Inferência Bayesiana Conjugada (Split 70% Treino / 30% Teste) ===")
    bayes_res = run_bayesian(df, tables_dir, figures_dir / "bayesian")
    print(
        bayes_res["bayesian_table"][
            ["client", "variable", "model", "pred_mean", "test_mean", "pred_var", "test_var", "rel_err_mean_pct"]
        ].to_string(index=False)
    )
    print("\n--- Comparação MLE (treino) vs Bayes (média da posterior) ---")
    print(bayes_res["mle_vs_bayes"].to_string(index=False))

    print("\n=== 5. Testes de Razão de Verossimilhança (LRT) ===")
    lrt_res = run_lrt(df, tables_dir, figures_dir / "lrt")
    print(
        lrt_res["table"][
            ["variable", "test_model", "mean_A", "mean_B", "W_obs", "chi2_critical", "p_value", "decision"]
        ].to_string(index=False)
    )

    summary = {
        "metadata": meta,
        "selected_clients": list(SELECTED_CLIENTS),
        "eda_overall": eda_res["overall"].to_dict(orient="records"),
        "mle": mle_res["table"].to_dict(orient="records"),
        "bayesian": bayes_res["bayesian_table"].to_dict(orient="records"),
        "mle_vs_bayes": bayes_res["mle_vs_bayes"].to_dict(orient="records"),
        "lrt": lrt_res["table"].to_dict(orient="records"),
    }
    summary_path = ROOT_DIR / "outputs" / "resumo_resultados.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nPipeline concluído com sucesso. Resumo salvo em: {summary_path}")


if __name__ == "__main__":
    main()
