"""Orquestrador principal do Projeto Final de COE241/COS868 (M-Lab NDT)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
MPL_DIR = ROOT_DIR / "outputs" / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib

matplotlib.use("Agg")

import numpy as np

from src.bayesian import run_bayesian, run_prior_sensitivity
from src.eda import run_eda
from src.hypothesis_testing import run_lrt
from src.mle import run_mle
from src.models import PipelineConfig, PriorConfig
from src.preprocessing import load_and_clean_data


def _sanitize_json(obj: Any) -> Any:
    """Converte tipos NumPy e NaN/Inf recursivamente para JSON estrito (RFC 8259)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    return obj


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline estatístico M-Lab NDT (EDA, MLE, Inferência Bayesiana e LRT)."
    )
    parser.add_argument(
        "--clients",
        nargs=2,
        default=["client08", "client13"],
        metavar=("CLIENT_A", "CLIENT_B"),
        help="Par de clientes a comparar (padrão: client08 client13).",
    )
    parser.add_argument(
        "--server",
        default=None,
        help="Opcional: filtrar a análise para um único servidor (ex: server07).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Nível de significância dos testes LRT (padrão: 0.05).",
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.70,
        help="Fração cronológica de treino na Inferência Bayesiana (padrão: 0.70).",
    )
    parser.add_argument(
        "--n-packets",
        type=int,
        default=1000,
        help="Número fixo de pacotes n_t no modelo Binomial/Beta-Binomial (padrão: 1000).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "outputs",
        help="Diretório de saída para tabelas, figuras e JSON (padrão: outputs).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Pula a geração de figuras PNG para execução rápida.",
    )
    parser.add_argument(
        "--use-clean-cache",
        action="store_true",
        help="Lê data/ndt_tests_limpo.csv diretamente se mais recente que o bruto.",
    )
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help="Pula o experimento de sensibilidade à prior.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduz a saída de log para apenas avisos/erros.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Habilita logs detalhados (DEBUG).",
    )
    return parser.parse_args(argv)


def _configure_logging(quiet: bool, verbose: bool) -> logging.Logger:
    level = logging.WARNING if quiet else (logging.DEBUG if verbose else logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    return logging.getLogger("ndt_pipeline")


def run_pipeline(cfg: PipelineConfig, output_dir: Path, logger: logging.Logger) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_csv = ROOT_DIR / "data" / "ndt_tests_corrigido.csv"
    clean_csv = ROOT_DIR / "data" / "ndt_tests_limpo.csv"
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"

    logger.info("=== 1. Pré-processamento e Limpeza ===")
    t_step = time.perf_counter()
    df, meta = load_and_clean_data(
        raw_csv, clean_csv, use_clean_cache=cfg.use_clean_cache
    )
    if cfg.server_filter:
        df = df[df["server"] == cfg.server_filter].reset_index(drop=True)
        meta["server_filter"] = cfg.server_filter
        meta["n_filtered"] = int(len(df))
        if df.empty:
            raise ValueError(f"Nenhuma linha encontrada para servidor '{cfg.server_filter}'.")

    for client in cfg.selected_clients:
        if not (df["client"] == client).any():
            raise ValueError(f"Cliente '{client}' sem observações após filtragem.")

    logger.info(
        "Brutas: %d | Removidas: %d | Limpas: %d | Clientes: %d | Servidores: %d (%.2fs, cache=%s)",
        meta["n_raw"],
        meta["n_dropped"],
        meta["n_clean"],
        meta["n_clients"],
        meta["n_servers"],
        time.perf_counter() - t_step,
        meta["loaded_from_cache"],
    )

    logger.info("=== 2. Análise Exploratória de Dados (EDA) — Clientes: %s ===", cfg.selected_clients)
    t_step = time.perf_counter()
    eda_res = run_eda(
        df,
        tables_dir,
        figures_dir / "eda",
        selected_clients=cfg.selected_clients,
        skip_plots=cfg.skip_plots,
    )
    logger.info(
        "\n%s",
        eda_res["selected_summary"][
            ["client", "variable", "count", "mean", "median", "std", "q90", "q99"]
        ].to_string(index=False),
    )
    logger.debug("EDA concluída em %.2fs", time.perf_counter() - t_step)

    logger.info("=== 3. Estimação por Máxima Verossimilhança (MLE) ===")
    t_step = time.perf_counter()
    mle_res = run_mle(
        df,
        tables_dir,
        figures_dir / "mle",
        selected_clients=cfg.selected_clients,
        n_packets=cfg.loss_fixed_packets,
        skip_plots=cfg.skip_plots,
    )
    logger.info(
        "\n%s",
        mle_res["table"][
            ["client", "variable", "model", "param1_name", "param1_value", "param2_name", "param2_value", "ks_stat"]
        ].to_string(index=False),
    )
    logger.debug("MLE concluído em %.2fs", time.perf_counter() - t_step)

    logger.info("=== 4. Inferência Bayesiana Conjugada (Split %.0f%% Treino) ===", cfg.train_fraction * 100)
    t_step = time.perf_counter()
    bayes_res = run_bayesian(
        df,
        tables_dir,
        figures_dir / "bayesian",
        selected_clients=cfg.selected_clients,
        train_fraction=cfg.train_fraction,
        n_packets=cfg.loss_fixed_packets,
        priors=cfg.priors,
        skip_plots=cfg.skip_plots,
    )
    logger.info(
        "\n%s",
        bayes_res["bayesian_table"][
            ["client", "variable", "model", "pred_mean", "test_mean", "pred_var", "test_var", "rel_err_mean_pct"]
        ].to_string(index=False),
    )
    logger.info("--- Comparação MLE (treino) vs Bayes (média da posterior) ---\n%s", bayes_res["mle_vs_bayes"].to_string(index=False))

    sensitivity_records: list[dict] = []
    if cfg.run_sensitivity:
        sens_df = run_prior_sensitivity(
            df,
            tables_dir,
            figures_dir / "bayesian",
            client=cfg.selected_clients[0],
            skip_plots=cfg.skip_plots,
        )
        sensitivity_records = sens_df.to_dict(orient="records")
    logger.debug("Bayes + Sensibilidade concluídos em %.2fs", time.perf_counter() - t_step)

    logger.info("=== 5. Testes de Razão de Verossimilhança (LRT, α=%.4g) ===", cfg.alpha)
    t_step = time.perf_counter()
    lrt_res = run_lrt(
        df,
        tables_dir,
        figures_dir / "lrt",
        alpha=cfg.alpha,
        selected_groups=cfg.selected_clients,
        skip_plots=cfg.skip_plots,
    )
    logger.info(
        "\n%s",
        lrt_res["table"][
            ["variable", "test_model", "mean_A", "mean_B", "W_obs", "chi2_critical", "p_value", "decision"]
        ].to_string(index=False),
    )
    logger.debug("LRT concluído em %.2fs", time.perf_counter() - t_step)

    summary = _sanitize_json(
        {
            "config": asdict(cfg),
            "metadata": meta,
            "selected_clients": list(cfg.selected_clients),
            "eda_overall": eda_res["overall"].to_dict(orient="records"),
            "mle": mle_res["table"].to_dict(orient="records"),
            "bayesian": bayes_res["bayesian_table"].to_dict(orient="records"),
            "mle_vs_bayes": bayes_res["mle_vs_bayes"].to_dict(orient="records"),
            "prior_sensitivity": sensitivity_records,
            "lrt": lrt_res["table"].to_dict(orient="records"),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "resumo_resultados.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False, default=str),
        encoding="utf-8",
    )
    logger.info("Pipeline concluído em %.2fs. Resumo salvo em: %s", time.perf_counter() - t0, summary_path)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logger = _configure_logging(args.quiet, args.verbose)
    cfg = PipelineConfig(
        selected_clients=(args.clients[0], args.clients[1]),
        server_filter=args.server,
        loss_fixed_packets=args.n_packets,
        train_fraction=args.train_frac,
        alpha=args.alpha,
        priors=PriorConfig(),
        skip_plots=args.skip_plots,
        use_clean_cache=args.use_clean_cache,
        run_sensitivity=not args.skip_sensitivity,
    )
    run_pipeline(cfg, args.output_dir, logger)


if __name__ == "__main__":
    main()
