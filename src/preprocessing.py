"""Pré-processamento e decodificação do dataset M-Lab NDT."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SENTINELS = {"-1", "-1.0", ""}
CORE_VARIABLES = [
    "download_throughput_bps",
    "rtt_download_sec",
    "upload_throughput_bps",
    "rtt_upload_sec",
    "packet_loss_percent",
]


def _is_sentinel(val: object) -> bool:
    if pd.isna(val):
        return True
    return str(val).strip() in SENTINELS


def _is_exact_float(s: str) -> bool:
    """Detecta floats não corrompidos (ex: 0.0, 0.01, 0.12, 180262572.8)."""
    return s.count(".") == 1 and len(s.split(".")[1]) != 3


def _decode_packet_loss_percent(raw: object) -> float:
    if _is_sentinel(raw):
        return np.nan
    s = str(raw).strip()
    if s == "0.0":
        return 0.0
    digits = s.replace(".", "")
    return int(digits) / 1e16


def _decode_throughput_bps(raw: object, client: str, raw_loss: object) -> float:
    if _is_sentinel(raw):
        return np.nan
    s = str(raw).strip()
    if _is_exact_float(s):
        return float(s)

    digits = s.replace(".", "")
    mantissa = float("0." + digits)
    loss_str = str(raw_loss).strip()

    is_above_1gbps = (
        (client == "client05" and digits[:2] in ("10", "11"))
        or (client == "client11" and digits[:2] in ("13", "14") and loss_str == "0.0")
    )
    scale = 1e10 if is_above_1gbps else 1e9
    return mantissa * scale


def _decode_rtt_series(
    raw_series: pd.Series,
    clients: pd.Series,
    servers: pd.Series,
) -> pd.Series:
    """Decodifica uma coluna de RTT (em segundos) usando mediana de referência por (cliente, servidor)."""
    raw_strs = raw_series.astype(str).str.strip()
    pairs = list(zip(clients, servers))

    # 1º passo: extrair referências confiáveis (floats exatos ou grupos XXX.YYY em microssegundos)
    pair_refs: dict[tuple[str, str], list[float]] = {}
    client_refs: dict[str, list[float]] = {}
    all_refs: list[float] = []

    first_pass = np.full(len(raw_strs), np.nan, dtype=float)
    is_exact = np.zeros(len(raw_strs), dtype=bool)
    is_three_dec = np.zeros(len(raw_strs), dtype=bool)

    for i, s in enumerate(raw_strs):
        if s in SENTINELS or s.lower() == "nan":
            continue
        if _is_exact_float(s):
            val = float(s)
            first_pass[i] = val
            is_exact[i] = True
            if val > 0:
                pair_refs.setdefault(pairs[i], []).append(val)
                client_refs.setdefault(clients.iloc[i], []).append(val)
                all_refs.append(val)
        elif s.count(".") == 1 and len(s.split(".")[1]) == 3:
            digits = s.replace(".", "")
            val = int(digits) / 1e6
            first_pass[i] = val
            is_three_dec[i] = True
            if val > 0:
                pair_refs.setdefault(pairs[i], []).append(val)
                client_refs.setdefault(clients.iloc[i], []).append(val)
                all_refs.append(val)

    pair_median = {k: float(np.median(v)) for k, v in pair_refs.items() if v}
    client_median = {k: float(np.median(v)) for k, v in client_refs.items() if v}
    global_median = float(np.median(all_refs)) if all_refs else 0.01

    # 2º passo: resolver inteiros sem ponto, strings com >=4 pontos e 3-dec discrepantes (>3x)
    decoded = np.full(len(raw_strs), np.nan, dtype=float)
    for i, s in enumerate(raw_strs):
        if s in SENTINELS or s.lower() == "nan":
            continue
        if is_exact[i]:
            decoded[i] = first_pass[i]
            continue

        ref = pair_median.get(pairs[i]) or client_median.get(clients.iloc[i]) or global_median
        if is_three_dec[i]:
            val = first_pass[i]
            if ref > 0 and (1.0 / 3.0) <= (val / ref) <= 3.0:
                decoded[i] = val
                continue

        digits = s.replace(".", "")
        base = float("0." + digits)
        if base <= 0:
            decoded[i] = 0.0
            continue

        candidates = [base * (10.0 ** k) for k in (0, -1, -2)]
        best = min(candidates, key=lambda c: abs(math.log(c) - math.log(ref)))
        decoded[i] = best

    return pd.Series(decoded, index=raw_series.index, dtype=float)


def load_and_clean_data(
    raw_csv_path: str | Path,
    clean_csv_path: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, dict]:
    """Carrega o CSV bruto, corrige a formatação PT-BR e remove linhas com sentinelas/NaN."""
    raw_csv_path = Path(raw_csv_path)
    df_raw = pd.read_csv(raw_csv_path, dtype=str)
    n_raw = len(df_raw)

    df = pd.DataFrame()
    df["timestamp"] = pd.to_datetime(df_raw["timestamp"], utc=True)
    df["client"] = df_raw["client"].str.strip()
    df["server"] = df_raw["server"].str.strip()

    df["download_throughput_bps"] = [
        _decode_throughput_bps(v, c, l)
        for v, c, l in zip(
            df_raw["download_throughput_bps"],
            df["client"],
            df_raw["packet_loss_percent"],
        )
    ]
    df["upload_throughput_bps"] = [
        _decode_throughput_bps(v, c, l)
        for v, c, l in zip(
            df_raw["upload_throughput_bps"],
            df["client"],
            df_raw["packet_loss_percent"],
        )
    ]
    df["rtt_download_sec"] = _decode_rtt_series(
        df_raw["rtt_download_sec"], df["client"], df["server"]
    )
    df["rtt_upload_sec"] = _decode_rtt_series(
        df_raw["rtt_upload_sec"], df["client"], df["server"]
    )
    df["packet_loss_percent"] = [
        _decode_packet_loss_percent(v) for v in df_raw["packet_loss_percent"]
    ]

    # Remover observações inválidas (sentinelas -1 / -1.0)
    df = df.dropna(subset=CORE_VARIABLES).copy()
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Colunas derivadas convenientes para modelagem e interpretação
    df["download_throughput_mbps"] = df["download_throughput_bps"] / 1e6
    df["upload_throughput_mbps"] = df["upload_throughput_bps"] / 1e6
    df["packet_loss_frac"] = df["packet_loss_percent"] / 100.0

    if clean_csv_path is not None:
        clean_path = Path(clean_csv_path)
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(clean_path, index=False)

    analysis_cols = [
        "download_throughput_mbps",
        "upload_throughput_mbps",
        "rtt_download_sec",
        "rtt_upload_sec",
        "packet_loss_frac",
    ]
    metadata = {
        "n_raw": int(n_raw),
        "n_dropped": int(n_raw - len(df)),
        "n_clean": int(len(df)),
        "n_clients": int(df["client"].nunique()),
        "n_servers": int(df["server"].nunique()),
        "date_min": str(df["timestamp"].min()),
        "date_max": str(df["timestamp"].max()),
        "ranges": {
            col: {"min": float(df[col].min()), "max": float(df[col].max())}
            for col in analysis_cols
        },
    }
    return df, metadata
