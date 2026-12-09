"""Pré-processamento e decodificação vetorizada do dataset M-Lab NDT."""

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
ANALYSIS_VARS_PREPROC = [
    "download_throughput_mbps",
    "upload_throughput_mbps",
    "rtt_download_sec",
    "rtt_upload_sec",
    "packet_loss_frac",
]


def _decode_packet_loss_series(raw_series: pd.Series) -> pd.Series:
    """Decodifica `packet_loss_percent` de forma vetorizada."""
    s = raw_series.fillna("").astype(str).str.strip()
    is_bad = s.isin(SENTINELS) | (s.str.lower() == "nan")
    is_zero = s == "0.0"

    clean_digits = s.mask(is_bad | is_zero, "0").str.replace(".", "", regex=False)
    vals = clean_digits.astype(np.float64) / 1e16
    vals = vals.where(~is_zero, 0.0).where(~is_bad, np.nan)
    return vals.astype(float)


def _decode_throughput_series(
    raw_series: pd.Series,
    clients: pd.Series,
    raw_loss: pd.Series,
) -> pd.Series:
    """Decodifica throughput (bps) de forma vetorizada e orientada aos dados."""
    s = raw_series.fillna("").astype(str).str.strip()
    is_bad = s.isin(SENTINELS) | (s.str.lower() == "nan")

    dot_counts = s.str.count(r"\.")
    after_dot_len = s.str.split(".", n=1).str[1].fillna("").str.len()
    is_exact = (~is_bad) & (dot_counts == 1) & (after_dot_len != 3)
    is_corrupt = (~is_bad) & (~is_exact)

    out = np.full(len(s), np.nan, dtype=np.float64)
    if is_exact.any():
        out[is_exact.to_numpy()] = s[is_exact].astype(np.float64).to_numpy()

    if is_corrupt.any():
        digits = s.where(is_corrupt, "0").str.replace(".", "", regex=False)
        mantissa = ("0." + digits).astype(np.float64).to_numpy()
        pref2 = digits.str[:2].to_numpy()
        loss_zero = (raw_loss.fillna("").astype(str).str.strip() == "0.0").to_numpy()
        corrupt_mask = is_corrupt.to_numpy()
        clients_arr = clients.to_numpy()

        above_1gbps = np.zeros(len(s), dtype=bool)
        for client in np.unique(clients_arr):
            c_mask = (clients_arr == client) & corrupt_mask
            if not c_mask.any():
                continue
            m_client = mantissa[c_mask]
            pct_low = float((m_client < 0.15).mean())
            if pct_low < 0.15:
                continue

            pct_high = float((m_client >= 0.90).mean())
            rest = m_client[m_client >= 0.15]
            med_rest = float(np.median(rest)) if rest.size else 0.0
            p13_14_zero = float(
                (np.isin(pref2[c_mask], ("13", "14")) & loss_zero[c_mask]).mean()
            )

            if pct_high >= 0.10:
                # Cliente com banda > 1 Gbps (ex: 1000-1199 Mbps) ao lado de cluster ~900-999 Mbps
                above_1gbps |= c_mask & np.isin(pref2, ("10", "11"))
            elif p13_14_zero >= 0.05 and med_rest >= 0.65:
                # Cliente com bursts > 1.3 Gbps em sessões sem perda de pacotes
                above_1gbps |= c_mask & np.isin(pref2, ("13", "14")) & loss_zero

        scales = np.where(above_1gbps, 1e10, 1e9)
        out[corrupt_mask] = mantissa[corrupt_mask] * scales[corrupt_mask]

    return pd.Series(out, index=raw_series.index, dtype=float)


def _decode_rtt_series(
    raw_series: pd.Series,
    clients: pd.Series,
    servers: pd.Series,
) -> pd.Series:
    """Decodifica uma coluna de RTT (em segundos) usando mediana de referência por (cliente, servidor)."""
    raw_strs = raw_series.fillna("").astype(str).str.strip().tolist()
    clients_list = clients.tolist()
    servers_list = servers.tolist()
    pairs = list(zip(clients_list, servers_list))
    n = len(raw_strs)

    pair_refs: dict[tuple[str, str], list[float]] = {}
    client_refs: dict[str, list[float]] = {}
    all_refs: list[float] = []

    first_pass = np.full(n, np.nan, dtype=np.float64)
    is_exact = np.zeros(n, dtype=bool)
    is_three_dec = np.zeros(n, dtype=bool)

    for i, s in enumerate(raw_strs):
        if s in SENTINELS or s.lower() == "nan":
            continue
        dots = s.count(".")
        if dots == 1:
            after = s.split(".", 1)[1]
            if len(after) != 3:
                val = float(s)
                first_pass[i] = val
                is_exact[i] = True
            else:
                val = int(s.replace(".", "")) / 1e6
                first_pass[i] = val
                is_three_dec[i] = True
            if val > 0.0:
                pair_refs.setdefault(pairs[i], []).append(val)
                client_refs.setdefault(clients_list[i], []).append(val)
                all_refs.append(val)

    pair_median = {k: float(np.median(v)) for k, v in pair_refs.items()}
    client_median = {k: float(np.median(v)) for k, v in client_refs.items()}
    global_median = float(np.median(all_refs)) if all_refs else 0.01

    pair_log_median = {k: math.log(v) for k, v in pair_median.items()}
    client_log_median = {k: math.log(v) for k, v in client_median.items()}
    global_log_median = math.log(global_median)

    decoded = np.full(n, np.nan, dtype=np.float64)
    scales = (1.0, 0.1, 0.01)

    for i, s in enumerate(raw_strs):
        if s in SENTINELS or s.lower() == "nan":
            continue
        if is_exact[i]:
            decoded[i] = first_pass[i]
            continue

        pair_key = pairs[i]
        cli_key = clients_list[i]
        if pair_key in pair_median:
            ref = pair_median[pair_key]
            log_ref = pair_log_median[pair_key]
        elif cli_key in client_median:
            ref = client_median[cli_key]
            log_ref = client_log_median[cli_key]
        else:
            ref = global_median
            log_ref = global_log_median

        if is_three_dec[i]:
            val = first_pass[i]
            if ref > 0.0 and (1.0 / 3.0) <= (val / ref) <= 3.0:
                decoded[i] = val
                continue

        base = float("0." + s.replace(".", ""))
        if base <= 0.0:
            decoded[i] = 0.0
            continue

        log_base = math.log(base)
        # argmin_k |log(base * 10^k) - log(ref)| = argmin_k |log_base + k*ln(10) - log_ref|
        best_scale = 1.0
        best_dist = float("inf")
        for sc in scales:
            dist = abs(log_base + math.log(sc) - log_ref)
            if dist < best_dist:
                best_dist = dist
                best_scale = sc
        decoded[i] = base * best_scale

    return pd.Series(decoded, index=raw_series.index, dtype=float)


def _build_metadata(df: pd.DataFrame, n_raw: int, from_cache: bool = False) -> dict:
    return {
        "n_raw": int(n_raw),
        "n_dropped": int(n_raw - len(df)),
        "n_clean": int(len(df)),
        "n_clients": int(df["client"].nunique()),
        "n_servers": int(df["server"].nunique()),
        "date_min": str(df["timestamp"].min()),
        "date_max": str(df["timestamp"].max()),
        "loaded_from_cache": bool(from_cache),
        "ranges": {
            col: {"min": float(df[col].min()), "max": float(df[col].max())}
            for col in ANALYSIS_VARS_PREPROC
        },
    }


def load_and_clean_data(
    raw_csv_path: str | Path,
    clean_csv_path: Optional[str | Path] = None,
    use_clean_cache: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Carrega o CSV bruto, corrige a formatação PT-BR e remove linhas com sentinelas/NaN."""
    raw_path = Path(raw_csv_path)
    clean_path = Path(clean_csv_path) if clean_csv_path is not None else None

    if (
        use_clean_cache
        and clean_path is not None
        and clean_path.exists()
        and raw_path.exists()
        and clean_path.stat().st_mtime >= raw_path.stat().st_mtime
    ):
        df = pd.read_csv(clean_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        # Conta linhas brutas rapidamente sem parser pesado de colunas
        with raw_path.open("rb") as f:
            n_raw = max(0, sum(1 for _ in f) - 1)
        return df, _build_metadata(df, n_raw=n_raw, from_cache=True)

    df_raw = pd.read_csv(raw_path, dtype=str)
    n_raw = len(df_raw)

    df = pd.DataFrame()
    df["timestamp"] = pd.to_datetime(df_raw["timestamp"], utc=True)
    df["client"] = df_raw["client"].str.strip()
    df["server"] = df_raw["server"].str.strip()

    df["download_throughput_bps"] = _decode_throughput_series(
        df_raw["download_throughput_bps"], df["client"], df_raw["packet_loss_percent"]
    )
    df["upload_throughput_bps"] = _decode_throughput_series(
        df_raw["upload_throughput_bps"], df["client"], df_raw["packet_loss_percent"]
    )
    df["rtt_download_sec"] = _decode_rtt_series(
        df_raw["rtt_download_sec"], df["client"], df["server"]
    )
    df["rtt_upload_sec"] = _decode_rtt_series(
        df_raw["rtt_upload_sec"], df["client"], df["server"]
    )
    df["packet_loss_percent"] = _decode_packet_loss_series(
        df_raw["packet_loss_percent"]
    )

    # Remover observações inválidas (sentinelas -1 / -1.0)
    df = df.dropna(subset=CORE_VARIABLES).copy()
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Colunas derivadas convenientes para modelagem e interpretação
    df["download_throughput_mbps"] = df["download_throughput_bps"] / 1e6
    df["upload_throughput_mbps"] = df["upload_throughput_bps"] / 1e6
    df["packet_loss_frac"] = df["packet_loss_percent"] / 100.0

    if clean_path is not None:
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(clean_path, index=False)

    return df, _build_metadata(df, n_raw=n_raw, from_cache=False)
