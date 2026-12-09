"""Testes unitários para decodificação e limpeza de dados (src/preprocessing.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import (
    _decode_packet_loss_series,
    load_and_clean_data,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "data" / "ndt_tests_corrigido.csv"


def test_decode_packet_loss_edge_cases():
    raw = pd.Series(["-1.0", "0.0", "82.259.725.165.313", "2.615.275.445.884.680", ""])
    res = _decode_packet_loss_series(raw)
    assert np.isnan(res.iloc[0])
    assert res.iloc[1] == 0.0
    assert np.isclose(res.iloc[2], 0.0082259725165313, rtol=1e-12)
    assert np.isclose(res.iloc[3], 0.261527544588468, rtol=1e-12)
    assert np.isnan(res.iloc[4])


def test_load_and_clean_preserves_invariants_and_exact_floats(tmp_path: Path):
    # Subconjunto sintético com sentinelas e floats exatos preservados
    mini_csv = tmp_path / "mini.csv"
    clean_csv = tmp_path / "mini_clean.csv"
    mini_csv.write_text(
        "\n".join(
            [
                "timestamp,download_throughput_bps,rtt_download_sec,upload_throughput_bps,rtt_upload_sec,packet_loss_percent,client,server",
                "2025-08-01 00:00:00 +0000,-1.0,10,5.000.000.000.000.000,10,0.0,client01,server01",
                "2025-08-01 00:01:00 +0000,8.000.000.000.000.000,0.01,180262572.8,0.12,0.0,client01,server01",
                "2025-08-01 00:02:00 +0000,9.000.000.000.000.000,10.000,7.000.000.000.000.000,120.000,2.500.000.000.000.000,client01,server01",
            ]
        ),
        encoding="utf-8",
    )
    df, meta = load_and_clean_data(mini_csv, clean_csv, use_clean_cache=False)
    assert meta["n_raw"] == 3
    assert meta["n_dropped"] == 1
    assert meta["n_clean"] == 2
    assert np.isclose(df.loc[0, "upload_throughput_bps"], 180262572.8)
    assert np.isclose(df.loc[0, "rtt_download_sec"], 0.01)
    assert np.isclose(df.loc[0, "rtt_upload_sec"], 0.12)
    assert np.isclose(df.loc[1, "packet_loss_frac"], 0.0025)

    # Recarregamento via cache
    df_cached, meta_cached = load_and_clean_data(mini_csv, clean_csv, use_clean_cache=True)
    assert meta_cached["loaded_from_cache"] is True
    assert len(df_cached) == len(df)


def test_full_dataset_decoding_invariants():
    df, meta = load_and_clean_data(RAW_CSV, clean_csv_path=None)
    assert meta["n_raw"] == 7087
    assert meta["n_dropped"] == 7
    assert meta["n_clean"] == 7080
    assert 100.0 <= df["download_throughput_mbps"].min() <= 101.0
    assert 1400.0 <= df["download_throughput_mbps"].max() <= 1500.0
    assert 0.001 <= df["rtt_download_sec"].min() <= 0.002
    assert df["rtt_download_sec"].max() < 0.5
    assert 0.0 <= df["packet_loss_frac"].min()
    assert df["packet_loss_frac"].max() < 0.10
    assert np.isclose(
        df.loc[df["client"] == "client05", "download_throughput_mbps"].median(),
        995.81814,
        atol=0.05,
    )
    assert np.isclose(
        df.loc[df["client"] == "client11", "download_throughput_mbps"].median(),
        750.52120,
        atol=0.05,
    )
