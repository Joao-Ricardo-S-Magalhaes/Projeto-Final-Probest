"""Constantes e configurações compartilhadas entre os módulos de análise."""

SELECTED_CLIENTS: tuple[str, str] = ("client08", "client13")

ANALYSIS_VARS: list[str] = [
    "download_throughput_mbps",
    "upload_throughput_mbps",
    "rtt_download_sec",
    "rtt_upload_sec",
    "packet_loss_frac",
]

VAR_LABELS: dict[str, str] = {
    "download_throughput_mbps": "Throughput de Download (Mbps)",
    "upload_throughput_mbps": "Throughput de Upload (Mbps)",
    "rtt_download_sec": "RTT de Download (s)",
    "rtt_upload_sec": "RTT de Upload (s)",
    "packet_loss_frac": "Fração de Perda de Pacotes [0, 1]",
}

CLIENT_COLORS: dict[str, str] = {
    "client08": "#1f77b4",
    "client13": "#d95f02",
}

LOSS_FIXED_PACKETS: int = 1000
TRAIN_FRACTION: float = 0.70
ALPHA_SIGNIFICANCE: float = 0.05
