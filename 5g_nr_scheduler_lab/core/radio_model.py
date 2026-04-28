"""Радиомодель для оценивания покрытия и SNR."""

import numpy as np
from .params import ModelParams


def path_loss_db(distance_m: np.ndarray | float, params: ModelParams) -> np.ndarray:
    """Логарифмические потери на трассе."""
    d = np.maximum(np.asarray(distance_m, dtype=float), 1.0)
    return 32.4 + 20 * np.log10(params.fc_ghz * 1000) + 10 * params.zeta * np.log10(d / 1000)


def mean_snr_db(distance_m: np.ndarray | float, params: ModelParams) -> np.ndarray:
    """Средний SNR в точке на расстоянии distance_m."""
    pl = path_loss_db(distance_m, params)
    noise_dbm = params.N0_dBmHz + 10 * np.log10(params.B_mhz * 1e6)
    return params.PT_dBm + params.GA_dB + params.GU_dB - pl - noise_dbm - params.sigma_M_db


def compute_cell_radius(params: ModelParams) -> float:
    """Радиус соты как расстояние, где mean_snr достигает Smin."""
    low, high = 1.0, 5000.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        if mean_snr_db(mid, params) >= params.Smin_dB:
            low = mid
        else:
            high = mid
    return low


def total_prbs(params: ModelParams) -> int:
    """Количество доступных PRB в PDSCH."""
    return max(1, int(np.floor(params.B_mhz / params.wp_mhz)))


def setup_regions(params: ModelParams, points: int = 300):
    """Сетка расстояний и средний SNR для визуализации."""
    r_c = compute_cell_radius(params)
    r = np.linspace(1.0, r_c, points)
    return r, mean_snr_db(r, params)
