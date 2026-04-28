"""Модуль CQI/MCS и аналитики по вероятностям MCS."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from .params import ModelParams, cqi_mcs_table
from .radio_model import mean_snr_db, compute_cell_radius


def prbs_per_mcs(params: ModelParams, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Расчёт n_m = ceil(C / (e_m * w_p))."""
    tbl = cqi_mcs_table() if table is None else table.copy()
    tbl["nm"] = np.ceil(params.C_mbps / (tbl["spectral_eff"] * params.wp_mhz)).astype(int)
    return tbl


def order_stat_cdf(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Эмпирическая CDF (вспомогательная функция)."""
    sorted_vals = np.sort(values)
    return np.searchsorted(sorted_vals, x, side="right") / len(sorted_vals)


def compute_phi_analytical(params: ModelParams, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Вероятности выбора MCS через нормальное приближение для SNR по пользователю."""
    tbl = prbs_per_mcs(params, table)
    r_c = compute_cell_radius(params)
    mean_snr = mean_snr_db(0.67 * r_c, params)
    std_snr = np.sqrt(params.sigma_db**2 + 3.0)

    thr = tbl["sinr_thr_db"].to_numpy()
    cdf_vals = norm.cdf((thr - mean_snr) / std_snr)  # F_S(threshold)

    # Необусловленные вероятности выбора MCS:
    # m_i выбирается при S in [thr_i, thr_{i+1}), а для последнего m_N: S >= thr_N.
    probs_raw = np.zeros_like(thr, dtype=float)
    if len(thr) > 1:
        probs_raw[:-1] = np.maximum(cdf_vals[1:] - cdf_vals[:-1], 0.0)
    probs_raw[-1] = max(1.0 - cdf_vals[-1], 0.0)

    coverage = max(1.0 - cdf_vals[0], 1e-12)
    probs_cond = probs_raw / coverage

    tbl["phi_raw"] = probs_raw
    tbl["phi"] = probs_cond
    return tbl
