"""Монте-Карло оценивание распределения PRB."""

import numpy as np
import pandas as pd
from .params import ModelParams
from .mcs import prbs_per_mcs
from .radio_model import compute_cell_radius, mean_snr_db


def monte_carlo_pmf(params: ModelParams, table: pd.DataFrame | None = None, progress_callback=None):
    """Оценивает PMF r2 через Монте-Карло."""
    tbl = prbs_per_mcs(params, table)
    rng = np.random.default_rng(params.seed)

    r_c = compute_cell_radius(params)
    r = r_c * np.sqrt(rng.uniform(0.0, 1.0, size=params.mc_iterations))
    snr_mean = mean_snr_db(r, params)
    snr = snr_mean + rng.normal(0.0, params.sigma_db, size=params.mc_iterations)

    thr = tbl["sinr_thr_db"].to_numpy()
    nm = tbl["nm"].to_numpy()

    idx = np.searchsorted(thr, snr, side="right") - 1
    valid = idx >= 0
    chosen_nm = np.zeros_like(idx, dtype=int)
    chosen_nm[valid] = nm[idx[valid]]

    if progress_callback:
        progress_callback(1.0)

    series = pd.Series(chosen_nm[chosen_nm > 0], name="r2")
    pmf = series.value_counts(normalize=True).sort_index().reset_index()
    pmf.columns = ["nm", "pmf"]
    coverage = float(valid.mean())
    return pmf, coverage
