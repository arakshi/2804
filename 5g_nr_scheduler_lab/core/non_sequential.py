"""Аналитическая модель non-sequential PRB allocation."""

import numpy as np
import pandas as pd
from .params import ModelParams
from .mcs import compute_phi_analytical
from .pdcch import compute_r1_pdcch
from .radio_model import total_prbs


def build_pmf_r2(params: ModelParams, table: pd.DataFrame | None = None):
    """Строит PMF распределения потребности в r2 (PDSCH PRB)."""
    tbl = compute_phi_analytical(params, table)
    grouped = tbl.groupby("nm", as_index=False)["phi"].sum().sort_values("nm")
    r2_vals = grouped["nm"].to_numpy(dtype=int)
    probs = grouped["phi"].to_numpy(dtype=float)
    probs = probs / probs.sum()
    coverage = float((r2_vals <= total_prbs(params)).dot(probs))
    return grouped.rename(columns={"phi": "pmf"}), coverage, tbl


def joint_pmf(params: ModelParams, pmf_r2: pd.DataFrame):
    """Совместное распределение p(r1, r2) для ресурсной модели r=(r1,r2)."""
    r1 = compute_r1_pdcch(params)
    out = pmf_r2.copy()
    out.insert(0, "r1", r1)
    out.rename(columns={"nm": "r2"}, inplace=True)
    out["joint_pmf"] = out["pmf"]
    return out
