"""Параметры модели планировщика 5G NR."""

from dataclasses import dataclass, asdict
from typing import Dict, List
import pandas as pd


@dataclass
class ModelParams:
    """Контейнер параметров радиомодели и нагрузки."""

    fc_ghz: float = 28.0
    hA_m: float = 10.0
    hU_m: float = 1.5
    B_mhz: float = 100.0
    sigma_db: float = 4.0
    zeta: float = 3.19
    C_mbps: float = 15.0
    PT_dBm: float = 33.0
    N0_dBmHz: float = -174.0
    sigma_M_db: float = 4.0
    GA_dB: float = 15.98
    GU_dB: float = 3.72
    Smin_dB: float = -9.478
    wp_mhz: float = 1.44
    K: int = 300
    mc_iterations: int = 100_000
    seed: int = 42


def get_params() -> ModelParams:
    """Возвращает параметры по умолчанию для расчётов."""
    return ModelParams()


def cqi_mcs_table() -> pd.DataFrame:
    """Базовая таблица CQI-MCS-SINR (демонстрационная, совместимая с 5G NR)."""
    data: List[Dict[str, float]] = [
        {"CQI": 1, "MCS": 0, "spectral_eff": 0.1523, "sinr_thr_db": -6.7},
        {"CQI": 2, "MCS": 2, "spectral_eff": 0.3770, "sinr_thr_db": -4.7},
        {"CQI": 3, "MCS": 4, "spectral_eff": 0.8770, "sinr_thr_db": -2.3},
        {"CQI": 4, "MCS": 6, "spectral_eff": 1.4766, "sinr_thr_db": 0.2},
        {"CQI": 5, "MCS": 8, "spectral_eff": 1.9141, "sinr_thr_db": 2.4},
        {"CQI": 6, "MCS": 10, "spectral_eff": 2.4063, "sinr_thr_db": 4.3},
        {"CQI": 7, "MCS": 12, "spectral_eff": 2.7305, "sinr_thr_db": 5.9},
        {"CQI": 8, "MCS": 14, "spectral_eff": 3.3223, "sinr_thr_db": 8.1},
        {"CQI": 9, "MCS": 16, "spectral_eff": 3.9023, "sinr_thr_db": 10.3},
        {"CQI": 10, "MCS": 18, "spectral_eff": 4.5234, "sinr_thr_db": 11.7},
        {"CQI": 11, "MCS": 20, "spectral_eff": 5.1152, "sinr_thr_db": 14.1},
        {"CQI": 12, "MCS": 22, "spectral_eff": 5.5547, "sinr_thr_db": 16.3},
        {"CQI": 13, "MCS": 24, "spectral_eff": 6.2266, "sinr_thr_db": 18.7},
        {"CQI": 14, "MCS": 26, "spectral_eff": 6.9141, "sinr_thr_db": 21.0},
        {"CQI": 15, "MCS": 28, "spectral_eff": 7.4063, "sinr_thr_db": 22.7},
    ]
    return pd.DataFrame(data)


def params_to_dict(params: ModelParams) -> Dict:
    """Преобразует dataclass параметров в словарь."""
    return asdict(params)
