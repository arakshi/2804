"""Моделирование ресурса PDCCH (r1)."""

from .params import ModelParams


def compute_r1_pdcch(params: ModelParams) -> int:
    """Оценка фиксированного r1 на сигнализацию для одной сессии UE."""
    if params.K <= 0:
        raise ValueError("Параметр K должен быть положительным.")
    return 1 if params.K <= 300 else 2
