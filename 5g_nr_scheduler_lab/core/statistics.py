"""Статистики и визуализация результатов."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def pmf_stats(pmf_df: pd.DataFrame) -> dict:
    """Среднее и стандартное отклонение дискретного распределения."""
    x = pmf_df["nm"].to_numpy(float)
    p = pmf_df["pmf"].to_numpy(float)
    p = p / p.sum()
    mean = float(np.sum(x * p))
    var = float(np.sum((x - mean) ** 2 * p))
    return {"mean": mean, "std": np.sqrt(var)}


def plot_fig6_reproduction(pmf_80: pd.DataFrame, pmf_120: pd.DataFrame):
    """Реплика графика распределения PRB для двух полос (аналог Fig. 6)."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)
    ax.plot(pmf_80["nm"], pmf_80["pmf"], marker="o", label="B = 80 МГц")
    ax.plot(pmf_120["nm"], pmf_120["pmf"], marker="s", label="B = 120 МГц")
    ax.set_title("Распределение вероятностей потребности в PRB (non-sequential)", fontsize=14)
    ax.set_xlabel("Требуемые PRB (r2)", fontsize=12)
    ax.set_ylabel("Вероятность", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    fig.tight_layout()
    return fig


def plot_pmf_comparison(pmf_analytical: pd.DataFrame, pmf_mc: pd.DataFrame):
    """Сравнение аналитического PMF и Монте-Карло PMF."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)
    ax.bar(pmf_analytical["nm"] - 0.2, pmf_analytical["pmf"], width=0.4, label="Аналитика", alpha=0.8)
    ax.bar(pmf_mc["nm"] + 0.2, pmf_mc["pmf"], width=0.4, label="Монте-Карло", alpha=0.8)
    ax.set_title("Сравнение распределений r2", fontsize=14)
    ax.set_xlabel("Требуемые PRB (r2)", fontsize=12)
    ax.set_ylabel("Вероятность", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    fig.tight_layout()
    return fig


def save_figure(fig, path: str | Path):
    """Сохраняет matplotlib-график в PNG 300 DPI."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
