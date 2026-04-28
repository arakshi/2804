"""Сравнительный блок для sequential allocation (по табличным данным статьи)."""

from pathlib import Path
import pandas as pd


def load_reference_table(path: str | Path) -> pd.DataFrame:
    """Загрузка табличных данных (Table III) для sequential/non-sequential."""
    df = pd.read_csv(path)
    required = {"B_MHz", "Mean_nSeq", "SD_nSeq", "Mean_Seq", "SD_Seq"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В reference-таблице отсутствуют столбцы: {missing}")
    return df.sort_values("B_MHz").reset_index(drop=True)
