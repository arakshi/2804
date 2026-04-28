"""Экспорт таблиц, графиков и отчётов."""

from pathlib import Path
import pandas as pd


def export_tables_csv_excel(tables: dict[str, pd.DataFrame], out_dir: str | Path):
    """Сохраняет словарь таблиц в CSV и XLSX."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    xlsx = out / "tables_export.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        for name, df in tables.items():
            df.to_csv(out / f"{name}.csv", index=False)
            df.to_excel(writer, sheet_name=name[:31], index=False)
    return xlsx


def export_html_report(html: str, out_file: str | Path):
    """Сохраняет HTML-отчёт."""
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def export_text_report(text: str, out_file: str | Path):
    """Сохраняет текстовый (MD/TXT) отчёт."""
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
