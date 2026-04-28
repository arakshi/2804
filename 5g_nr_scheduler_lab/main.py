"""Точка входа для запуска Streamlit из PyCharm одной командой."""

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    app = root / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.headless=true", "--browser.gatherUsageStats=false"]
    raise SystemExit(subprocess.call(cmd, cwd=root))
