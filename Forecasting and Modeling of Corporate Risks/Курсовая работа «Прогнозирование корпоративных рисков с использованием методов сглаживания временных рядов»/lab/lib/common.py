"""Пути, сохранение результатов и единый стиль графиков."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
(ROOT / ".cache").mkdir(exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
RAW = ROOT / "data" / "2-1-ishodnye"
PREPARED = ROOT / "data" / "2-1-podgotovlennye"
RESULTS = ROOT / "results"
STAGES = {
    "2-1": "2-1-podgotovka-dannyh",
    "2-2": "2-2-sglazhivanie",
    "2-3": "2-3-prognozirovanie",
    "2-4": "2-4-sravnenie-metodov",
}
COLORS = ["#167D8D", "#DE7545", "#6357A5", "#467F52", "#B75876",
          "#AF8427", "#476FAD", "#735F54", "#8B6FA1", "#589A8D", "#646C79"]


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlepad": 16,
        "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#AAB5BF", "axes.labelcolor": "#243444",
        "text.color": "#243444", "xtick.color": "#596A7A", "ytick.color": "#596A7A",
        "axes.grid": True, "grid.color": "#E5EAF0", "grid.linewidth": 0.7,
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "legend.frameon": False, "legend.fontsize": 9,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "savefig.facecolor": "white", "svg.fonttype": "none", "svg.hashsalt": "sber-coursework",
    })


def stage_dir(stage):
    path = RESULTS / STAGES[stage]
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_csv(frame, path):
    """UTF-8 с BOM читается и Python, и редакторами таблиц; точность не округляем."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


def write_text(path, text):
    Path(path).write_text(text.strip() + "\n", encoding="utf-8")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def save_figure(fig, directory, name):
    """PNG для Word и SVG для редактирования без потери качества."""
    fig.savefig(directory / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(directory / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def monthly():
    path = PREPARED / "2-1-mesyachnaya-volatilnost.csv"
    if not path.exists():
        raise FileNotFoundError("Сначала запустите 2-1-podgotovka-dannyh.py или main.py")
    return pd.read_csv(path, parse_dates=["month"])


def markdown_table(frame, digits=3):
    def fmt(x):
        if pd.isna(x): return "—"
        if isinstance(x, (float, np.floating)): return f"{x:.{digits}f}"
        return str(x).replace("|", "/").replace("\n", " ")
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines += ["| " + " | ".join(fmt(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Нельзя оценивать несопоставимые или нечисловые ряды")
    error = actual - predicted
    denom = np.sum((actual - actual.mean()) ** 2)
    return {"n": len(actual), "MAE": float(np.abs(error).mean()),
            "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAPE": float(np.mean(np.abs(error / actual)) * 100) if np.all(np.abs(actual) > 1e-12) else None,
            "R2": float(1 - np.sum(error ** 2) / denom) if denom > 1e-12 else None,
            "bias_pred_minus_actual": float(-error.mean()),
            "negative_predictions": int(np.sum(predicted < 0))}
