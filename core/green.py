"""Green-AI estimates (SDG 13): energy and CO2 for training. No Streamlit imports.

Estimate = training time x assumed average power draw x grid carbon intensity. These are rough,
documented estimates (not metered), and every assumption is adjustable in the UI.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import LEGACY_DIR

DEFAULT_WATTS = 30.0
GRID_PRESETS = {           # approximate grid carbon intensity, g CO2 per kWh
    "India": 710.0,
    "World average": 480.0,
    "UK": 200.0,
    "Custom": None,
}


def estimate(seconds: float, watts: float, grams_per_kwh: float) -> tuple[float, float]:
    kwh = seconds * watts / 3_600_000.0
    return kwh, kwh * grams_per_kwh


def model_footprints(bundle, watts: float, grams_per_kwh: float) -> pd.DataFrame:
    rows = []
    for r in bundle.results.values():
        kwh, g = estimate(r.train_seconds, watts, grams_per_kwh)
        rows.append({"Model": r.name, "Train (s)": round(r.train_seconds, 2), "Energy (Wh)": kwh * 1000,
                     "CO₂ (mg)": g * 1000, "Model size (MB)": r.size_bytes / 1e6,
                     "Balanced acc.": r.metrics["balanced_accuracy"],
                     "Balanced acc. per mg CO₂": r.metrics["balanced_accuracy"] / max(g * 1000, 1e-9)})
    return pd.DataFrame(rows)


def legacy_logs(folder: Path = LEGACY_DIR) -> pd.DataFrame:
    """CodeCarbon logs from the previous EduChampion version (includes the dropped LSTM)."""
    try:
        return pd.concat([pd.read_csv(folder / "agent2_carbon_log.csv"),
                          pd.read_csv(folder / "agent3_carbon_log.csv")], ignore_index=True)
    except (FileNotFoundError, pd.errors.ParserError):
        return pd.DataFrame()


def legacy_metrics(folder: Path = LEGACY_DIR) -> pd.DataFrame:
    try:
        return pd.read_csv(folder / "all_model_comparison.csv")
    except (FileNotFoundError, pd.errors.ParserError):
        return pd.DataFrame()
