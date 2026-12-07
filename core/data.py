"""OULAD data: decoding, feature definitions, templates and batch validation.

processed_oulad.csv stores most categorical columns as alphabetical label codes. The codes
were checked against the published OULAD category counts (e.g. region 6 = Scotland, 3,446
students; final_result 2 = Pass, 12,361 students). No Streamlit imports here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_FILE = DATA_DIR / "processed_oulad.csv"
LEGACY_DIR = DATA_DIR / "legacy"

RESULTS = ["Distinction", "Fail", "Pass", "Withdrawn"]      # label codes 0..3 (alphabetical)
AT_RISK = ("Fail", "Withdrawn")
RESULT_COLORS = {"Distinction": "#1B7F5B", "Pass": "#58B368", "Fail": "#E08A2E", "Withdrawn": "#C8423B"}

DECODE = {
    "gender": ["F", "M"],
    "region": [
        "East Anglian Region", "East Midlands Region", "Ireland", "London Region", "North Region",
        "North Western Region", "Scotland", "South East Region", "South Region", "South West Region",
        "Wales", "West Midlands Region", "Yorkshire Region",
    ],
    "highest_education": [
        "A Level or Equivalent", "HE Qualification", "Lower Than A Level", "No Formal quals",
        "Post Graduate Qualification",
    ],
    "imd_band": ["Unknown", "0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%",
                 "70-80%", "80-90%", "90-100%"],
    "age_band": ["0-35", "35-55", "55<="],
    "disability": ["N", "Y"],
}

CATEGORICAL = ["code_module", "code_presentation", "gender", "region", "highest_education",
               "imd_band", "age_band", "disability"]
NUMERIC = ["num_of_prev_attempts", "studied_credits", "total_clicks", "avg_assessment_score"]
FEATURES = CATEGORICAL + NUMERIC
SENSITIVE = ["gender", "region", "imd_band", "age_band", "disability"]

OPTIONS = {
    "code_module": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"],
    "code_presentation": ["2013B", "2013J", "2014B", "2014J"],
    **DECODE,
}
NUM_LIMITS = {
    "num_of_prev_attempts": (0, 10),
    "studied_credits": (0, 700),
    "total_clicks": (0, 50000),
    "avg_assessment_score": (0.0, 100.0),
}
ID_COLUMNS = ("student_id", "id_student", "name", "student")


class DataError(ValueError):
    pass


def load_dataset(path: Path = DATA_FILE) -> pd.DataFrame:
    """Return the dataset with readable category labels and a text 'final_result'."""
    raw = pd.read_csv(path)
    df = raw.copy()
    for col, labels in DECODE.items():
        df[col] = df[col].astype(int).map(dict(enumerate(labels)))
    df["final_result"] = df["final_result"].astype(int).map(dict(enumerate(RESULTS)))
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES + ["final_result"]).reset_index(drop=True)
    df["at_risk"] = df["final_result"].isin(AT_RISK)
    return df


def reference_profile(df: pd.DataFrame) -> dict:
    """A 'typical student': most common category and median numbers. Used for explanations."""
    ref = {c: df[c].mode().iloc[0] for c in CATEGORICAL}
    ref.update({c: float(df[c].median()) for c in NUMERIC})
    return ref


def template(n_example_rows: int = 2) -> pd.DataFrame:
    rows = [
        {"student_id": "S001", "code_module": "BBB", "code_presentation": "2014J", "gender": "F",
         "region": "London Region", "highest_education": "A Level or Equivalent", "imd_band": "30-40%",
         "age_band": "0-35", "disability": "N", "num_of_prev_attempts": 0, "studied_credits": 60,
         "total_clicks": 1450, "avg_assessment_score": 78.0},
        {"student_id": "S002", "code_module": "FFF", "code_presentation": "2014J", "gender": "M",
         "region": "Scotland", "highest_education": "Lower Than A Level", "imd_band": "10-20%",
         "age_band": "35-55", "disability": "Y", "num_of_prev_attempts": 1, "studied_credits": 120,
         "total_clicks": 140, "avg_assessment_score": 52.5},
    ]
    return pd.DataFrame(rows[:n_example_rows])


def _norm(s) -> str:
    return str(s).strip().lower().replace("%", "").replace(" ", "")


def _match_option(value, options: list[str]) -> Optional[str]:
    if pd.isna(value):
        return None
    v = _norm(value)
    for opt in options:
        if _norm(opt) == v:
            return opt
    # forgiving: "London" -> "London Region", "Post Graduate" -> "Post Graduate Qualification"
    starts = [opt for opt in options if _norm(opt).startswith(v) and len(v) >= 3]
    if len(starts) == 1:
        return starts[0]
    # common aliases
    aliases = {"male": "M", "female": "F", "yes": "Y", "no": "N", "unknown": "Unknown", "": "Unknown"}
    if v in aliases and aliases[v] in options:
        return aliases[v]
    return None


def validate_batch(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict], Optional[str]]:
    """Clean an uploaded class file.

    Returns (clean_rows, problems, id_column). clean_rows keeps only valid rows (original row
    numbers in column 'row'); problems lists {'row', 'column', 'value', 'issue'}.
    """
    if df is None or df.empty:
        raise DataError("The file has no rows.")
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    rename = {lower[f.lower()]: f for f in FEATURES if f.lower() in lower}
    df = df.rename(columns=rename)
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise DataError("Missing columns: " + ", ".join(missing))
    id_col = next((lower[c] for c in ID_COLUMNS if c in lower), None)

    problems: list[dict] = []
    bad_rows: set[int] = set()
    out = pd.DataFrame(index=df.index)
    out["row"] = df.index + 2  # +1 header, +1 for 1-based rows as seen in Excel
    if id_col:
        out["student_id"] = df[id_col].astype(str)
    for col in CATEGORICAL:
        matched = df[col].map(lambda v, c=col: _match_option(v, OPTIONS[c]))
        if col == "imd_band":
            matched = matched.fillna("Unknown")
        for i in df.index[matched.isna()]:
            problems.append({"row": int(i) + 2, "column": col, "value": str(df.at[i, col]),
                             "issue": "not one of: " + ", ".join(OPTIONS[col])})
            bad_rows.add(i)
        out[col] = matched
    for col in NUMERIC:
        vals = pd.to_numeric(df[col], errors="coerce")
        lo, hi = NUM_LIMITS[col]
        bad = vals.isna() | (vals < lo) | (vals > hi)
        for i in df.index[bad]:
            problems.append({"row": int(i) + 2, "column": col, "value": str(df.at[i, col]),
                             "issue": f"must be a number between {lo} and {hi}"})
            bad_rows.add(i)
        out[col] = vals
    clean = out.drop(index=list(bad_rows)).reset_index(drop=True)
    return clean, problems, id_col


def sample_class(df: pd.DataFrame, idx: np.ndarray, n: int = 40, seed: int = 7) -> pd.DataFrame:
    """A demo 'class' drawn from held-out test students (never seen in training)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
    s = df.loc[pick, FEATURES].copy().reset_index(drop=True)
    s.insert(0, "student_id", [f"T{i + 1:03d}" for i in range(len(s))])
    return s
