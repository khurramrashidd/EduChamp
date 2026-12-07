"""Fairness checks across student groups (SDG 10). No Streamlit imports."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import AT_RISK
from .models import FLAG_THRESHOLD, Bundle

GROUP_ATTRIBUTES = ["imd_band", "disability", "gender", "age_band", "region", "highest_education",
                    "code_module"]
GAP_WARNING = 0.10  # 10 percentage points


def group_table(bundle: Bundle, key: str, attribute: str, min_students: int = 30) -> pd.DataFrame:
    r = bundle.results[key]
    test = bundle.df.loc[bundle.test_idx]
    true_risk = test["final_result"].isin(AT_RISK).to_numpy()
    flagged = r.risk >= FLAG_THRESHOLD
    correct = r.y_pred == test["final_result"].to_numpy()
    rows = []
    for g, idx in test.groupby(attribute).indices.items():
        n = len(idx)
        if n < min_students:
            continue
        tr, fl = true_risk[idx], flagged[idx]
        pos, neg = tr.sum(), (~tr).sum()
        rows.append({
            "Group": str(g), "Students": n,
            "Actual at-risk": tr.mean(),
            "Flagged at-risk": fl.mean(),
            "Caught (recall)": (tr & fl).sum() / pos if pos else np.nan,
            "False alarms": (~tr & fl).sum() / neg if neg else np.nan,
            "Accuracy": correct[idx].mean(),
        })
    df = pd.DataFrame(rows)
    order = sorted(df["Group"], key=_sort_key) if len(df) else []
    return df.set_index("Group").loc[order].reset_index()


def _sort_key(g: str):
    # numeric bands first in natural order, "Unknown" last
    head = g.split("-")[0].replace("%", "").replace("<=", "")
    return (g == "Unknown", float(head) if head.replace(".", "").isdigit() else 999, g)


def gaps(table: pd.DataFrame) -> dict:
    out = {}
    for col in ["Caught (recall)", "False alarms", "Accuracy", "Flagged at-risk"]:
        s = table[col].dropna()
        out[col] = float(s.max() - s.min()) if len(s) > 1 else 0.0
    return out
