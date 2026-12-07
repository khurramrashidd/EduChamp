"""Training, prediction, risk scores and explanations (no Streamlit imports)."""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import AT_RISK, CATEGORICAL, FEATURES, NUMERIC, RESULTS, SENSITIVE, reference_profile

MODEL_NAMES = {
    "hgb": "Gradient Boosting",
    "rf": "Random Forest",
    "lr": "Logistic Regression",
    "dt": "Decision Tree",
}
DEFAULT_MODEL = "hgb"
FLAG_THRESHOLD = 0.5               # risk >= 50% counts as "flagged at risk" in metrics
LEVELS = ((0.65, "High"), (0.35, "Medium"), (0.0, "Low"))


def _classifier(key: str, seed: int):
    if key == "hgb":
        return HistGradientBoostingClassifier(random_state=seed)
    if key == "rf":
        return RandomForestClassifier(n_estimators=120, min_samples_leaf=15, max_depth=16, n_jobs=-1,
                                      random_state=seed)
    if key == "lr":
        return LogisticRegression(max_iter=2000)
    if key == "dt":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=seed)
    raise ValueError(key)


def features_for(mode: str) -> list[str]:
    return [f for f in FEATURES if f not in SENSITIVE] if mode == "fair" else list(FEATURES)


def build_pipeline(key: str, features: list[str], seed: int = 42) -> Pipeline:
    cats = [c for c in CATEGORICAL if c in features]
    nums = [c for c in NUMERIC if c in features]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("num", StandardScaler(), nums),
    ])
    return Pipeline([("pre", pre), ("clf", _classifier(key, seed))])


def risk_from_proba(proba: np.ndarray, classes) -> np.ndarray:
    cols = [list(classes).index(c) for c in AT_RISK]
    return proba[:, cols].sum(axis=1)


def risk_level(r: float) -> str:
    for cut, name in LEVELS:
        if r >= cut:
            return name
    return "Low"


@dataclass
class ModelResult:
    key: str
    pipeline: Pipeline
    train_seconds: float
    y_pred: np.ndarray
    proba: np.ndarray
    risk: np.ndarray
    metrics: dict
    cm: np.ndarray
    per_class: list[dict]
    size_bytes: int

    @property
    def name(self) -> str:
        return MODEL_NAMES[self.key]


@dataclass
class Bundle:
    mode: str
    features: list[str]
    df: pd.DataFrame
    train_idx: np.ndarray
    test_idx: np.ndarray
    results: dict[str, ModelResult]
    reference: dict
    created: float = field(default_factory=time.time)

    @property
    def y_test(self) -> np.ndarray:
        return self.df.loc[self.test_idx, "final_result"].to_numpy()

    @property
    def best_key(self) -> str:
        return max(self.results, key=lambda k: self.results[k].metrics["balanced_accuracy"])

    def table(self) -> pd.DataFrame:
        rows = []
        for k, r in self.results.items():
            m = r.metrics
            rows.append({"key": k, "Model": r.name, "Accuracy": m["accuracy"], "Balanced acc.": m["balanced_accuracy"],
                         "Macro F1": m["f1_macro"], "At-risk recall": m["risk_recall"],
                         "At-risk precision": m["risk_precision"], "At-risk accuracy": m["risk_accuracy"],
                         "Train (s)": round(r.train_seconds, 2)})
        return pd.DataFrame(rows).sort_values("Balanced acc.", ascending=False).reset_index(drop=True)


def split_indices(df: pd.DataFrame, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """80/20 split, stratified by result and grouped by student (no student in both sets)."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(df[FEATURES], df["final_result"], df["id_student"]))
    return df.index.to_numpy()[tr], df.index.to_numpy()[te]


def evaluate(y_true, y_pred, risk) -> tuple[dict, np.ndarray, list[dict]]:
    true_risk = np.isin(y_true, AT_RISK)
    flagged = risk >= FLAG_THRESHOLD
    tp = int((true_risk & flagged).sum())
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "risk_recall": round(tp / max(int(true_risk.sum()), 1), 4),
        "risk_precision": round(tp / max(int(flagged.sum()), 1), 4),
        "risk_accuracy": round(float((true_risk == flagged).mean()), 4),
    }
    cm = confusion_matrix(y_true, y_pred, labels=RESULTS)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=RESULTS, zero_division=0)
    per_class = [{"Result": c, "Precision": round(float(p[i]), 3), "Recall": round(float(r[i]), 3),
                  "F1": round(float(f[i]), 3), "Students": int(s[i])} for i, c in enumerate(RESULTS)]
    return metrics, cm, per_class


def train_all(df: pd.DataFrame, mode: str = "all", seed: int = 42, keys=None) -> Bundle:
    features = features_for(mode)
    tr, te = split_indices(df, seed)
    X_tr, y_tr = df.loc[tr, features], df.loc[tr, "final_result"]
    X_te, y_te = df.loc[te, features], df.loc[te, "final_result"].to_numpy()
    results = {}
    for key in keys or MODEL_NAMES:
        pipe = build_pipeline(key, features, seed)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        secs = time.perf_counter() - t0
        proba = pipe.predict_proba(X_te)
        classes = pipe.classes_
        y_pred = classes[proba.argmax(1)]
        risk = risk_from_proba(proba, classes)
        metrics, cm, per_class = evaluate(y_te, y_pred, risk)
        results[key] = ModelResult(key, pipe, secs, y_pred, proba, risk, metrics, cm, per_class,
                                   len(pickle.dumps(pipe)))
    return Bundle(mode, features, df, tr, te, results, reference_profile(df.loc[tr]))


# ---------------------------------------------------------------- prediction
def predict_frame(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    proba = pipe.predict_proba(X[_input_cols(pipe)])
    classes = list(pipe.classes_)
    out = pd.DataFrame(proba, columns=[f"P({c})" for c in classes], index=X.index)
    out.insert(0, "Predicted result", np.asarray(classes)[proba.argmax(1)])
    risk = risk_from_proba(proba, classes)
    out.insert(1, "Risk", risk)
    out.insert(2, "Risk level", [risk_level(r) for r in risk])
    return out


def _input_cols(pipe: Pipeline) -> list[str]:
    pre = pipe.named_steps["pre"]
    return [c for _, _, cols in pre.transformers for c in cols]


def explain(pipe: Pipeline, rows: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """For each student and feature: how much the risk changes if that one feature were 'typical'.

    Returns long table: idx, feature, value, typical, effect (risk points, + means raises risk).
    """
    cols = _input_cols(pipe)
    rows = rows[cols].reset_index(drop=True)
    variants = [rows]
    for f in cols:
        v = rows.copy()
        v[f] = reference[f]
        variants.append(v)
    big = pd.concat(variants, ignore_index=True)
    risk = risk_from_proba(pipe.predict_proba(big), pipe.classes_).reshape(len(cols) + 1, len(rows))
    base = risk[0]
    recs = []
    for j, f in enumerate(cols):
        eff = base - risk[j + 1]
        for i in range(len(rows)):
            recs.append({"idx": i, "feature": f, "value": rows.at[i, f], "typical": reference[f],
                         "effect": float(eff[i])})
    out = pd.DataFrame(recs)
    out["abs"] = out["effect"].abs()
    return out.sort_values(["idx", "abs"], ascending=[True, False]).drop(columns="abs").reset_index(drop=True)


def what_if_curve(pipe: Pipeline, row: dict, feature: str, values) -> np.ndarray:
    X = pd.DataFrame([row] * len(values))
    X[feature] = list(values)
    return risk_from_proba(pipe.predict_proba(X[_input_cols(pipe)]), pipe.classes_)


def average_curve(pipe: Pipeline, X: pd.DataFrame, feature: str, values) -> np.ndarray:
    """Average predicted risk across students when one feature is set to each value (partial dependence)."""
    cols = _input_cols(pipe)
    base = X[cols]
    parts = []
    for v in values:
        b = base.copy()
        b[feature] = v
        parts.append(b)
    big = pd.concat(parts, ignore_index=True)
    risk = risk_from_proba(pipe.predict_proba(big), pipe.classes_)
    return risk.reshape(len(values), len(base)).mean(axis=1)


def global_importance(bundle: Bundle, key: str, n: int = 2000, repeats: int = 3, seed: int = 0) -> pd.DataFrame:
    """Permutation importance on held-out students: drop in balanced accuracy when a column is shuffled."""
    pipe = bundle.results[key].pipeline
    rng = np.random.default_rng(seed)
    idx = rng.choice(bundle.test_idx, size=min(n, len(bundle.test_idx)), replace=False)
    X = bundle.df.loc[idx, bundle.features]
    y = bundle.df.loc[idx, "final_result"]
    imp = permutation_importance(pipe, X, y, scoring="balanced_accuracy", n_repeats=repeats,
                                 random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": bundle.features, "importance": imp.importances_mean,
                          "std": imp.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))
