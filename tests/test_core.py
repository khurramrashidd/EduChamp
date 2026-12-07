"""Core logic: decoding, training, risk, explanations, fairness, green estimates, reports, i18n."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import data, fairness, green, i18n, models, report

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def df():
    return data.load_dataset()


@pytest.fixture(scope="module")
def bundle(df):
    return models.train_all(df)


def test_decoding_matches_published_counts(df):
    counts = df["final_result"].value_counts().to_dict()
    assert counts == {"Pass": 12361, "Withdrawn": 10156, "Fail": 7052, "Distinction": 3024}
    assert df["region"].value_counts()["Scotland"] == 3446
    assert df["imd_band"].value_counts()["Unknown"] == 1111
    assert df["highest_education"].value_counts()["Post Graduate Qualification"] == 313
    assert set(df["gender"]) == {"F", "M"}
    for col, opts in data.OPTIONS.items():
        assert set(df[col]) <= set(opts), col


def test_no_student_in_both_sets(bundle):
    tr = set(bundle.df.loc[bundle.train_idx, "id_student"])
    te = set(bundle.df.loc[bundle.test_idx, "id_student"])
    assert not tr & te
    assert 0.15 < len(bundle.test_idx) / len(bundle.df) < 0.25


def test_models_are_useful(bundle):
    for key, r in bundle.results.items():
        assert r.metrics["accuracy"] > 0.55, key
        assert r.metrics["risk_accuracy"] > 0.78, key
        assert list(r.pipeline.classes_) == data.RESULTS
    assert bundle.results["rf"].size_bytes < 25e6


def test_labels_follow_the_data(bundle):
    """Old bug: label 2 (Pass) was shown as Withdrawn. A strong, engaged student must come out Pass/Distinction."""
    pipe = bundle.results["hgb"].pipeline
    strong = dict(data.template(1).iloc[0].drop("student_id"), total_clicks=4000, avg_assessment_score=92.0)
    weak = dict(strong, total_clicks=20, avg_assessment_score=15.0)
    p = models.predict_frame(pipe, pd.DataFrame([strong, weak]))
    assert p.iloc[0]["Predicted result"] in ("Pass", "Distinction")
    assert p.iloc[1]["Predicted result"] in ("Fail", "Withdrawn")
    assert p.iloc[0]["Risk"] < 0.35 < 0.65 < p.iloc[1]["Risk"]


def test_categorical_inputs_change_predictions(bundle):
    """Old bug: text inputs were silently ignored. Changing education must change the probabilities."""
    pipe = bundle.results["lr"].pipeline
    base = dict(data.template(1).iloc[0].drop("student_id"))
    a = models.predict_frame(pipe, pd.DataFrame([dict(base, highest_education="No Formal quals")]))
    b = models.predict_frame(pipe, pd.DataFrame([dict(base, highest_education="Post Graduate Qualification")]))
    assert abs(a.iloc[0]["Risk"] - b.iloc[0]["Risk"]) > 0.01


def test_fair_mode_drops_sensitive(df):
    b = models.train_all(df, "fair", keys=["lr"])
    assert not set(data.SENSITIVE) & set(b.features)
    row = pd.DataFrame([dict(data.template(1).iloc[0].drop("student_id"))])
    p1 = models.predict_frame(b.results["lr"].pipeline, row)
    p2 = models.predict_frame(b.results["lr"].pipeline, row.assign(gender="M", disability="Y"))
    assert np.isclose(p1.iloc[0]["Risk"], p2.iloc[0]["Risk"])


def test_explain_and_curves(bundle):
    pipe = bundle.results["hgb"].pipeline
    rows = data.sample_class(bundle.df, bundle.test_idx, 5).drop(columns="student_id")
    ex = models.explain(pipe, rows, bundle.reference)
    assert len(ex) == 5 * len(bundle.features)
    curve = models.what_if_curve(pipe, rows.iloc[0].to_dict(), "total_clicks", [0, 500, 3000])
    assert curve[0] > curve[-1]  # more engagement, lower risk
    imp = models.global_importance(bundle, "dt", n=500, repeats=1)
    assert imp.iloc[0]["feature"] in ("total_clicks", "avg_assessment_score", "code_module")


def test_validate_batch_forgiving_and_strict():
    raw = data.template().copy()
    raw.loc[0, "region"] = "london"
    raw.loc[0, "imd_band"] = None
    raw = pd.concat([raw, raw.iloc[[1]].assign(gender="X", total_clicks="lots")], ignore_index=True)
    clean, problems, id_col = data.validate_batch(raw)
    assert id_col == "student_id" and len(clean) == 2
    assert clean.loc[0, "region"] == "London Region" and clean.loc[0, "imd_band"] == "Unknown"
    assert {p["column"] for p in problems} == {"gender", "total_clicks"} and problems[0]["row"] == 4
    with pytest.raises(data.DataError):
        data.validate_batch(raw.drop(columns=["total_clicks"]))


def test_fairness_and_green(bundle):
    tab = fairness.group_table(bundle, "hgb", "imd_band")
    assert tab["Group"].iloc[0] == "0-10%" and tab["Group"].iloc[-1] == "Unknown"
    assert all(0 <= v <= 1 for v in fairness.gaps(tab).values())
    fp = green.model_footprints(bundle, 30, 710)
    assert (fp["CO₂ (mg)"] > 0).all()
    assert not green.legacy_logs().empty and not green.legacy_metrics().empty


def test_reports(bundle):
    clean = data.sample_class(bundle.df, bundle.test_idx, 12)
    res = bundle.results["hgb"]
    out = pd.concat([clean, models.predict_frame(res.pipeline, clean)], axis=1).sort_values("Risk", ascending=False)
    out["Top reason"] = "total clicks = 10"
    out["Top reason local"] = "x"
    assert report.class_pdf(out, res.name, "all")[:4] == b"%PDF"
    labels = {"results": {r: r for r in data.RESULTS}, "levels": {lv: lv for lv in ("High", "Medium", "Low")},
              "features": {}}
    for lang in i18n.LANGUAGES:
        h = report.class_html(out, res.name, lang, labels).decode()
        assert ('dir="rtl"' in h) == (lang == "ur")
    assert report.class_csv(out.drop(columns="Top reason local")).decode("utf-8-sig").startswith("student_id")
    pred = {"result": "Pass", "risk": 0.2, "level": "Low", "probs": {r: 0.25 for r in data.RESULTS}}
    reasons = pd.DataFrame({"Factor": ["total clicks"], "This student": ["10"], "Typical": ["700"],
                            "Effect on risk (pts)": ["+20"]})
    assert report.student_pdf({"code_module": "AAA"}, pred, reasons, res.name, {})[:4] == b"%PDF"
    assert report.student_html({"code_module": "AAA"}, pred, reasons, res.name, "hi", labels)


def test_translations_complete():
    for key, entry in i18n.S.items():
        assert set(entry) == {"en", "hi", "ur"}, key
        en_fields = set(re.findall(r"{(\w+)", entry["en"]))
        for lang in ("hi", "ur"):
            assert entry[lang].strip(), (key, lang)
            assert set(re.findall(r"{(\w+)", entry[lang])) == en_fields, (key, lang)


def test_every_used_key_exists():
    pattern = re.compile(r"""\bt\(\s*["']([a-z0-9_]+)["']""")
    used = set()
    for path in list((ROOT / "views").glob("*.py")) + list((ROOT / "core").glob("*.py")) + [ROOT / "app.py"]:
        used |= set(pattern.findall(path.read_text(encoding="utf-8")))
        used |= set(re.findall(r'"((?:col|fair|sidebar)_[a-z_]+)"', path.read_text(encoding="utf-8")))
    used |= {f"f_{f}" for f in data.FEATURES} | {f"res_{r.lower()}" for r in data.RESULTS}
    used |= {f"lvl_{x}" for x in ("high", "medium", "low")} | {f"m_{k}" for k in models.MODEL_NAMES}
    used |= {f"grid_{k.lower().replace(' ', '_')}" for k in green.GRID_PRESETS}
    used |= {f"sdg{g}_{s}" for g in (4, 9, 10, 13) for s in "tb"} | {"why_raises", "why_lowers"}
    used |= {f"new_{i}" for i in range(1, 7)} | {f"fix_{i}" for i in range(1, 6)}
    used |= {f"test_{i}" for i in range(1, 6)} | {f"green_tip_{i}" for i in range(1, 5)}
    missing = sorted(k for k in used if k not in i18n.S and not k.endswith("_") and k not in ("fair_mode", "fair_attr"))
    assert not missing, missing
