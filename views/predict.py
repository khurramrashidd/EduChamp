import numpy as np
import pandas as pd
import streamlit as st

from core import data, models, report, ui, viz

t = ui.t

DEFAULT_STUDENT = {k: v for k, v in data.template(1).iloc[0].to_dict().items() if k != "student_id"}


def _student() -> dict:
    if "student" not in st.session_state:
        st.session_state["student"] = dict(DEFAULT_STUDENT)
    return st.session_state["student"]


def _form(student: dict) -> None:
    with st.form("student_form", border=True):
        a, b = st.columns(2)
        new = {}
        cat_cols = {"code_module": a, "code_presentation": b, "gender": a, "region": b,
                    "highest_education": a, "imd_band": b, "age_band": a, "disability": b}
        for f, col in cat_cols.items():
            opts = data.OPTIONS[f]
            new[f] = col.selectbox(ui.feature_label(f), opts, index=opts.index(student[f]))
        new["num_of_prev_attempts"] = a.number_input(ui.feature_label("num_of_prev_attempts"), 0, 10,
                                                     int(student["num_of_prev_attempts"]))
        new["studied_credits"] = b.number_input(ui.feature_label("studied_credits"), 0, 700,
                                                int(student["studied_credits"]), step=10)
        new["total_clicks"] = a.number_input(ui.feature_label("total_clicks"), 0, 50000,
                                             int(student["total_clicks"]), step=50)
        new["avg_assessment_score"] = b.number_input(ui.feature_label("avg_assessment_score"), 0.0, 100.0,
                                                     float(student["avg_assessment_score"]), step=1.0)
        if st.form_submit_button(t("estimate_button"), type="primary"):
            st.session_state["student"] = new
            st.rerun()


def _labels() -> dict:
    return {"results": {r: ui.result_label(r) for r in data.RESULTS},
            "levels": {lv: ui.level_label(lv) for lv in ("High", "Medium", "Low")},
            "features": {f: ui.feature_label(f) for f in data.FEATURES}}


def render():
    st.title("🔮 " + t("predict_title"))
    st.caption(t("predict_intro"))
    b, res = ui.current()
    student = _student()
    row = pd.DataFrame([student])
    pred = models.predict_frame(res.pipeline, row).iloc[0]
    probs = {r: float(pred[f"P({r})"]) for r in data.RESULTS}

    left, right = st.columns([1.05, 1.4], gap="large")
    with left:
        _form(student)
        if ui.fair_mode():
            st.caption("⚖️ " + t("fair_mode_note"))
    with right:
        g1, g2 = st.columns([1.1, 1])
        with g1:
            st.plotly_chart(viz.risk_gauge(pred["Risk"], t("risk_gauge_title")))
        with g2:
            st.metric(t("likely_result"), ui.result_label(pred["Predicted result"]))
            st.metric(t("risk_level"), ui.level_label(pred["Risk level"]))
            st.caption(t("risk_def"))
        st.plotly_chart(viz.proba_bars(probs, {r: ui.result_label(r) for r in data.RESULTS},
                                       t("proba_title", model=t("m_" + res.key))))
        others = []
        for k, r in b.results.items():
            p = models.predict_frame(r.pipeline, row).iloc[0]
            others.append({t("sidebar_model"): t("m_" + k), t("likely_result"): ui.result_label(p["Predicted result"]),
                           t("risk"): ui.pct(p["Risk"]), t("risk_level"): ui.level_label(p["Risk level"])})
        with st.expander("🧠 " + t("all_models_title")):
            st.dataframe(pd.DataFrame(others), hide_index=True)

    tabs = st.tabs(["🔍 " + t("why_title"), "🎛️ " + t("whatif_title"), "📥 " + t("downloads")])

    # ---------------- why
    expl = models.explain(res.pipeline, row, b.reference)
    top = expl.head(6).copy()
    top["label"] = [f"{ui.feature_label(f)}: {v}" for f, v in zip(top["feature"], top["value"])]
    with tabs[0]:
        st.caption(t("why_note"))
        c1, c2 = st.columns([3, 2])
        with c1:
            st.plotly_chart(viz.reasons_figure(top, t("why_chart_title")))
        with c2:
            for _, r in top.iterrows():
                if abs(r["effect"]) < 0.01:
                    continue
                arrow = "🔺" if r["effect"] > 0 else "🔻"
                key = "why_raises" if r["effect"] > 0 else "why_lowers"
                st.markdown(f"{arrow} **{ui.feature_label(r['feature'])}** ({r['value']}) — "
                            + t(key, pts=f"{abs(r['effect']) * 100:.0f}", typical=_fmt(r["typical"])))

    # ---------------- what-if
    with tabs[1]:
        st.caption(t("whatif_intro"))
        sig = abs(hash(tuple(sorted((k, str(v)) for k, v in student.items())))) % 10**8
        w1, w2 = st.columns(2)
        clicks = w1.slider(ui.feature_label("total_clicks"), 0, max(5000, int(student["total_clicks"] * 2)),
                           int(student["total_clicks"]), step=50, key=f"wi_clicks_{sig}")
        score = w2.slider(ui.feature_label("avg_assessment_score"), 0.0, 100.0,
                          float(student["avg_assessment_score"]), step=1.0, key=f"wi_score_{sig}")
        credits = w1.slider(ui.feature_label("studied_credits"), 30, 360, int(min(max(student["studied_credits"], 30), 360)),
                            step=15, key=f"wi_credits_{sig}")
        attempts = w2.slider(ui.feature_label("num_of_prev_attempts"), 0, 6,
                             int(min(student["num_of_prev_attempts"], 6)), key=f"wi_attempts_{sig}")
        changed = dict(student, total_clicks=clicks, avg_assessment_score=score, studied_credits=credits,
                       num_of_prev_attempts=attempts)
        new = models.predict_frame(res.pipeline, pd.DataFrame([changed])).iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric(t("risk_now"), ui.pct(pred["Risk"]))
        m2.metric(t("risk_whatif"), ui.pct(new["Risk"]), delta=f"{(new['Risk'] - pred['Risk']) * 100:+.0f} pts",
                  delta_color="inverse")
        m3.metric(t("likely_result"), ui.result_label(new["Predicted result"]))
        c1, c2 = st.columns(2)
        xs = np.linspace(0, max(4000, clicks * 1.5), 41).round()
        with c1:
            st.plotly_chart(viz.curve_figure(xs, models.what_if_curve(res.pipeline, changed, "total_clicks", xs),
                                             ui.feature_label("total_clicks"), t("risk"), clicks, new["Risk"],
                                             t("curve_title", feature=ui.feature_label("total_clicks"))))
        ys = np.arange(0, 101, 5)
        with c2:
            st.plotly_chart(viz.curve_figure(ys, models.what_if_curve(res.pipeline, changed, "avg_assessment_score", ys),
                                             ui.feature_label("avg_assessment_score"), t("risk"), score, new["Risk"],
                                             t("curve_title", feature=ui.feature_label("avg_assessment_score"))))

    # ---------------- downloads
    with tabs[2]:
        pred_info = {"result": pred["Predicted result"], "risk": float(pred["Risk"]), "level": pred["Risk level"],
                     "probs": probs}
        en_reasons = pd.DataFrame({
            "Factor": [f.replace("_", " ") for f in top["feature"]],
            "This student": [str(v) for v in top["value"]],
            "Typical": [_fmt(v) for v in top["typical"]],
            "Effect on risk (pts)": [f"{e * 100:+.0f}" for e in top["effect"]],
        })
        local_reasons = en_reasons.copy()
        local_reasons.columns = [t("factor"), t("this_student"), t("typical"), t("effect_pts")]
        local_reasons[t("factor")] = [ui.feature_label(f) for f in top["feature"]]
        key = (tuple(sorted(student.items())), res.key, b.mode, ui.lang())
        store = st.session_state.setdefault("_student_reports", {})
        if store.get("key") != key:
            labels = _labels()
            store.clear()
            store["key"] = key
            store["pdf"] = report.student_pdf(student, pred_info, en_reasons, res.name,
                                              {f: f.replace("_", " ") for f in data.FEATURES})
            store["html"] = report.student_html(student, pred_info, local_reasons, t("m_" + res.key), ui.lang(), labels)
        d1, d2 = st.columns(2)
        d1.download_button("📄 " + t("dl_pdf"), store["pdf"], "educhampion_student_estimate.pdf", "application/pdf")
        d2.download_button("🌐 " + t("dl_html"), store["html"], "educhampion_student_estimate.html", "text/html")
        st.caption("ℹ️ " + t("responsible_use"))


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:g}" if v != int(v) else str(int(v))
    return str(v)


render()
