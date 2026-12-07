import pandas as pd
import streamlit as st

from core import data, models, report, ui, viz

t = ui.t


def _fmt(v) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"
    return str(v)


def _top_reason(pipe, rows: pd.DataFrame, reference: dict) -> tuple[list[str], list[str]]:
    """Main factor raising each student's risk (English for files, local language for screen)."""
    ex = models.explain(pipe, rows, reference)
    ex = ex[ex["effect"] > 0.01]
    first = ex.groupby("idx").head(1).set_index("idx")
    en, local = [], []
    for i in range(len(rows)):
        if i in first.index:
            f, v = first.at[i, "feature"], _fmt(first.at[i, "value"])
            en.append(f"{f.replace('_', ' ')} = {v}")
            local.append(f"{ui.feature_label(f)}: {v}")
        else:
            en.append("-")
            local.append("—")
    return en, local


def _analyse(clean: pd.DataFrame, res: models.ModelResult, reference: dict) -> pd.DataFrame:
    pred = models.predict_frame(res.pipeline, clean)
    out = pd.concat([clean.reset_index(drop=True), pred.reset_index(drop=True)], axis=1)
    en, local = _top_reason(res.pipeline, clean, reference)
    out["Top reason"] = en
    out["Top reason local"] = local
    if "student_id" not in out:
        out.insert(0, "student_id", [f"Row {r}" for r in out["row"]])
    return out.sort_values("Risk", ascending=False).reset_index(drop=True)


def render():
    st.title("🚦 " + t("class_title"))
    st.caption(t("class_intro"))
    b, res = ui.current()

    with st.expander("📝 " + t("file_help_title")):
        st.write(t("file_help_body"))
        spec = pd.DataFrame({t("column"): data.FEATURES,
                             t("meaning"): [ui.feature_label(f) for f in data.FEATURES],
                             t("allowed"): [", ".join(data.OPTIONS[f]) if f in data.OPTIONS else
                                            f"{data.NUM_LIMITS[f][0]} – {data.NUM_LIMITS[f][1]}" for f in data.FEATURES]})
        st.dataframe(spec, hide_index=True)
        st.download_button("⬇️ " + t("dl_template"), data.template().to_csv(index=False).encode("utf-8-sig"),
                           "educhampion_class_template.csv", "text/csv")

    source = ui.choice("radio", t("source"), ["sample", "upload"], "class_source", horizontal=True,
                       format_func=lambda s: t("source_sample") if s == "sample" else t("source_upload"))
    if source == "sample":
        raw = data.sample_class(b.df, b.test_idx, n=40)
        src_key = "sample"
        st.caption(t("sample_note"))
    else:
        up = st.file_uploader(t("upload_csv"), type=["csv"], key="class_csv")
        if up is None:
            st.info(t("upload_wait"))
            return
        try:
            raw = pd.read_csv(up)
        except Exception as exc:
            st.error(t("read_error", err=str(exc)))
            return
        src_key = getattr(up, "file_id", up.name)

    try:
        clean, problems, _ = data.validate_batch(raw)
    except data.DataError as exc:
        st.error(t("file_error", err=str(exc)))
        return
    if problems:
        st.warning(t("problems_found", n=len({p["row"] for p in problems}), total=len(raw)))
        st.dataframe(pd.DataFrame(problems), hide_index=True)
    if clean.empty:
        return

    cache_key = (src_key, len(clean), res.key, b.mode, b.created)
    store = st.session_state.setdefault("_class", {})
    if store.get("key") != cache_key:
        store.clear()
        store["key"] = cache_key
        store["results"] = _analyse(clean, res, b.reference)
    results: pd.DataFrame = store["results"]

    counts = results["Risk level"].value_counts().to_dict()
    m = st.columns(5)
    m[0].metric(t("students"), len(results))
    m[1].metric("🔴 " + t("lvl_high"), counts.get("High", 0))
    m[2].metric("🟠 " + t("lvl_medium"), counts.get("Medium", 0))
    m[3].metric("🟢 " + t("lvl_low"), counts.get("Low", 0))
    m[4].metric(t("avg_risk"), ui.pct(results["Risk"].mean()))
    st.caption(t("risk_def") + " " + t("responsible_use"))

    levels = ui.choice("multiselect", t("show_levels"), ["High", "Medium", "Low"], "class_levels",
                       format_func=ui.level_label, default=["High", "Medium", "Low"])
    view = results[results["Risk level"].isin(levels)]
    table = pd.DataFrame({
        t("student"): view["student_id"],
        t("f_code_module"): view["code_module"],
        t("risk"): view["Risk"],
        t("risk_level"): [ui.level_label(x) for x in view["Risk level"]],
        t("likely_result"): [ui.result_label(x) for x in view["Predicted result"]],
        t("main_factor"): view["Top reason local"],
        t("f_total_clicks"): view["total_clicks"],
        t("f_avg_assessment_score"): view["avg_assessment_score"].round(1),
    })
    st.dataframe(table, hide_index=True,
                 column_config={t("risk"): st.column_config.ProgressColumn(t("risk"), min_value=0, max_value=1,
                                                                            format="percent")})

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(viz.level_counts_figure(counts, {lv: ui.level_label(lv) for lv in ("High", "Medium", "Low")},
                                                t("levels_chart")))
    with c2:
        st.plotly_chart(viz.risk_hist_figure(results["Risk"], t("risk_hist_title"), t("risk")))

    st.subheader("📥 " + t("downloads"))
    labels = {"results": {r: ui.result_label(r) for r in data.RESULTS},
              "levels": {lv: ui.level_label(lv) for lv in ("High", "Medium", "Low")}}
    mode_note = "without sensitive attributes" if b.mode == "fair" else "all 12 features"
    if store.get("lang") != ui.lang():
        store["lang"] = ui.lang()
        store["html"] = report.class_html(results, t("m_" + res.key), ui.lang(), labels)
    if "pdf" not in store:
        store["pdf"] = report.class_pdf(results, res.name, mode_note)
        store["csv"] = report.class_csv(results.drop(columns=["Top reason local"]))
    d1, d2, d3 = st.columns(3)
    d1.download_button("📄 " + t("dl_pdf"), store["pdf"], "educhampion_class_report.pdf", "application/pdf")
    d2.download_button("🌐 " + t("dl_html"), store["html"], "educhampion_class_report.html", "text/html")
    d3.download_button("📊 " + t("dl_csv"), store["csv"], "educhampion_class_risk.csv", "text/csv")


render()
