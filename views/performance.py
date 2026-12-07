import pandas as pd
import streamlit as st

from core import data, green, ui, viz

t = ui.t

COLS = {"Accuracy": "col_accuracy", "Balanced acc.": "col_balanced", "Macro F1": "col_f1",
        "At-risk recall": "col_risk_recall", "At-risk precision": "col_risk_precision",
        "At-risk accuracy": "col_risk_accuracy", "Train (s)": "col_train_s", "Model": "sidebar_model"}


def render():
    st.title("📊 " + t("perf_title"))
    st.caption(t("perf_intro"))
    b, res = ui.current()
    table = b.table()
    table["Model"] = [t("m_" + k) for k in table["key"]]

    shown = table.drop(columns="key").rename(columns={c: t(k) for c, k in COLS.items()})
    pct_cols = [t(COLS[c]) for c in COLS if c not in ("Model", "Train (s)")]
    st.dataframe(shown, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(c, format="percent") for c in pct_cols})
    best = b.results[b.best_key]
    st.success("🏆 " + t("best_model", name=t("m_" + best.key), bal=ui.pct(best.metrics["balanced_accuracy"], 1),
                                     risk=ui.pct(best.metrics["risk_accuracy"], 1)))
    st.plotly_chart(viz.metrics_figure(table, ["Accuracy", "Balanced acc.", "At-risk recall", "At-risk precision"],
                                       {c: t(COLS[c]) for c in COLS}, t("metrics_chart")))

    st.subheader("🧩 " + t("cm_title", model=t("m_" + res.key)))
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(viz.confusion_figure(res.cm, [ui.result_label(r) for r in data.RESULTS],
                                             t("predicted"), t("actual")))
    with c2:
        pc = pd.DataFrame(res.per_class)
        pc["Result"] = [ui.result_label(r) for r in pc["Result"]]
        pc.columns = [t("result"), t("col_precision"), t("col_recall"), "F1", t("students")]
        st.dataframe(pc, hide_index=True)
        st.info(t("cm_note"))

    st.subheader("🔎 " + t("how_tested"))
    st.markdown("\n".join(f"- {t(f'test_{i}')}" for i in range(1, 6)))

    with st.expander("🕰️ " + t("legacy_title")):
        st.write(t("legacy_body"))
        legacy = green.legacy_metrics()
        if not legacy.empty:
            st.dataframe(legacy, hide_index=True)
        st.warning(t("legacy_lstm_note"))


render()
