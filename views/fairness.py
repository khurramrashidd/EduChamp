import pandas as pd
import streamlit as st

from core import fairness, ui, viz

t = ui.t

COLS = {"Actual at-risk": "fair_actual", "Flagged at-risk": "fair_flagged", "Caught (recall)": "fair_caught",
        "False alarms": "fair_false", "Accuracy": "col_accuracy"}


def render():
    st.title("⚖️ " + t("fair_title"))
    st.caption(t("fair_intro"))
    b, res = ui.current()

    attr = ui.choice("selectbox", t("fair_attribute"), fairness.GROUP_ATTRIBUTES, "fair_attr",
                     format_func=ui.feature_label)
    table = fairness.group_table(b, res.key, attr)
    gaps = fairness.gaps(table)

    g = st.columns(3)
    g[0].metric(t("gap_caught"), f"{gaps['Caught (recall)'] * 100:.0f} pts")
    g[1].metric(t("gap_false"), f"{gaps['False alarms'] * 100:.0f} pts")
    g[2].metric(t("gap_accuracy"), f"{gaps['Accuracy'] * 100:.0f} pts")
    worst = max(gaps["Caught (recall)"], gaps["False alarms"])
    if worst > fairness.GAP_WARNING:
        st.warning(t("gap_warning", attr=ui.feature_label(attr), pts=f"{worst * 100:.0f}"))
    else:
        st.success(t("gap_ok", attr=ui.feature_label(attr)))

    st.plotly_chart(viz.fairness_figure(table, ["Caught (recall)", "False alarms", "Actual at-risk", "Flagged at-risk"],
                                        {c: t(k) for c, k in COLS.items()},
                                        t("fair_chart", attr=ui.feature_label(attr))))
    shown = table.rename(columns={"Group": ui.feature_label(attr), "Students": t("students"),
                                  **{c: t(k) for c, k in COLS.items()}})
    st.dataframe(shown, hide_index=True,
                 column_config={t(k): st.column_config.NumberColumn(t(k), format="percent") for k in COLS.values()})
    st.caption(t("fair_definitions"))

    st.subheader("🔁 " + t("fair_compare_title"))
    st.caption(t("fair_compare_intro"))
    rows = []
    for mode in ("all", "fair"):
        with st.spinner(t("training_models")):
            bm = ui._bundle(mode)
        tab = fairness.group_table(bm, res.key, attr)
        gp = fairness.gaps(tab)
        m = bm.results[res.key].metrics
        rows.append({t("variant"): t("variant_all") if mode == "all" else t("variant_fair"),
                     t("col_balanced"): m["balanced_accuracy"], t("col_risk_recall"): m["risk_recall"],
                     t("gap_caught"): gp["Caught (recall)"], t("gap_false"): gp["False alarms"]})
    cmp = pd.DataFrame(rows)
    st.dataframe(cmp, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(c, format="percent") for c in cmp.columns[1:]})
    st.info(t("fair_proxy_note"))


render()
