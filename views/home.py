import html

import plotly.graph_objects as go
import streamlit as st

from core import branding, data, ui, viz

t = ui.t


def render():
    st.markdown(
        f"""<div class="as-hero"><h1>{html.escape(t('home_hero_title'))}</h1>
        <p>{html.escape(t('home_hero_body'))}</p>
        <div style="margin-top:14px">{ui.sdg_badges(branding.CORE_SDGS + branding.SUPPORTING_SDGS)}</div>
        </div>""",
        unsafe_allow_html=True,
    )

    st.subheader(t("home_how"))
    steps = [("step1_t", "step1_b", "views/predict.py", "🔮"),
             ("step2_t", "step2_b", "views/early_warning.py", "🚦"),
             ("step3_t", "step3_b", "views/fairness.py", "⚖️"),
             ("step4_t", "step4_b", "views/green.py", "🌱")]
    for col, (tk, bk, page, icon) in zip(st.columns(4), steps):
        with col:
            st.markdown(ui.card(f"{icon} {t(tk)}", t(bk)), unsafe_allow_html=True)
            st.page_link(page, label=t("open_page") + " →")

    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("📚 " + t("dataset_title"))
        df = ui.dataset()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(t("students"), f"{len(df):,}")
        c2.metric(t("courses"), df["code_module"].nunique())
        c3.metric(t("presentations"), df["code_presentation"].nunique())
        c4.metric(t("at_risk_share"), ui.pct(df["at_risk"].mean()))
        counts = df["final_result"].value_counts()
        order = ["Distinction", "Pass", "Fail", "Withdrawn"]
        fig = go.Figure(go.Bar(x=[ui.result_label(r) for r in order], y=[counts[r] for r in order],
                               marker_color=[data.RESULT_COLORS[r] for r in order],
                               text=[f"{counts[r]:,}" for r in order], textposition="outside"))
        fig.update_yaxes(gridcolor=viz.GRID)
        st.plotly_chart(viz._layout(fig, height=280, title=t("outcomes_chart")))
        st.caption(t("dataset_caption"))
        with st.expander("🛠️ " + t("fixes_title"), expanded=False):
            st.markdown("\n".join(f"- {t(f'fix_{i}')}" for i in range(1, 6)))
    with right:
        st.subheader("🌦️ " + t("weather_title"))
        ui.weather_card(full=True)


render()
