import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import data, models, ui, viz

t = ui.t


@st.cache_data(show_spinner=False, max_entries=16)
def _curves(mode: str, key: str):
    b = ui._bundle(mode)
    pipe = b.results[key].pipeline
    rng = np.random.default_rng(1)
    X = b.df.loc[rng.choice(b.test_idx, 400, replace=False)]
    clicks = np.linspace(0, 5000, 26)
    scores = np.arange(0, 101, 5)
    modules = data.OPTIONS["code_module"]
    return (clicks, models.average_curve(pipe, X, "total_clicks", clicks),
            scores, models.average_curve(pipe, X, "avg_assessment_score", scores),
            modules, models.average_curve(pipe, X, "code_module", modules))


def render():
    st.title("💡 " + t("explain_title"))
    st.caption(t("explain_intro"))
    b, res = ui.current()

    st.subheader("📌 " + t("importance_title", model=t("m_" + res.key)))
    with st.spinner(t("computing")):
        imp = ui.importance(b.mode, res.key).copy()
    imp["label"] = [ui.feature_label(f) for f in imp["feature"]]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(viz.importance_figure(imp, "", t("importance_axis")))
    with c2:
        st.info(t("importance_note"))
        top2 = imp.head(2)["label"].tolist()
        st.markdown("**" + t("importance_top", a=top2[0], b=top2[1]) + "**")

    st.subheader("📈 " + t("curves_title"))
    st.caption(t("curves_note"))
    with st.spinner(t("computing")):
        cx, cy, sx, sy, mx, my = _curves(b.mode, res.key)
    a, bcol = st.columns(2)
    with a:
        st.plotly_chart(viz.curve_figure(cx, cy, ui.feature_label("total_clicks"), t("avg_risk"),
                                         title=t("curve_title", feature=ui.feature_label("total_clicks"))))
    with bcol:
        st.plotly_chart(viz.curve_figure(sx, sy, ui.feature_label("avg_assessment_score"), t("avg_risk"),
                                         title=t("curve_title", feature=ui.feature_label("avg_assessment_score"))))
    fig = go.Figure(go.Bar(x=list(mx), y=np.asarray(my) * 100, marker_color=viz.BRAND["primary"],
                           text=[f"{v * 100:.0f}%" for v in my], textposition="outside"))
    fig.update_yaxes(range=[0, 100], ticksuffix="%", gridcolor=viz.GRID)
    st.plotly_chart(viz._layout(fig, height=320, title=t("module_risk_title")))
    st.caption(t("module_risk_note"))


render()
