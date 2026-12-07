"""EduChampion - explainable, fair and green student-success analytics, by Ibtidaa Tech.

Entry point for Streamlit:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="EduChampion · Ibtidaa Tech",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={
        "About": "EduChampion by Ibtidaa Tech — From Beginning to Impact. https://ibtidaatech.com",
        "Report a bug": "mailto:ibtidaatech@gmail.com",
    },
)

from core import branding, ui  # noqa: E402  (after set_page_config)

LOGO = Path(__file__).resolve().parent / "assets" / "logo.png"
if LOGO.exists():
    st.logo(str(LOGO), link=branding.COMPANY_SITE, size="large")

ui.inject_css()

t = ui.t
pages = [
    st.Page("views/home.py", title=t("nav_home"), icon="🏠", url_path="home", default=True),
    st.Page("views/predict.py", title=t("nav_predict"), icon="🔮", url_path="predict"),
    st.Page("views/early_warning.py", title=t("nav_class"), icon="🚦", url_path="early_warning"),
    st.Page("views/performance.py", title=t("nav_performance"), icon="📊", url_path="performance"),
    st.Page("views/explain.py", title=t("nav_explain"), icon="💡", url_path="explain"),
    st.Page("views/fairness.py", title=t("nav_fairness"), icon="⚖️", url_path="fairness"),
    st.Page("views/green.py", title=t("nav_green"), icon="🌱", url_path="green"),
    st.Page("views/about.py", title=t("nav_about"), icon="ℹ️", url_path="about"),
]
nav = st.navigation(pages, position="sidebar")

ui.sidebar_controls()
st.sidebar.divider()
st.sidebar.markdown(f"**🌦️ {t('weather_title')}**")
card_slot = st.sidebar.container()          # drawn after the controls so it never lags a click
location_box = st.sidebar.expander("📍 " + t("location"), expanded=False)
ui.location_controls(location_box)
with card_slot:
    ui.weather_card(full=False)

ui.header()
nav.run()
ui.footer()
