import streamlit as st

from core import branding, ui

t = ui.t


def render():
    st.title("ℹ️ " + t("about_title"))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.write(t("about_app"))
        st.subheader("✨ " + t("whats_new"))
        st.markdown("\n".join(f"- {t(f'new_{i}')}" for i in range(1, 7)))
        st.subheader("🛠️ " + t("fixes_title"))
        st.markdown("\n".join(f"- {t(f'fix_{i}')}" for i in range(1, 6)))
        st.subheader("🤝 " + t("responsible_title"))
        st.write(t("responsible_use"))
        st.subheader("🔒 " + t("privacy_t"))
        st.write(t("privacy_b"))
        st.subheader("📚 " + t("data_credits"))
        st.write(t("data_credits_body"))
    with right:
        st.markdown(
            f"""<div class="as-card"><h4>🏢 {branding.COMPANY}</h4>
            <p>{t('about_company')}</p><br>
            <p><b>{t('developer')}:</b> {branding.DEVELOPER}<br>
            <b>{t('contact')}:</b> <a href="mailto:{branding.COMPANY_EMAIL}">{branding.COMPANY_EMAIL}</a><br>
            🌐 <a href="{branding.COMPANY_SITE}" target="_blank">ibtidaatech.com</a><br>
            <b>{t('version')}:</b> {branding.APP_NAME} v{branding.APP_VERSION}<br>
            <b>{t('source_code')}:</b> <a href="{branding.SOURCE_URL}" target="_blank">GitHub</a></p>
            </div>""",
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(ui.sdg_badges(branding.CORE_SDGS + branding.SUPPORTING_SDGS), unsafe_allow_html=True)


render()
