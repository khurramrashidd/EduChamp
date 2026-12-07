import streamlit as st

from core import green, ui, viz

t = ui.t


def render():
    st.title("🌱 " + t("green_title"))
    st.caption(t("green_intro"))
    b, res = ui.current()

    c1, c2, c3 = st.columns(3)
    watts = c1.slider(t("watts"), 5, 150, int(green.DEFAULT_WATTS), step=5, key="green_watts")
    preset = ui.choice("selectbox", t("grid"), list(green.GRID_PRESETS), "green_grid", container=c2,
                       format_func=lambda k: f"{t('grid_' + k.lower().replace(' ', '_'))}"
                       + (f" (~{green.GRID_PRESETS[k]:.0f} g/kWh)" if green.GRID_PRESETS[k] else ""))
    intensity = green.GRID_PRESETS[preset] or c3.number_input(t("grid_custom_value"), 10.0, 1200.0, 500.0, step=10.0)
    st.caption(t("green_assumption"))

    fp = green.model_footprints(b, watts, intensity)
    fp["Model"] = [t("m_" + k) for k in b.results]
    shown = fp.rename(columns={"Model": t("sidebar_model"), "Train (s)": t("col_train_s"), "Energy (Wh)": t("energy_wh"),
                               "CO₂ (mg)": t("co2_mg"), "Model size (MB)": t("size_mb"),
                               "Balanced acc.": t("col_balanced"), "Balanced acc. per mg CO₂": t("eco_eff")})
    st.dataframe(shown.round(4), hide_index=True,
                 column_config={t("col_balanced"): st.column_config.NumberColumn(t("col_balanced"), format="percent")})
    st.plotly_chart(viz.footprint_figure(fp, t("footprint_chart")))
    eff = fp.sort_values("Balanced acc. per mg CO₂", ascending=False).iloc[0]
    st.success("🌿 " + t("green_best", name=eff["Model"]))

    st.subheader("🕰️ " + t("legacy_carbon_title"))
    logs = green.legacy_logs()
    if not logs.empty:
        st.plotly_chart(viz.legacy_figure(logs, t("legacy_carbon_chart")))
        lstm = logs[logs["Agent Task"].str.contains("LSTM")]["CO₂ (g)"].sum()
        rf = logs[logs["Agent Task"].str.contains("Random Forest")]["CO₂ (g)"].sum()
        if rf > 0 and lstm > 0:
            st.info(t("legacy_carbon_note", times=f"{lstm / rf:.0f}"))

    st.subheader("💡 " + t("green_tips_title"))
    st.markdown("\n".join(f"- {t(f'green_tip_{i}')}" for i in range(1, 5)))


render()
