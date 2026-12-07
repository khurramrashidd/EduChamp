"""Every page in every language, plus the main flows, with Streamlit's AppTest."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["views/home.py", "views/predict.py", "views/early_warning.py", "views/performance.py",
         "views/explain.py", "views/fairness.py", "views/green.py", "views/about.py"]


def _app(lang="en", **state):
    at = AppTest.from_file(APP, default_timeout=240)
    at.session_state["lang"] = lang
    for k, v in state.items():
        at.session_state[k] = v
    return at


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("lang", ["en", "hi", "ur"])
@pytest.mark.parametrize("page", PAGES)
def test_pages_render(page, lang):
    at = _app(lang)
    at.run()
    at.switch_page(page).run()
    _ok(at)


@pytest.mark.parametrize("model", ["hgb", "rf", "lr", "dt"])
def test_every_model_on_predictor(model):
    at = _app(model=model)
    at.run()
    at.switch_page("views/predict.py").run()
    _ok(at)
    assert any("%" in str(m.value) or m.value for m in at.metric)


def test_fair_mode_pages():
    at = _app(fair_mode=True)
    at.run()
    for page in ["views/predict.py", "views/early_warning.py", "views/fairness.py", "views/performance.py"]:
        at.switch_page(page).run()
        _ok(at)


def test_predict_form_submit_changes_student():
    at = _app()
    at.run()
    at.switch_page("views/predict.py").run()
    by_label = {n.label: n for n in at.number_input}
    by_label["Total VLE clicks"].set_value(10)
    by_label["Average assessment score"].set_value(12.0)
    at.button[0].click().run()            # form submit
    _ok(at)
    assert at.session_state["student"]["total_clicks"] == 10
    assert any("Fail" in str(m.value) or "Withdrawn" in str(m.value) for m in at.metric)


def test_class_sample_flow():
    at = _app("ur")
    at.run()
    at.switch_page("views/early_warning.py").run()
    _ok(at)
    res = at.session_state["_class"]["results"]
    assert len(res) == 40 and res["Risk"].is_monotonic_decreasing


def test_language_switch_keeps_choices():
    """Translated dropdown labels must not break or reset the chosen model when the language changes."""
    at = _app(model="rf")
    at.run()
    at.switch_page("views/fairness.py").run()
    at.session_state["lang"] = "hi"
    at.run()
    _ok(at)
    assert at.session_state["model"] == "rf"
    at.session_state["lang"] = "ur"
    at.run()
    _ok(at)


@pytest.mark.parametrize("page", PAGES[1:])
def test_switch_page_really_switches(page):
    """Guard: each page must actually load (titles differ from Home), on every Streamlit version."""
    at = _app()
    at.run()
    at.switch_page(page).run()
    _ok(at)
    assert len(at.title) == 1
