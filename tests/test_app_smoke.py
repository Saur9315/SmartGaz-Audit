"""Smoke-тесты приложения: каждая страница рендерится без исключений.

Используют закоммиченные DEMO DATA и артефакты models/demo, то же, что увидит
Streamlit Community Cloud. Отдельно проверяется DEMO MODE (нет моделей, нет меток).
"""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import CONFIG_ENV_VAR, PROJECT_ROOT

APP = str(PROJECT_ROOT / "app.py")
PAGES = sorted(
    p.relative_to(PROJECT_ROOT).as_posix() for p in (PROJECT_ROOT / "app_pages").glob("*.py")
)
MODELS = ["baseline", "isolation_forest", "xgboost"]


def _fresh_app() -> AppTest:
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def _assert_ok(at: AppTest, where: str) -> None:
    assert not at.exception, f"{where}: {[e.value for e in at.exception]}"


@pytest.fixture
def default_config(monkeypatch):
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)


def test_core_pages_exist():
    # Новые страницы добавлять можно; базовые пять страниц из ТЗ должны остаться.
    core = {
        "01_Overview",
        "02_Risk_Assessment",
        "03_Subscriber_Details",
        "04_Model_Performance",
        "05_Monitoring",
    }
    assert core <= {Path(p).stem for p in PAGES}


@pytest.mark.parametrize("model", MODELS)
def test_all_pages_render(default_config, model):
    at = _fresh_app()
    _assert_ok(at, "главная")
    assert any("DEMO DATA" in i.value for i in at.info)
    at.selectbox(key="model_name").set_value(model).run()
    for page in PAGES:
        at.switch_page(page).run()
        _assert_ok(at, f"{model}: {page}")
        assert at.selectbox(key="model_name").value == model  # выбор сохраняется между страницами


def test_demo_mode_without_models_and_labels(tmp_path, monkeypatch):
    config = tmp_path / "demo_mode.toml"
    readings = (PROJECT_ROOT / "data" / "sample" / "demo_readings.csv").as_posix()
    config.write_text(
        f'[data]\nsource = "demo"\nreadings_path = "{readings}"\nis_demo = true\n'
        f'[artifacts]\ndir = "{Path(tmp_path).as_posix()}/models"\nscope = "empty"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config))
    at = _fresh_app()
    _assert_ok(at, "главная (DEMO MODE)")
    assert any("DEMO MODE" in w.value for w in at.warning)
    for page in PAGES:
        at.switch_page(page).run()
        _assert_ok(at, f"DEMO MODE: {page}")
    st.cache_resource.clear()
