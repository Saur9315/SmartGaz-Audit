"""Smoke-тесты приложения: каждая страница рендерится без исключений.

Используют закоммиченные DEMO DATA и артефакты models/demo, то же, что увидит
Streamlit Community Cloud. Отдельно проверяются DEMO MODE (нет моделей, нет меток)
и переключатель источника данных (реальные данные КБП локально + демо).
"""

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH, PROJECT_ROOT
from src.data import schema as S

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
    # Явно демо: даже если у разработчика лежат реальные данные, тесты их не подхватят.
    monkeypatch.setenv(CONFIG_ENV_VAR, str(DEFAULT_CONFIG_PATH))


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


def _write_kbp_sample(folder: Path, n_subscribers: int = 300) -> None:
    """Файлы в формате scripts/convert_kbp.py, собранные из DEMO DATA (не реальные данные)."""
    demo = pd.read_csv(PROJECT_ROOT / "data" / "sample" / "demo_readings.csv")
    ids = demo["subscriber_id"].drop_duplicates().head(n_subscribers)
    demo = demo[demo["subscriber_id"].isin(ids)]
    period = pd.to_datetime(demo["reading_date"]).dt.to_period("M").dt.to_timestamp()
    # У первых 5 абонентов три последних месяца без потребления: попадут в «Нет потребления».
    last3 = period >= period.max() - pd.DateOffset(months=2)
    no_use = demo["subscriber_id"].isin(ids.head(5)) & last3
    # У следующих 3 ноль только в последнем месяце: попадут в «Новый ноль».
    no_use |= demo["subscriber_id"].isin(ids.iloc[5:8]) & (period == period.max())
    readings = pd.DataFrame(
        {
            "subscriber_id": demo["subscriber_id"],
            "region": demo["region"],
            "period": period,
            "consumption_m3": demo["consumption"].where(~no_use, 0.0),
        }
    )
    folder.mkdir(parents=True)
    readings.to_parquet(folder / "readings.parquet", index=False)
    subscribers = pd.DataFrame(
        {
            "subscriber_id": demo["subscriber_id"],
            "period": period,
            "activity_type": demo["subscriber_type"],
        }
    )
    subscribers.to_parquet(folder / "subscribers.parquet", index=False)


def test_data_source_switch(tmp_path, monkeypatch):
    """Локально с файлами КБП: они выбраны по умолчанию, демо доступно в переключателе."""
    configs = tmp_path / "configs"
    configs.mkdir()
    demo_readings = (PROJECT_ROOT / "data" / "sample" / "demo_readings.csv").as_posix()
    demo_inspections = (PROJECT_ROOT / "data" / "sample" / "demo_inspections.csv").as_posix()
    (configs / "default.toml").write_text(
        f'[data]\nsource = "demo"\ntitle = "Демо"\nreadings_path = "{demo_readings}"\n'
        f'inspections_path = "{demo_inspections}"\nis_demo = true\n'
        f'[artifacts]\ndir = "{(PROJECT_ROOT / "models").as_posix()}"\nscope = "demo"\n',
        encoding="utf-8",
    )
    kbp_dir = tmp_path / "kbp"
    _write_kbp_sample(kbp_dir)
    (configs / "kbp.toml").write_text(
        f'[data]\nsource = "kbp"\ntitle = "КБП"\n'
        f'readings_path = "{(kbp_dir / "readings.parquet").as_posix()}"\n'
        f"is_demo = false\nconfidential = true\n"
        f'[artifacts]\ndir = "{tmp_path.as_posix()}/models"\nscope = "kbp"\n',
        encoding="utf-8",
    )
    (configs / "missing.toml").write_text(  # данных нет на компьютере: в списке не появится
        '[data]\nsource = "csv"\nreadings_path = "/nonexistent/readings.csv"\n', encoding="utf-8"
    )
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.setattr("src.config.CONFIG_DIR", configs)

    at = _fresh_app()
    _assert_ok(at, "главная (КБП)")
    source = at.selectbox(key="data_source")
    assert source.options == ["КБП", "Демо"]  # подписи из [data].title, реальные — первыми
    assert Path(source.value).name == "kbp.toml"  # реальные данные — по умолчанию
    assert any("Реальные данные" in i.value for i in at.info)
    assert not any("DEMO DATA" in i.value for i in at.info)
    for page in PAGES:
        at.switch_page(page).run()
        _assert_ok(at, f"КБП: {page}")
    at.switch_page("app_pages/02_Risk_Assessment.py").run()
    assert any(h.value == f"{S.STOPPED_CATEGORY}: 5" for h in at.subheader)
    assert any(h.value == f"{S.NEW_ZERO_CATEGORY}: 3" for h in at.subheader)
    assert any(h.value.startswith("Список на выезд: 60 (54 по списку + 6") for h in at.subheader)
    at.radio(key="risk_view").set_value("Рейтинг по риску").run()
    _assert_ok(at, "КБП: рейтинг по риску")
    assert any(h.value.startswith("TOP-60 по риску") for h in at.subheader)

    at.selectbox(key="data_source").set_value(str(configs / "default.toml")).run()
    _assert_ok(at, "после переключения на демо")
    assert any("DEMO DATA" in i.value for i in at.info)
    for page in PAGES:
        at.switch_page(page).run()
        _assert_ok(at, f"демо после переключения: {page}")
    st.cache_resource.clear()
    st.cache_data.clear()
