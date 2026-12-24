"""SmartGas Audit: точка входа Streamlit.

    streamlit run app.py

app.py собирает навигацию и общие элементы (боковая панель, плашки DEMO), которые
выполняются на каждой странице. Содержимое страниц лежит в app_pages/ и src/ui/home.py
(папка не называется pages/: при таком имени Streamlit включает старый режим
многостраничности, и общая боковая панель на страницах не отрисовывается).
Модели здесь не обучаются: приложение только загружает артефакты из models/.
"""

import streamlit as st

from src.data.validator import DataValidationError
from src.ui import home, state

st.set_page_config(page_title="SmartGas Audit", page_icon="🔥", layout="wide")

try:
    state.get_dataset()
except (FileNotFoundError, DataValidationError, ValueError) as exc:
    st.title("SmartGas Audit")
    st.error(f"Не удалось загрузить данные.\n\n{exc}")
    st.stop()

pages = [
    st.Page(home.render, title="Главная", icon=":material/home:", default=True),
    st.Page("app_pages/01_Overview.py", title="Обзор", icon=":material/dashboard:"),
    st.Page(
        "app_pages/02_Risk_Assessment.py",
        title="Оценка риска",
        icon=":material/format_list_numbered:",
    ),
    st.Page(
        "app_pages/03_Subscriber_Details.py",
        title="Карточка абонента",
        icon=":material/person_search:",
    ),
    st.Page(
        "app_pages/04_Model_Performance.py", title="Качество моделей", icon=":material/insights:"
    ),
    st.Page("app_pages/05_Monitoring.py", title="Мониторинг", icon=":material/monitor_heart:"),
]
page = st.navigation(pages)
state.render_sidebar()
state.render_banners()
page.run()
