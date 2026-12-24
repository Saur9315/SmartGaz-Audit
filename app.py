"""SmartGas Audit: точка входа Streamlit.

    streamlit run app.py

app.py собирает навигацию и общие элементы (боковая панель, плашки DEMO), которые
выполняются на каждой странице. Содержимое страниц лежит в app_pages/ и src/ui/home.py
(папка не называется pages/: при таком имени Streamlit включает старый режим
многостраничности, и общая боковая панель на страницах не отрисовывается).

Новая страница подключается автоматически: достаточно файла app_pages/NN_Name.py
с константами PAGE_TITLE и PAGE_ICON (см. src/ui/navigation.py). Этот файл править не нужно.
Модели здесь не обучаются: приложение только загружает артефакты из models/.
"""

from pathlib import Path

import streamlit as st

from src.data.validator import DataValidationError
from src.ui import home, state
from src.ui.navigation import discover_pages

ROOT = Path(__file__).parent

st.set_page_config(page_title="SmartGas Audit", page_icon="🔥", layout="wide")

try:
    state.get_dataset()
except (FileNotFoundError, DataValidationError, ValueError) as exc:
    st.title("SmartGas Audit")
    st.error(f"Не удалось загрузить данные.\n\n{exc}")
    st.stop()

pages = [st.Page(home.render, title="Главная", icon=":material/home:", default=True)]
pages += [
    st.Page(info.path.relative_to(ROOT).as_posix(), title=info.title, icon=info.icon)
    for info in discover_pages(ROOT / "app_pages")
]
page = st.navigation(pages)
state.render_sidebar()
state.render_banners()
page.run()
