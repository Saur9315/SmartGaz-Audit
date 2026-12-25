# Как вносить изменения в SmartGas Audit

Документ для всех участников команды. Если что-то непонятно, спросите в комментарии к своей
задаче или PR: ответить там проще, чем разбираться в одиночку.

Роли и зоны ответственности: [PROJECT.md, раздел 10.1](PROJECT.md).

## 1. Подготовка (один раз)

1. Установите [Git](https://git-scm.com/downloads) и [Python 3.12](https://www.python.org/downloads/)
   (на Windows при установке отметьте «Add Python to PATH»).
2. Склонируйте репозиторий и поставьте окружение:

   ```bash
   git clone https://github.com/Saur9315/SmartGaz-Audit.git
   cd SmartGaz-Audit
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements-dev.txt
   ```

3. Проверьте, что всё работает:

   ```bash
   pytest                 # все тесты зелёные
   streamlit run app.py   # приложение откроется в браузере
   ```

Каждый раз, начиная работу в новом терминале, активируйте окружение (`source .venv/bin/activate`
или `.venv\Scripts\activate`).

## 2. Рабочий цикл: одна задача — одна ветка — один PR

```bash
git switch main && git pull                 # 1. свежая версия main
git switch -c feat/monitoring-alerts        # 2. своя ветка
# ... 3. изменения ...
ruff format . && ruff check . && pytest     # 4. проверки
git add <файлы> && git commit -m "Мониторинг: алерты при значимом дрейфе"   # 5. коммит
git push -u origin feat/monitoring-alerts   # 6. отправка
```

7. На GitHub откройте **Pull Request** в `main`, заполните шаблон и сошлитесь на задачу (`Closes #12`).
8. Дождитесь зелёного CI и ревью владельца зоны (назначается автоматически через `CODEOWNERS`).
9. После одобрения нажмите **Squash and merge** и удалите ветку.

**Имена веток:** `feat/…` (новое), `fix/…` (исправление), `docs/…` (документация), `exp/…` (эксперимент).
Коротко и латиницей: `feat/real-data-adapter`, `fix/risk-table-sort`.

**Напрямую в `main` не пушим**: только через PR. Так CI и ревью ловят ошибки до того, как они
попадут в публичное приложение (Streamlit Cloud обновляется после каждого изменения `main`).

Небольшие PR проверяются быстрее и реже конфликтуют. Если задача большая, разбейте её на несколько PR.

## 3. Правила

- **Реальные данные абонентов никогда не попадают в git**, в issues, PR и чаты с ИИ-ассистентами.
  Это касается и обезличенных файлов, и скриншотов, и вывода ячеек ноутбуков.
  Оригиналы хранятся только в `data/raw/`, обезличенные файлы в `data/processed/`, модели на них
  в `models/local/` (все три папки в `.gitignore`). Ноутбук, который читает реальные данные,
  коммитьте только с очищенным выводом (Kernel → Restart Kernel and Clear Outputs). Подробнее:
  [docs/kbp_data.md](docs/kbp_data.md).
- **Не придумываем результаты.** Метрики считаются кодом, SHAP показывается только для моделей,
  которые его поддерживают, синтетика всегда помечена как DEMO DATA.
- **Признаки без утечки из будущего:** признак на дату `as_of` использует только месяцы до неё.
  Это проверяют контрактные тесты.
- **Streamlit только в UI-слое** (`app.py`, `app_pages/`, `src/ui/`). Остальной `src/` от Streamlit
  не зависит, чтобы его можно было тестировать. Это тоже проверяется тестами.
- **Тексты интерфейса на русском**, имена в коде на английском.

### Замороженные контракты

На них опирается весь проект. Меняйте только после обсуждения с техлидом (в `CODEOWNERS` эти
файлы требуют его ревью):

| Контракт | Где | Почему важен |
|---|---|---|
| Каноническая схема данных (имена колонок) | `src/data/schema.py` | на неё опираются адаптеры, признаки, модели, страницы |
| Интерфейс модели: `fit` / `score` в [0, 1] / `explain` | `src/models/base.py` | страницы и метрики работают с любой моделью одинаково |
| Формат артефакта и ключи `metadata.json` | `src/models/artifacts.py`, `src/models/training.py` | их читают страницы «Качество моделей» и «Мониторинг» |
| Ключи конфига | `src/config.py`, `configs/*.toml` | скрипты и приложение читают одинаковые настройки |
| Общие функции страниц | `src/ui/state.py` | ими пользуются все страницы |

Добавлять новое (функцию, признак, страницу, ключ конфига с значением по умолчанию) можно свободно.
Нельзя переименовывать и удалять существующее без обсуждения.

### Когда переобучать демо-модели

Если изменение влияет на данные, признаки или модели, переобучите и закоммитьте демо-модели:

```bash
python scripts/train.py --model all
python scripts/evaluate.py --model all   # должно быть «совпадают с metadata.json ✓»
```

Иначе упадёт проверка `Deploy check` в CI: она сверяет метрики сохранённых моделей с текущим кодом.
Новый признак, который модели ещё не используют, переобучения не требует.

## 4. Инструкции для типовых задач

### Добавить признак

Файл `src/features/engineering.py`: функция и строка в реестре `FEATURES`.

```python
def _winter_share(ctx: FeatureContext) -> np.ndarray:
    # Доля зимних месяцев в потреблении за последний год.
    last = ctx.values[:, -12:]
    winter = np.isin(ctx.months[-12:], WINTER_MONTHS)
    return np.nansum(last[:, winter], axis=1) / np.nansum(last, axis=1)


# строка в списке внутри FEATURES = {...}:
    FeatureSpec("winter_share_12m", "Доля зимы в годовом потреблении", 12, _winter_share),
```

- `ctx.values`: матрица «абонент × месяц» **только до даты среза**, `ctx.months`: номера месяцев
  (1–12), `ctx.attributes`: регион и тип абонента.
- `min_months`: сколько месяцев истории нужно; при меньшей истории признак автоматически NaN.
- Контрактные тесты (`tests/test_contracts.py`) сами проверят новый признак: имя, описание,
  отсутствие утечки, честность `min_months`. Тест под конкретный расчёт добавьте в `tests/test_features.py`.

### Добавить модель

1. Новый файл в `src/models/`, класс-наследник `RiskModel`:

   ```python
   class MyModel(RiskModel):
       name = "my_model"
       display_name = "Моя модель"
       requires_labels = False  # True, если нужны результаты проверок

       @classmethod
       def default_params(cls):
           return {"alpha": 1.0}

       def _fit(self, X, y):  # X — только признаки модели, y — np.ndarray или None
           ...

       def _score(self, X):  # вернуть np.ndarray; больше = выше риск
           ...
   ```

2. Зарегистрируйте класс в `MODEL_REGISTRY` (`src/models/predictor.py`) и при необходимости
   добавьте секцию `[models.my_model]` в `configs/*.toml`.
3. `python scripts/train.py --model my_model`. Модель появится в приложении сама.

Контрактные тесты проверят диапазон score, воспроизводимость, пропуски, сохранение в joblib.

### Подключить новый источник данных

1. Модуль `src/data/adapters/<name>.py` с функцией `load(cfg: DataConfig) -> RawData`, которая
   приводит данные к канонической схеме (`src/data/schema.py`).
2. Регистрация в `ADAPTERS` (`src/data/adapters/__init__.py`).
3. Маленький пример исходных данных в `ADAPTER_SAMPLES` в `tests/test_contracts.py`
   (без примера тест напомнит об этом).
4. Конфиг `configs/<name>.toml` с `source = "<name>"`.

Если данные уже в «длинном» CSV, адаптер не нужен: хватит `source = "csv"` и `[data.column_mapping]`.

### Добавить страницу

Создайте `app_pages/NN_Name.py`, где `NN` — номер в меню. Править `app.py` не нужно:

```python
"""Страница 6. Экономика проверок."""

import streamlit as st

from src.ui import state
from src.visualization import charts

PAGE_TITLE = "Экономика"
PAGE_ICON = ":material/payments:"  # иконки: https://fonts.google.com/icons

st.title(PAGE_TITLE)
active = state.get_active_model()  # выбранная в боковой панели модель
ranking = state.get_ranking(active.name)  # рейтинг абонентов
k = state.budget_k()  # бюджет проверок K
```

Полезное из `src/ui/state.py`: `get_dataset()`, `get_prepared()` (месячная матрица),
`get_snapshot()` (признаки всех абонентов), `get_artifacts()` (обученные модели),
`show_chart(fig, table)` (график и табличное представление его данных).

### Добавить график

Функцию, возвращающую `plotly.graph_objects.Figure`, кладите в `src/visualization/charts.py` и
оформляйте через `style(fig)`. Цвета берите оттуда же: у моделей фиксированные цвета, категории
риска и статусы окрашены статусными цветами и всегда подписаны. Одна ось Y на графике.
Выводите на странице через `state.show_chart(fig, table)`.

### Анализ в ноутбуке

Исследования (EDA, разбор ошибок, эксперименты) — в `notebooks/` (см. `notebooks/README.md`).
Ноутбуки не проверяются линтером. Перед коммитом очистите вывод ячеек, если там видны реальные данные.

## 5. ИИ-ассистенты (Claude Code и др.)

В корне лежит `CLAUDE.md`: Claude Code читает его автоматически и следует правилам проекта.
Проверяйте всё, что генерирует ассистент, как код коллеги: запускайте тесты и приложение.
Реальные данные абонентов ассистентам не передавайте.
