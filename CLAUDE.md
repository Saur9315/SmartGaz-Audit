# CLAUDE.md

Инструкции для ИИ-ассистентов (и людей), работающих с репозиторием SmartGas Audit.

## Проект

ML-приоритизация проверок абонентов газоснабжения: модели ранжируют абонентов по риску хищения,
контролёры проверяют TOP-K. Главная метрика: Precision@K. Учебный проект курса AI systems & MLOps,
5 участников с зонами ответственности (PROJECT.md, раздел 10.1). ТЗ: PROJECT.md. Процесс: CONTRIBUTING.md.

## Команды

```bash
pip install -r requirements-dev.txt          # Python 3.12+
streamlit run app.py
pytest                                       # все тесты, включая smoke-тест страниц
ruff format . && ruff check .
python scripts/make_demo_data.py             # пересоздать DEMO DATA
python scripts/train.py --model all          # обучить baseline, isolation_forest, xgboost
python scripts/evaluate.py --model all       # метрики + сверка с metadata.json
```

## Архитектура

Пайплайн: адаптер источника → валидация → месячная матрица «абонент × месяц» → признаки на дату
среза → модель (`RiskModel`) → рейтинг → страницы Streamlit.

- `src/data/`: `schema.py` (каноническая схема), `adapters/` (реестр `ADAPTERS`), `validator.py`,
  `preprocessing.py`, `synthetic.py` (генератор DEMO DATA), `kbp/` (конвертер реальных выгрузок
  КБП из Excel в обезличенный Parquet; запуск `scripts/convert_kbp.py`, описание `docs/kbp_data.md`).
- Источник данных приложения: `available_configs()` в `src/config.py` перечисляет конфиги, у которых
  файл данных есть на диске (реальные первыми); `SMARTGAS_CONFIG` закрепляет один. Кэши в
  `src/ui/state.py` привязаны к пути конфига.
- `src/features/engineering.py`: реестр `FEATURES`; признак получает историю только до `as_of`.
- `src/models/`: `base.py` (`RiskModel`: `fit`, `score` в [0, 1], `explain`), три модели,
  `predictor.py` (реестр `MODEL_REGISTRY`, ранжирование), `artifacts.py`, `training.py` (общий
  пайплайн для train/evaluate).
- `src/evaluation/`: метрики @K и PR-AUC; разбиение train/test по времени (или по абонентам, если
  у проверок нет дат); `injection.py`: оценка на внедрённых синтетических аномалиях (ключ `injected`
  в metadata.json; единственная оценка на данных без меток, подписывать «не реальные хищения»).
- `src/monitoring/`: PSI-дрейф относительно эталона из `metadata.json`, качество во времени.
- `src/visualization/charts.py`: Plotly-графики в едином стиле. `src/ui/`: общий код страниц.
- `app.py`: навигация и боковая панель; страницы `app_pages/NN_*.py` подключаются автоматически
  по константам `PAGE_TITLE` / `PAGE_ICON`. Папка не называется `pages/` намеренно (иначе Streamlit
  включает старый режим многостраничности и общая боковая панель пропадает).

## Правила

- Streamlit импортируется только в `app.py`, `app_pages/`, `src/ui/` (проверяется тестом).
- Новые признаки, модели, адаптеры, страницы добавляются через реестры; `tests/test_contracts.py`
  проверяет их автоматически. Для нового адаптера нужен пример в `ADAPTER_SAMPLES`.
- Замороженные контракты (схема данных, интерфейс `RiskModel`, формат `metadata.json`, ключи
  конфига, `src/ui/state.py`) не переименовывать и не удалять без обсуждения; добавлять можно.
- Никаких утечек из будущего: признаки только по месяцам до даты среза; разбиение по умолчанию по времени.
- Никаких выдуманных результатов: метрики только из кода, SHAP только для моделей с `explanation_kind = "shap"`,
  синтетика всегда помечена DEMO DATA, при отсутствии модели — DEMO MODE.
- Реальные данные абонентов не коммитить и не выводить: только `data/raw/`, `data/processed/` и
  `models/local/` (в `.gitignore`). ИИ-ассистент смотрит в реальных данных только названия колонок,
  число строк и агрегаты, не печатает значения; таблицу соответствий `data/raw/kbp/id_map.csv` не
  читает. В тестах только синтетические листы.
- Если изменение влияет на данные/признаки/модели — переобучить демо-модели (`scripts/train.py --model all`),
  иначе упадёт `deploy-check` в CI.
- Тексты интерфейса и сообщения об ошибках на русском; код, имена и идентификаторы на английском.
- Стиль: ruff (длина строки 100), type hints, docstring на русском у модулей и публичных функций.
- Любое изменение сопровождается тестом; перед завершением работы: `ruff format . && ruff check . && pytest`.
