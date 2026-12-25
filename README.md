# SmartGas Audit

ML-система для приоритизации проверок абонентов газоснабжения: ранжирует абонентов по риску,
чтобы в ограниченный список из **K проверок** попало как можно больше подтверждённых нарушений.
Главная метрика: **Precision@K**.

Учебный командный проект курса *AI systems and MLOps*. Полное ТЗ и роли команды: [PROJECT.md](PROJECT.md).

> **DEMO DATA.** Публичное приложение работает на синтетических данных (`data/sample/`),
> сгенерированных скриптом. Это не реальные наблюдения абонентов. Реальные данные в репозиторий не попадают.

**Приложение:** https://smartgaz-audit-8tn4p3k2rbxez4avakytpf.streamlit.app/ (обновляется автоматически после каждого merge в `main`)

## Что внутри

| Подход | Когда работает | Объяснения |
|---|---|---|
| Baseline (правила) | всегда, без обучения | вклад каждого правила |
| Isolation Forest | без меток (поиск аномалий) | нет (фиктивных объяснений не показываем) |
| XGBoost | если есть результаты прошлых проверок | SHAP |

Страницы приложения: Главная, Обзор, Оценка риска (TOP-K для контролёров, выгрузка CSV),
Карточка абонента, Качество моделей, Мониторинг (дрейф PSI, качество данных).

## Быстрый старт

Нужен Python 3.12 или новее.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```

Демо-данные и обученные на них модели уже лежат в репозитории, поэтому приложение запускается сразу.

## Обучение и оценка

```bash
python scripts/make_demo_data.py              # пересоздать DEMO DATA (детерминированно, seed=42)
python scripts/train.py --model all           # baseline, isolation_forest, xgboost
python scripts/train.py --model xgboost
python scripts/evaluate.py --model all        # метрики на test + сверка с metadata.json
```

Модели сохраняются в `models/<scope>/<model>/`: `model.joblib`, `metadata.json` (тип, дата, отпечаток
данных, признаки, гиперпараметры, метрики, seed, версии библиотек) и `test_predictions.csv`.
Приложение модели не обучает, только загружает.

Разбиение train/test по умолчанию **по времени**: признаки считаются только по показаниям до даты проверки,
в test уходят самые поздние проверки. Так модель оценивается на «будущем» без утечки.

## Свои данные

Все источники приводятся к канонической схеме (`src/data/schema.py`): таблица показаний
(`subscriber_id`, `reading_date`, `consumption` или `meter_reading`, опционально `region`,
`subscriber_type`, `meter_id`) и необязательная таблица проверок (`subscriber_id`,
`inspection_date`, `violation_label`).

- **CSV/Parquet в «длинном» формате:** `source = "csv"` и сопоставление колонок в `[data.column_mapping]`
  (пример в `configs/default.toml`).
- **Открытый датасет SGCC** (хищения электроэнергии): положите `data.csv` в `data/raw/sgcc/` и запустите
  `python scripts/train.py --model all --config configs/sgcc.toml`, приложение —
  `SMARTGAS_CONFIG=configs/sgcc.toml streamlit run app.py`.
- **Реальные данные КБП** (юрлица, обезличены): положите файлы из закрытой папки команды в
  `data/processed/kbp/` и обучите модели: `python scripts/train.py --model all --config configs/kbp.toml`.
  Подробности, правила и открытые вопросы: [docs/kbp_data.md](docs/kbp_data.md).
- **Новый формат:** адаптер в `src/data/adapters/` (см. docstring `__init__.py`).

Реальные данные кладите только в `data/raw/` (оригиналы) и `data/processed/` (обезличенные),
модели на них сохраняются в `models/local/`. Все три папки в `.gitignore`.

**Какие данные показывает приложение.** При запуске `streamlit run app.py` приложение само находит
источники, для которых файл данных есть на диске: реальные идут первыми, демо последними. Если
источников несколько, в боковой панели появляется переключатель «Данные». На Streamlit Cloud реальных
файлов нет, поэтому публичная ссылка всегда работает на DEMO DATA. Переменная `SMARTGAS_CONFIG`
закрепляет один источник и отключает переключатель.

## Деплой на Streamlit Community Cloud

1. Запушьте репозиторий на GitHub (ветка `main`).
2. На [share.streamlit.io](https://share.streamlit.io) нажмите **Create app** и выберите
   «Deploy a public app from GitHub».
3. Укажите репозиторий, ветку `main` и файл `app.py`; при желании задайте свой адрес (subdomain).
4. В **Advanced settings** выберите **Python 3.12**. Потом версию Python можно сменить только удалив
   и заново создав приложение.
5. Нажмите **Deploy** и в логах сборки убедитесь, что используется Python 3.12.

Streamlit Cloud ставит зависимости из `requirements.txt` и **автоматически обновляет приложение**
после каждого push в подключённую ветку. Секреты не нужны.

## CI (GitHub Actions)

- `ci.yml`: Ruff (линтер и форматирование), Pytest, проверка импортов. Python 3.12, 3.13, 3.14.
- `deploy-check.yml`: окружение как на Streamlit Cloud (только `requirements.txt`). Проверяет, что в git
  нет реальных данных, демо-модели загружаются и воспроизводят метрики, все страницы открываются.

Локально то же самое:

```bash
ruff check . && ruff format --check . && pytest
```

## Структура

```
app.py                  точка входа: навигация, боковая панель, плашки DEMO
app_pages/              страницы 01–05 (новые подключаются автоматически)
configs/                конфиги (default.toml — демо, sgcc.toml — SGCC)
src/data/               адаптеры источников, валидация, предобработка, генератор DEMO DATA
src/features/           признаки (реестр, без утечки из будущего)
src/models/             RiskModel и три модели, артефакты, пайплайн обучения
src/evaluation/         метрики @K, PR-AUC; разбиение train/test
src/monitoring/         дрейф (PSI), качество во времени
src/visualization/      Plotly-графики
src/ui/                 общий код страниц Streamlit
scripts/                CLI: make_demo_data, train, evaluate
tests/                  pytest: модули, контрактные тесты реестров, smoke-тест всех страниц
notebooks/              исследования (EDA, разбор ошибок); не проверяются линтером
docs/                   документы проекта: бизнес-кейс, контракт данных, model card
data/sample/            DEMO DATA (в git); data/raw, data/processed — нет
models/demo/            модели на DEMO DATA (в git); models/local — нет
```

Страницы лежат в `app_pages/`, а не в `pages/`: при папке `pages/` Streamlit включает старый режим
многостраничности, и общая боковая панель на страницах пропадает.

## Команда

Роли и зоны ответственности: [PROJECT.md, раздел 10.1](PROJECT.md).

- **[CONTRIBUTING.md](CONTRIBUTING.md)**: как поставить окружение, рабочий цикл (ветка → PR → ревью),
  правила и пошаговые инструкции: добавить признак, модель, источник данных, страницу, график.
- **[CLAUDE.md](CLAUDE.md)**: правила проекта для ИИ-ассистентов (Claude Code читает его автоматически).
- Владельцы зон назначаются ревьюерами автоматически (`.github/CODEOWNERS`).
- Задачи ведём в GitHub Issues (шаблоны «Задача» и «Ошибка»).
