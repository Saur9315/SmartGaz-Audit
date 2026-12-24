# Ноутбуки

Место для исследований: разведочный анализ данных (EDA), разбор ошибок моделей, эксперименты.
Ноутбуки не проверяются линтером и не входят в приложение.

## Как начать

```bash
pip install ipykernel      # для ноутбуков в VS Code (или: pip install jupyterlab)
```

В первой ячейке подключите код проекта, чтобы использовать те же данные и признаки, что приложение:

```python
import sys
sys.path.insert(0, "..")

from src.config import load_config
from src.models.training import load_pipeline_data

data = load_pipeline_data(load_config())     # датасет, месячная матрица, примеры, разбиение
wide = data.prepared.wide                    # абонент × месяц
X, y = data.examples.X, data.examples.y      # признаки и метки проверок
```

## Правила

- Имя файла: `NN_<зона>_<тема>.ipynb`, например `01_data_eda_demo.ipynb`, `02_eval_error_analysis.ipynb`.
- Реальные данные абонентов в ноутбук не встраивайте: перед коммитом очистите вывод ячеек
  (в VS Code: «Clear All Outputs»), если там видны реальные данные.
- Если результат нужен приложению, перенесите код в `src/` и покройте тестом.
  Выводы для отчёта и презентации запишите в `docs/`.
