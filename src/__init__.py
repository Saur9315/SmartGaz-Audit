"""SmartGas Audit: ML-приоритизация проверок абонентов газоснабжения.

Слои пакета (сверху вниз по пайплайну):
    data → features → models → evaluation / monitoring → visualization / ui

Всё, кроме ``src.ui``, не зависит от Streamlit и тестируется обычным pytest.
"""
