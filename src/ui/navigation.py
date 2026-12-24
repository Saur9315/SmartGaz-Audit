"""Автоподключение страниц из app_pages/.

Чтобы добавить страницу, создайте файл ``app_pages/NN_Name.py`` (NN — порядок в меню)
и объявите в нём две константы на уровне модуля::

    PAGE_TITLE = "Моя страница"
    PAGE_ICON = ":material/insights:"   # иконки: https://fonts.google.com/icons

Править app.py не нужно. Константы читаются через ``ast`` без выполнения файла.
Файлы, имя которых не начинается с цифры (например ``_draft.py``), в меню не попадают.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ICON = ":material/article:"


@dataclass(frozen=True)
class PageInfo:
    path: Path
    title: str
    icon: str
    declared: bool  # объявлены ли PAGE_TITLE и PAGE_ICON в файле


def _string_constants(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    constants = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            constants[node.targets[0].id] = node.value.value
    return constants


def read_page_info(path: Path) -> PageInfo:
    constants = _string_constants(path)
    fallback = path.stem.split("_", 1)[-1].replace("_", " ")
    return PageInfo(
        path=path,
        title=constants.get("PAGE_TITLE", fallback),
        icon=constants.get("PAGE_ICON", DEFAULT_ICON),
        declared={"PAGE_TITLE", "PAGE_ICON"} <= constants.keys(),
    )


def discover_pages(directory: Path) -> list[PageInfo]:
    """Страницы в порядке имён файлов: 01_…, 02_…"""
    return [read_page_info(p) for p in sorted(directory.glob("[0-9]*.py"))]
