"""Разбор листа отчётной формы КБП: шапка, столбцы по названиям, строки абонентов.

Формы выгружены из 1С в разных вариантах шаблона: столбцы переставлены, шапка
занимает 1–3 строки с объединёнными ячейками, между абонентами стоят строки-группы
(регион, статус договора) и итоги. Поэтому:

- строка шапки ищется по известным названиям («Лицевой счет», «Код» и т.п.);
- столбцы ищутся по названию и родительскому заголовку, а не по номеру;
- строка абонента — та, где в столбце лицевого счёта стоит значение формата «три буквы
  и цифры». Строки-группы, итоги и строки договоров под счётом этому формату не отвечают.

Функции работают с листом, прочитанным как есть (``pd.read_excel(..., header=None)``),
и ничего не читают с диска: так их легко проверять на маленьких синтетических таблицах.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_LETTERS = "A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі"
# Лицевой счёт: три буквы и от 1 до 9 цифр.
ACCOUNT_RE = re.compile(rf"^[{_LETTERS}]{{3}}\d{{1,9}}$")
# Латинские буквы, которые в счетах выглядят как кириллические: приводим к кириллице,
# чтобы один и тот же счёт совпадал в формах 310 и 501.
_HOMOGLYPHS = str.maketrans("ABCEHKMOPTXY", "АВСЕНКМОРТХУ")

# Названия, по которым узнаётся строка шапки (нижняя строка многоуровневой шапки).
KEY_LABELS = (
    "лицевой счет",
    "код",
    "контрагент код",
    "договор контрагента, вид услуги",
    "вид услуги, договор контрагента",
)
# Родительские заголовки, под которыми в иерархических шаблонах прячется лицевой счёт.
HIERARCHY_PARENTS = ("лицевой счет", "контрагент код")


def cell_text(value: object) -> str:
    """Текст ячейки без лишних пробелов; пустая строка для пустых ячеек и NaT."""
    if value is None:
        return ""
    if isinstance(value, float | np.floating) and np.isnan(value):
        return ""
    if value is pd.NaT:
        return ""
    return " ".join(str(value).split())


def norm(text: str) -> str:
    """Нормализованное название: нижний регистр, «ё» → «е», одиночные пробелы."""
    return " ".join(text.lower().replace("ё", "е").split())


def is_number(value: object) -> bool:
    if isinstance(value, bool | np.bool_):
        return False
    if isinstance(value, int | np.integer):
        return True
    return isinstance(value, float | np.floating) and not np.isnan(value)


def normalize_account(text: str) -> str | None:
    """Привести лицевой счёт к единому виду; None, если это не лицевой счёт."""
    text = text.strip().replace(" ", "")
    if not ACCOUNT_RE.match(text):
        return None
    return text.upper().translate(_HOMOGLYPHS)


@dataclass(frozen=True)
class Header:
    """Шапка листа: где она стоит и как называются столбцы."""

    leaf_row: int  # нижняя строка шапки; данные начинаются со следующей
    labels: tuple[str, ...]  # собственное название столбца (нормализованное) или ""
    parents: tuple[str, ...]  # родительские заголовки над столбцом через " / "

    @property
    def data_start(self) -> int:
        return self.leaf_row + 1


@dataclass(frozen=True)
class Field:
    """Правило поиска столбца: по названию и (необязательно) по родительскому заголовку."""

    name: str
    labels: tuple[str, ...]
    parents: tuple[str, ...] = ()
    startswith: bool = False

    def matches(self, label: str, parent: str) -> bool:
        if not label:
            return False
        ok = label.startswith(self.labels) if self.startswith else label in self.labels
        return ok and (not self.parents or any(p in parent for p in self.parents))


def _row_texts(raw: pd.DataFrame, row: int) -> list[str]:
    return [cell_text(v) if not is_number(v) else "" for v in raw.iloc[row].tolist()]


def find_header(raw: pd.DataFrame, max_rows: int = 40) -> Header | None:
    """Найти шапку: строку с известными названиями столбцов и её родительские строки."""
    candidates = [
        i
        for i in range(min(max_rows, len(raw)))
        if any(norm(t) in KEY_LABELS for t in _row_texts(raw, i))
    ]
    if not candidates:
        return None
    # Нижняя строка шапки: последняя строка с ключевыми названиями в одном блоке шапки.
    leaf = max(i for i in candidates if i <= candidates[0] + 3)

    parent_rows: list[int] = []
    for i in range(leaf - 1, max(leaf - 3, -1), -1):
        if sum(bool(t) for t in _row_texts(raw, i)) < 2:
            break
        parent_rows.insert(0, i)

    leaf_texts = [norm(t) for t in _row_texts(raw, leaf)]
    own_parents = [[norm(t) for t in _row_texts(raw, r)] for r in parent_rows]
    filled_parents = []
    for texts in own_parents:  # объединённые ячейки: значение протягиваем вправо
        current, filled = "", []
        for t in texts:
            current = t or current
            filled.append(current)
        filled_parents.append(filled)

    labels, parents = [], []
    for j, leaf_text in enumerate(leaf_texts):
        own = leaf_text
        if not own:  # заголовок, объединённый по вертикали («Пеня», «Гос. пошлина»)
            own = next((row[j] for row in reversed(own_parents) if row[j]), "")
        chain: list[str] = []
        for row in filled_parents:
            if row[j] and row[j] != own and (not chain or chain[-1] != row[j]):
                chain.append(row[j])
        labels.append(own)
        parents.append(" / ".join(chain))
    return Header(leaf_row=leaf, labels=tuple(labels), parents=tuple(parents))


def map_columns(header: Header, fields: Sequence[Field]) -> dict[str, int]:
    """Номера столбцов для правил ``fields`` (первое совпадение слева направо)."""
    found: dict[str, int] = {}
    for f in fields:
        for j, (label, parent) in enumerate(zip(header.labels, header.parents, strict=True)):
            if f.matches(label, parent):
                found[f.name] = j
                break
    return found


def account_column(header: Header) -> tuple[int, bool] | None:
    """Столбец лицевого счёта и признак иерархического шаблона.

    В иерархических шаблонах (Костанай, часть Караганды) счёт и договоры под ним стоят
    в одном столбце под заголовком «Лицевой счет / Договор контрагента, Вид услуги».
    """
    for j, label in enumerate(header.labels):
        if label in ("лицевой счет", "код", "контрагент код"):
            return j, False
    for j, (label, parent) in enumerate(zip(header.labels, header.parents, strict=True)):
        if "договор контрагента" in label and any(p in parent for p in HIERARCHY_PARENTS):
            return j, True
    return None


def to_number(values: pd.Series) -> pd.Series:
    """Числа из ячеек: числа как есть, строки вида «1 234,56» разбираются, остальное — NaN."""
    values = values.where(~values.map(lambda v: isinstance(v, bool | np.bool_)))
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    rest = numbers.isna() & values.notna()
    if rest.any():
        cleaned = (
            values[rest]
            .astype(str)
            .str.replace(r"[\s\xa0]", "", regex=True)
            .str.replace(",", ".", regex=False)
        )
        numbers[rest] = pd.to_numeric(cleaned, errors="coerce")
    return numbers


def to_date(values: pd.Series) -> pd.Series:
    """Даты из ячеек: даты Excel, строки «дд.мм.гггг» и год числом или строкой («2015»)."""
    unit = "datetime64[us]"  # одно разрешение для всех частей (pandas 3 разбирает в мкс)
    out = pd.Series(pd.NaT, index=values.index, dtype=unit)
    is_date = values.map(lambda v: hasattr(v, "year") and hasattr(v, "month"))
    if is_date.any():
        out[is_date] = pd.to_datetime(values[is_date], errors="coerce").astype(unit)
    rest = values[~is_date & values.notna()]
    if rest.empty:
        return out
    text = rest.map(cell_text)
    text = text[text != ""]
    year = text.str.fullmatch(r"(19|20)\d{2}(\.0)?")
    if year.any():
        years = text[year].str[:4] + "-01-01"
        out[years.index] = pd.to_datetime(years, format="%Y-%m-%d", errors="coerce").astype(unit)
    other = text[~year]
    if not other.empty:
        parsed = pd.to_datetime(other, dayfirst=True, format="mixed", errors="coerce")
        out[other.index] = parsed.astype(unit)
    return out


def to_text(values: pd.Series) -> pd.Series:
    """Текст ячеек без лишних пробелов; пустые — None."""
    out = values.map(cell_text)
    return out.where(out != "", None)


@dataclass
class ParsedSheet:
    """Строки абонентов листа: столбец ``account`` и поля формы."""

    rows: pd.DataFrame
    issues: list[str] = field(default_factory=list)
    hierarchical: bool = False


def subscriber_rows(
    raw: pd.DataFrame, header: Header, account_col: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Строки абонентов (столбцы как в листе) и их нормализованные лицевые счета."""
    body = raw.iloc[header.data_start :]
    cells = body.iloc[:, account_col]
    text = cells.where(cells.map(lambda v: isinstance(v, str))).astype("string")
    text = text.str.replace(r"\s+", "", regex=True)
    keep = text.str.fullmatch(ACCOUNT_RE.pattern).fillna(False).astype(bool)
    accounts = text[keep].str.upper().str.translate(_HOMOGLYPHS).astype(str)
    return body.loc[keep], accounts
