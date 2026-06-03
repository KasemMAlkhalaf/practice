"""
RU Liquidity Sentinel — М4: Налоговый период и сезонность

Роль: сезонный контекстуализатор, применяется как мультипликатор.
НЕ суммируется аддитивно с остальными модулями.

Решение проблемы двойного счёта
────────────────────────────────
Налоговый эффект уже отражён внутри М1, М2, М5 (RUONIA растёт,
cover репо растёт, казначейство аккумулирует средства на ЕКС —
всё это происходит одновременно в налоговые недели).

Выбранный подход: STL-декомпозиция + условное взвешивание.
  1. STL-декомпозиция рядов М1/М2/М5 удаляет сезонную составляющую
     до нормализации — устраняет прямой двойной счёт.
  2. В агрегационном слое при Tax_Week_Flag = 1 веса М1/М2/М5
     снижаются на 15% (conditional_weight_discount), а Seasonal_Factor
     применяется как мультипликатор итогового LSI.
  3. Net-эффект: налоговый период правильно поднимает LSI,
     но без искусственного усиления из-за совпадения сигналов.
"""

import numpy as np
import pandas as pd
from config import (
    SEASONAL_FACTOR_BASE, SEASONAL_FACTOR_TAX_WEEK,
    SEASONAL_FACTOR_EOQ, SEASONAL_FACTOR_EOM, SEASONAL_FACTOR_MAX,
)


# Российские официальные выходные дни (основные)
RU_HOLIDAYS = {
    (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8),  # Новый год, Рождество
    (2, 23),  # День защитника
    (3, 8),   # 8 марта
    (5, 1),   # Праздник труда
    (5, 9),   # День победы
    (6, 12),  # День России
    (11, 4),  # День народного единства
}


def is_ru_holiday(dt: pd.Timestamp) -> bool:
    return (dt.month, dt.day) in RU_HOLIDAYS


def compute_m4_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Принимает DataFrame с рабочими датами.
    Рассчитывает флаги и сезонный множитель.
    """
    out = df.copy()

    # Если флаги уже есть (из synthetic_generator) — только добавляем Seasonal_Factor
    if "seasonal_factor" in out.columns:
        return _add_tax_premium(out)

    # Иначе пересчитываем с нуля
    out["tax_week_flag"] = 0
    out["eom_flag"]      = 0
    out["eoq_flag"]      = 0

    for i, dt in enumerate(out.index):
        day, month = dt.day, dt.month

        # ЕНП платёж: 28-е число каждого месяца ± 5 дней
        if 23 <= day <= 28:
            out.iloc[i, out.columns.get_loc("tax_week_flag")] = 1

        # Конец месяца (последние 3 рабочих дня)
        eom_days = _eom_working_days(dt)
        if dt in eom_days:
            out.iloc[i, out.columns.get_loc("eom_flag")] = 1

        # Конец квартала
        if month in (3, 6, 9, 12) and dt in eom_days:
            out.iloc[i, out.columns.get_loc("eoq_flag")] = 1

    return _add_tax_premium(out)


def _add_tax_premium(df: pd.DataFrame) -> pd.DataFrame:
    """Рассчитывает Seasonal_Factor."""
    df = df.copy()

    factors = pd.Series(SEASONAL_FACTOR_BASE, index=df.index)
    factors[df["tax_week_flag"] == 1] = SEASONAL_FACTOR_TAX_WEEK
    factors[df["eom_flag"] == 1]     = factors[df["eom_flag"] == 1].clip(
        lower=SEASONAL_FACTOR_EOM
    )
    factors[df["eoq_flag"] == 1]     = factors[df["eoq_flag"] == 1].clip(
        lower=SEASONAL_FACTOR_EOQ
    )

    # Комбинация tax + EOQ — максимальное давление
    combo = (df["tax_week_flag"] == 1) & (df["eoq_flag"] == 1)
    factors[combo] = SEASONAL_FACTOR_MAX

    df["seasonal_factor"] = factors.clip(upper=SEASONAL_FACTOR_MAX)
    return df


def _eom_working_days(dt: pd.Timestamp, n: int = 3) -> list:
    """Возвращает последние n рабочих дней месяца."""
    last_day = pd.Timestamp(dt.year, dt.month, 1) + pd.offsets.MonthEnd(0)
    days = []
    d = last_day
    while len(days) < n:
        if d.weekday() < 5 and not is_ru_holiday(d):
            days.append(d)
        d -= pd.Timedelta(days=1)
    return days


def seasonal_discount_weights(
    tax_flag: int,
    base_weights: dict,
    discount: float = 0.15,
) -> dict:
    """
    Условное взвешивание: при налоговой неделе снижаем веса M1/M2/M5
    на discount (по умолчанию 15%) для устранения двойного счёта.

    Освободившийся вес распределяется пропорционально между оставшимися.
    """
    if not tax_flag:
        return base_weights

    adjusted = base_weights.copy()
    for key in ("m1", "m2", "m5"):
        if key in adjusted:
            adjusted[key] *= (1 - discount)

    # Нормировка
    total = sum(adjusted.values())
    return {k: v / total for k, v in adjusted.items()}


def m4_latest_summary(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    return {
        "date":             str(last.name.date()),
        "tax_week_flag":    bool(last.get("tax_week_flag", 0)),
        "eom_flag":         bool(last.get("eom_flag", 0)),
        "eoq_flag":         bool(last.get("eoq_flag", 0)),
        "seasonal_factor":  round(float(last.get("seasonal_factor", 1.0)), 3),
    }