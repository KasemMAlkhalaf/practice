"""
RU Liquidity Sentinel — М5: Средства федерального казначейства
Сигналы: MAD delta ЕКС, MAD размещений, флаг бюджетного оттока.
"""

import pandas as pd
import numpy as np
from config import BUDGET_DRAIN_THRESHOLD
from modules.normalization import mad_score, stress_probability


def compute_m5_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Принимает еженедельный DataFrame с колонками:
      eks_balance_bln, eks_delta_bln, placement_bln, flag_budget_drain

    Возвращает DataFrame с добавленными сигналами:
      mad_score_cbr       — MAD-нормализованный delta ЕКС
      mad_score_roskazna  — MAD-нормализованные размещения
      flag_budget_drain   — резкий отток > 300 млрд
      m5_composite        — агрегированный сигнал М5 [0, 1]

    Экономическая логика:
    ─────────────────────
    Отток ЕКС (delta < 0) → средства уходят с корсчетов банков в бюджет
        = нехватка ликвидности в системе.
    Рост размещений казначейства → противоположный эффект, нейтрализует.
    """
    out = df.copy()

    # Пересэмплируем на рабочие дни
    out = out.resample("B").last().ffill()

    # MAD delta ЕКС — инвертируем: отток (отрицательный delta) = стресс
    out["mad_score_cbr"] = mad_score(
        -out["eks_delta_bln"],  # инверсия: отток → высокий z-score
        window=156,             # ~3 года недельных данных
        min_per=26,
    )

    # MAD размещений — тоже инвертируем: меньше размещений = стресс
    out["mad_score_roskazna"] = mad_score(
        -out["placement_bln"],
        window=156,
        min_per=26,
    )

    # Флаг бюджетного оттока
    if "flag_budget_drain" not in out.columns:
        out["flag_budget_drain"] = (out["eks_delta_bln"] < -BUDGET_DRAIN_THRESHOLD).astype(int)

    # Composite M5
    p_cbr      = stress_probability(out["mad_score_cbr"])
    p_roskazna = stress_probability(out["mad_score_roskazna"])
    drain_boost = out["flag_budget_drain"] * 0.15

    out["m5_composite"] = (0.60 * p_cbr + 0.40 * p_roskazna + drain_boost).clip(0, 1)
    out["m5_contrib_cbr"]      = 0.60 * p_cbr
    out["m5_contrib_roskazna"] = 0.40 * p_roskazna

    return out


def m5_latest_summary(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    return {
        "date":              str(last.name.date()),
        "eks_balance_bln":   round(float(last.get("eks_balance_bln", 0)), 1),
        "eks_delta_bln":     round(float(last.get("eks_delta_bln", 0)), 1),
        "placement_bln":     round(float(last.get("placement_bln", 0)), 1),
        "mad_cbr":           round(float(last.get("mad_score_cbr", 0)), 2),
        "mad_roskazna":      round(float(last.get("mad_score_roskazna", 0)), 2),
        "flag_budget_drain": bool(last.get("flag_budget_drain", 0)),
        "m5_composite":      round(float(last.get("m5_composite", 0)), 3),
    }