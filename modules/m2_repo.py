"""
RU Liquidity Sentinel — М2: Аукционы репо ЦБ
Сигналы: MAD cover_ratio, MAD rate_spread, флаг переспроса.
Фокус: 7-дневные аукционы как основной индикатор.
"""

import pandas as pd
import numpy as np
from modules.normalization import mad_score, stress_probability


def compute_m2_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Принимает ежедневный DataFrame с колонками:
      tenor_days, demand_bln, placement_bln, cutoff_rate, wt_rate, key_rate, cover_ratio, rate_spread

    Возвращает DataFrame с добавленными сигналами:
      mad_score_cover     — MAD-нормализованный cover ratio
      mad_score_rate_spread — MAD-нормализованный спред ставки
      flag_demand         — cover > 2.0 (переспрос)
      m2_composite        — агрегированный сигнал М2 [0, 1]
    """
    out = df.copy()

    # Фильтрация по 7-дневным аукционам (основной индикатор)
    # Если данных по тенору нет — берём все
    if "tenor_days" in out.columns:
        out_7d = out[out["tenor_days"] == 7].copy()
        if len(out_7d) < 10:  # если 7-дн. мало — берём всё
            out_7d = out.copy()
    else:
        out_7d = out.copy()

    # Пересэмплируем на рабочие дни (заполним пропуски предыдущим значением)
    out_7d = out_7d.resample("B").last().ffill()

    # MAD cover_ratio (окно 756 рабочих дней ≈ 3 года)
    out_7d["mad_score_cover"] = mad_score(
        out_7d["cover_ratio"],
        window=756,
        min_per=60,
    )

    # MAD rate_spread (ставка отсечения − ключевая ставка)
    if "rate_spread" not in out_7d.columns and "cutoff_rate" in out_7d.columns:
        out_7d["rate_spread"] = out_7d["cutoff_rate"] - out_7d["key_rate"]
    out_7d["mad_score_rate_spread"] = mad_score(
        out_7d["rate_spread"],
        window=756,
        min_per=60,
    )

    # Флаг переспроса
    out_7d["flag_demand"] = (out_7d["cover_ratio"] > 2.0).astype(int)

    # Composite M2 = 0.55 * P(cover_stress) + 0.45 * P(rate_stress)
    p_cover = stress_probability(out_7d["mad_score_cover"])
    p_rate  = stress_probability(out_7d["mad_score_rate_spread"])
    demand_boost = out_7d["flag_demand"] * 0.10

    out_7d["m2_composite"] = (0.55 * p_cover + 0.45 * p_rate + demand_boost).clip(0, 1)
    out_7d["m2_contrib_cover"] = 0.55 * p_cover
    out_7d["m2_contrib_rate"]  = 0.45 * p_rate

    return out_7d


def m2_latest_summary(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    return {
        "date":           str(last.name.date()),
        "cover_ratio":    round(float(last.get("cover_ratio", 0)), 3),
        "rate_spread":    round(float(last.get("rate_spread", 0)), 3),
        "mad_cover":      round(float(last.get("mad_score_cover", 0)), 2),
        "mad_rate":       round(float(last.get("mad_score_rate_spread", 0)), 2),
        "flag_demand":    bool(last.get("flag_demand", 0)),
        "m2_composite":   round(float(last.get("m2_composite", 0)), 3),
    }