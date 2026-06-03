"""
RU Liquidity Sentinel — М3: Аукционы ОФЗ
Сигналы: MAD cover_ratio, MAD yield_spread, флаги недоспроса/переспроса.
"""

import pandas as pd
import numpy as np
from modules.normalization import mad_score, stress_probability


def compute_m3_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Принимает DataFrame аукционов ОФЗ с колонками:
      offer_bln, demand_bln, placement_bln, cover_ratio,
      wt_yield, yield_spread, flag_cancelled

    Возвращает DataFrame с добавленными сигналами.

    Особенность: недоспрос (cover < 1.2) = стресс ↑
                 переспрос (cover > 2.0) = избыток ликвидности ↓
                 Отменённый аукцион = максимальный стресс-сигнал
    """
    out = df.copy()

    # Для отменённых аукционов устанавливаем cover = 0
    if "flag_cancelled" in out.columns:
        out.loc[out["flag_cancelled"] == 1, "cover_ratio"] = 0.0

    # Пересэмплируем на рабочие дни
    out = out.resample("B").last().ffill()

    # MAD cover_ratio (инвертированный для стресса: низкий cover = высокий стресс)
    # Инвертируем перед нормализацией: стресс-score = MAD(-cover)
    out["mad_score_cover"] = mad_score(
        -out["cover_ratio"],   # инверсия: недоспрос → высокий z-score
        window=756,
        min_per=30,
    )

    # MAD yield_spread
    out["mad_score_yield_spread"] = mad_score(
        out["yield_spread"],
        window=756,
        min_per=30,
    )

    # Флаги
    out["flag_nedospros"]  = (out["cover_ratio"] < 1.2).astype(int)
    out["flag_perespros"]  = (out["cover_ratio"] > 2.0).astype(int)
    out["flag_cancelled"]  = out.get("flag_cancelled", pd.Series(0, index=out.index)).astype(int)

    # Composite M3
    # Недоспрос/отмена — сильный стресс, переспрос — снижает стресс
    p_cover = stress_probability(out["mad_score_cover"])
    p_yield = stress_probability(out["mad_score_yield_spread"])

    cancel_boost  = out["flag_cancelled"] * 0.25     # отменённый аукцион = сильный сигнал
    surplus_cut   = out["flag_perespros"] * (-0.10)  # переспрос снижает сигнал

    out["m3_composite"] = (0.60 * p_cover + 0.40 * p_yield
                           + cancel_boost + surplus_cut).clip(0, 1)
    out["m3_contrib_cover"] = 0.60 * p_cover
    out["m3_contrib_yield"] = 0.40 * p_yield

    return out


def m3_latest_summary(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    return {
        "date":            str(last.name.date()),
        "cover_ratio":     round(float(last.get("cover_ratio", 0)), 3),
        "yield_spread":    round(float(last.get("yield_spread", 0)), 3),
        "mad_cover":       round(float(last.get("mad_score_cover", 0)), 2),
        "mad_yield":       round(float(last.get("mad_score_yield_spread", 0)), 2),
        "flag_nedospros":  bool(last.get("flag_nedospros", 0)),
        "flag_perespros":  bool(last.get("flag_perespros", 0)),
        "flag_cancelled":  bool(last.get("flag_cancelled", 0)),
        "m3_composite":    round(float(last.get("m3_composite", 0)), 3),
    }