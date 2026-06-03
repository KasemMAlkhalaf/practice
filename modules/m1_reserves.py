"""
RU Liquidity Sentinel — М1: Усреднение обязательных резервов
Сигналы: MAD-спред, MAD-RUONIA, флаг конца периода усреднения.
"""

import pandas as pd
import numpy as np
from modules.normalization import mad_score


def compute_m1_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Принимает месячный DataFrame с колонками:
      mandatory_reserves, actual_balances, spread, ruonia_avg, key_rate, end_of_period_flag

    Возвращает DataFrame с добавленными сигналами:
      mad_score_spread   — MAD-нормализованный спред
      mad_score_ruonia   — MAD-нормализованная RUONIA
      flag_end_of_period — флаг конца периода
      m1_composite       — агрегированный сигнал M1 [0, 1]
    """
    out = df.copy()

    # MAD-нормализация спреда (окно 36 месяцев ≈ 3 года)
    out["mad_score_spread"] = mad_score(
        out["spread"],
        window=36,
        min_per=12,
    )

    # MAD-нормализация RUONIA
    out["mad_score_ruonia"] = mad_score(
        out["ruonia_avg"],
        window=36,
        min_per=12,
    )

    # Флаг конца периода усреднения (приходит из источника или из даты)
    if "end_of_period_flag" not in out.columns:
        out["end_of_period_flag"] = 0

    # Composite M1 = 0.6 * P(spread_stress) + 0.4 * P(ruonia_stress)
    # Обоснование: спред — прямой индикатор избыточного спроса на ликвидность,
    # RUONIA — рыночная ставка, подтверждающий сигнал.
    from modules.normalization import stress_probability
    p_spread = stress_probability(out["mad_score_spread"])
    p_ruonia = stress_probability(out["mad_score_ruonia"])
    eop_boost = out["end_of_period_flag"] * 0.15

    out["m1_composite"] = (0.60 * p_spread + 0.40 * p_ruonia + eop_boost).clip(0, 1)

    # Contribution label для SHAP-визуализации
    out["m1_contrib_spread"] = 0.60 * p_spread
    out["m1_contrib_ruonia"] = 0.40 * p_ruonia

    return out


def m1_latest_summary(df: pd.DataFrame) -> dict:
    """Возвращает краткую сводку последнего наблюдения."""
    last = df.iloc[-1]
    return {
        "date":            str(last.name.date()),
        "spread_bln":      round(float(last.get("spread", 0)), 1),
        "ruonia":          round(float(last.get("ruonia_avg", 0)), 2),
        "mad_spread":      round(float(last.get("mad_score_spread", 0)), 2),
        "mad_ruonia":      round(float(last.get("mad_score_ruonia", 0)), 2),
        "m1_composite":    round(float(last.get("m1_composite", 0)), 3),
        "end_of_period":   bool(last.get("end_of_period_flag", 0)),
    }