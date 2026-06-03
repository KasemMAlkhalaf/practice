"""
RU Liquidity Sentinel — Агрегационный слой: Liquidity Stress Index (LSI)

Метод: Взвешенная сумма с корректировкой на сезонность
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Обоснование выбора метода:
  1. Отсутствие размеченных обучающих данных (стресс/не-стресс — субъективно).
  2. Требование регуляторной интерпретируемости: каждый вклад должен быть
     явно и однозначно рассчитан.
  3. Сильные domain-знания позволяют калибровать веса без ML.
  4. Sensitivity analysis показывает устойчивость к изменению весов ±20%.

Формула:
  LSI_base = Σ w_i * P_stress_i(mad_z_i) * 100
  LSI = clip(LSI_base * Seasonal_Factor, 0, 100)

  P_stress(z) = 1 / (1 + exp(-(z - 1) * 0.8))  — логистическая функция

Интерпретируемость (SHAP-эквивалент):
  contrib_i = w_i * P_stress_i * 100 * Seasonal_Factor / LSI
"""

import numpy as np
import pandas as pd
from typing import Optional
from config import (
    MODULE_WEIGHTS, LSI_THRESHOLDS, LSI_STATUS_LABELS, LSI_STATUS_COLORS,
    SEASONAL_FACTOR_MAX,
)
from modules.normalization import stress_probability


# ═══════════════════════════════════════════════════════════════════════════════
# ОСНОВНОЙ РАСЧЁТ LSI
# ═══════════════════════════════════════════════════════════════════════════════

def compute_lsi(
    m1_composite:     pd.Series,
    m2_composite:     pd.Series,
    m3_composite:     pd.Series,
    m5_composite:     pd.Series,
    seasonal_factor:  pd.Series,
    weights:          Optional[dict] = None,
) -> pd.DataFrame:
    """
    Вычисляет LSI и вклады каждого модуля на общей временной шкале.

    Все входные Series выравниваются по индексу через reindex + ffill.
    Seasonal_Factor применяется как мультипликатор.

    Возвращает DataFrame с колонками:
      lsi, status, contrib_m1..m5, seasonal_factor
    """
    w = weights or MODULE_WEIGHTS
    assert abs(sum(w.values()) - 1.0) < 1e-6, "Веса должны суммироваться в 1.0"

    # Выравниваем все ряды на единую временную шкалу M2 (самая плотная)
    idx = m2_composite.index
    m1 = m1_composite.reindex(idx).ffill().bfill()
    m2 = m2_composite.reindex(idx).ffill().bfill()
    m3 = m3_composite.reindex(idx).ffill().bfill()
    m5 = m5_composite.reindex(idx).ffill().bfill()
    sf = seasonal_factor.reindex(idx).ffill().bfill().fillna(1.0)

    # Базовый LSI = взвешенная сумма composite-сигналов * 100
    lsi_base = (
        w["m1"] * m1 +
        w["m2"] * m2 +
        w["m3"] * m3 +
        w["m5"] * m5
    ) * 100

    # Финальный LSI с сезонным множителем
    lsi = (lsi_base * sf).clip(0, 100)

    # Вклады каждого модуля (SHAP-equivalent)
    # contrib_i = w_i * m_i * 100 * sf  (в единицах LSI)
    contrib_m1 = (w["m1"] * m1 * 100 * sf).clip(0, None)
    contrib_m2 = (w["m2"] * m2 * 100 * sf).clip(0, None)
    contrib_m3 = (w["m3"] * m3 * 100 * sf).clip(0, None)
    contrib_m5 = (w["m5"] * m5 * 100 * sf).clip(0, None)

    # Нормировка вкладов под итоговый LSI (если LSI > 0)
    total_contrib = contrib_m1 + contrib_m2 + contrib_m3 + contrib_m5
    scale = lsi / total_contrib.replace(0, 1)
    contrib_m1 *= scale
    contrib_m2 *= scale
    contrib_m3 *= scale
    contrib_m5 *= scale

    # Статус
    status = lsi.apply(_lsi_status)

    return pd.DataFrame({
        "lsi":            lsi.round(1),
        "status":         status,
        "contrib_m1":     contrib_m1.round(2),
        "contrib_m2":     contrib_m2.round(2),
        "contrib_m3":     contrib_m3.round(2),
        "contrib_m5":     contrib_m5.round(2),
        "seasonal_factor": sf.round(3),
    }, index=idx)


def _lsi_status(val: float) -> str:
    for status, (lo, hi) in LSI_THRESHOLDS.items():
        if lo <= val < hi:
            return status
    return "red"


# ═══════════════════════════════════════════════════════════════════════════════
# SENSITIVITY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def sensitivity_analysis(
    m1_composite:    pd.Series,
    m2_composite:    pd.Series,
    m3_composite:    pd.Series,
    m5_composite:    pd.Series,
    seasonal_factor: pd.Series,
    perturbation:    float = 0.20,
) -> pd.DataFrame:
    """
    Проверяет устойчивость LSI при изменении весов ±perturbation (20%).

    Для каждого модуля:
      - увеличиваем его вес на 20%, перераспределяем остальные пропорционально
      - вычисляем LSI_max и LSI_min
      - репортируем диапазон

    Возвращает DataFrame с последними значениями LSI при разных весах.
    """
    base_lsi = compute_lsi(
        m1_composite, m2_composite, m3_composite, m5_composite, seasonal_factor
    )["lsi"]

    results = {"base": base_lsi.iloc[-252:].mean()}  # среднее за последний год

    for module in ("m1", "m2", "m3", "m5"):
        for direction, sign in [("up", 1), ("down", -1)]:
            perturbed = {}
            for k, v in MODULE_WEIGHTS.items():
                if k == module:
                    perturbed[k] = v * (1 + sign * perturbation)
                else:
                    perturbed[k] = v

            # Нормировка
            total = sum(perturbed.values())
            perturbed = {k: v / total for k, v in perturbed.items()}

            lsi_p = compute_lsi(
                m1_composite, m2_composite, m3_composite, m5_composite,
                seasonal_factor, weights=perturbed
            )["lsi"]
            results[f"{module}_{direction}"] = lsi_p.iloc[-252:].mean()

    df = pd.DataFrame([results])
    df["max_deviation"] = df.drop(columns=["base"]).max(axis=1) - df["base"]
    df["min_deviation"] = df.drop(columns=["base", "max_deviation"]).min(axis=1) - df["base"]
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# ТЕКСТОВОЕ ОБЪЯСНЕНИЕ LSI
# ═══════════════════════════════════════════════════════════════════════════════

def lsi_explanation(
    lsi_value:    float,
    contribs:     dict,
    seasonal_f:   float,
    active_flags: dict,
) -> str:
    """Формирует краткое текстовое объяснение значения LSI."""
    status_label = LSI_STATUS_LABELS[_lsi_status(lsi_value)]
    top_driver = max(contribs, key=lambda k: contribs[k])
    driver_names = {
        "contrib_m1": "М1 (резервы)",
        "contrib_m2": "М2 (репо ЦБ)",
        "contrib_m3": "М3 (ОФЗ)",
        "contrib_m5": "М5 (казначейство)",
    }
    driver_label = driver_names.get(top_driver, top_driver)

    flags_str = ", ".join(
        f"{k}={v}" for k, v in active_flags.items() if v
    ) or "нет активных флагов"

    return (
        f"LSI = {lsi_value:.1f} ({status_label}). "
        f"Главный драйвер: {driver_label} ({contribs[top_driver]:.1f} пт). "
        f"Сезонный множитель: {seasonal_f:.2f}. "
        f"Активные флаги: {flags_str}."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# ТОЧКА ВХОДА
# ═══════════════════════════════════════════════════════════════════════════════

def compute_full_lsi(signals: dict) -> pd.DataFrame:
    """
    Принимает словарь обработанных сигналов из всех модулей.
    Возвращает полный DataFrame с LSI.

    signals = {
        "m1": DataFrame с m1_composite,
        "m2": DataFrame с m2_composite,
        "m3": DataFrame с m3_composite,
        "m4": DataFrame с seasonal_factor,
        "m5": DataFrame с m5_composite,
    }
    """
    return compute_lsi(
        m1_composite    = signals["m1"]["m1_composite"],
        m2_composite    = signals["m2"]["m2_composite"],
        m3_composite    = signals["m3"]["m3_composite"],
        m5_composite    = signals["m5"]["m5_composite"],
        seasonal_factor = signals["m4"]["seasonal_factor"],
    )