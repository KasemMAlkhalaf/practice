"""
RU Liquidity Sentinel — MAD-нормализация
MAD (Median Absolute Deviation) — робастная нормализация,
устойчивая к выбросам (именно к тем стресс-событиям, которые мы ищем).
"""

import numpy as np
import pandas as pd
from config import MAD_SCALE_CONSTANT, MAD_CLIP_LOW, MAD_CLIP_HIGH


def mad_score(
    series:    pd.Series,
    window:    int  = 756,
    min_per:   int  = 30,
    clip_low:  float = MAD_CLIP_LOW,
    clip_high: float = MAD_CLIP_HIGH,
) -> pd.Series:
    """
    Вычисляет MAD-нормализованный z-score для временного ряда.

    Формула: z = (x - median_window) / (1.4826 * MAD_window)

    Параметры
    ---------
    series    : исходный временной ряд
    window    : ширина скользящего окна (дней или периодов)
    min_per   : минимальное количество наблюдений в окне
    clip_low  : нижний клип (обычно -3 σ)
    clip_high : верхний клип (обычно +8 σ — выбросы важны как стресс-сигнал)

    Возвращает
    ----------
    pd.Series с MAD z-score [-3, +8]
    """
    def rolling_mad(x: np.ndarray) -> float:
        med = np.median(x)
        return np.median(np.abs(x - med))

    rolling_med = series.rolling(window, min_periods=min_per).median()
    rolling_mad_val = series.rolling(window, min_periods=min_per).apply(
        rolling_mad, raw=True
    )

    z = (series - rolling_med) / (MAD_SCALE_CONSTANT * rolling_mad_val + 1e-9)
    return z.clip(clip_low, clip_high)


def stress_probability(mad_z: float | pd.Series) -> float | pd.Series:
    """
    Преобразует MAD z-score → вероятность стресса [0, 1].
    Использует логистическую функцию: P(stress) = 1 / (1 + exp(-(z - 1) * 0.8))
    z=-3  → ~0.02  (очень низкий стресс)
    z= 0  → ~0.31  (нейтраль)
    z=+2  → ~0.71  (повышенный)
    z=+5  → ~0.97  (высокий стресс)
    """
    return 1 / (1 + np.exp(-(mad_z - 1.0) * 0.8))


def normalize_to_lsi(
    *mad_scores: pd.Series,
    weights:     list[float] | None = None,
) -> pd.Series:
    """
    Взвешенная сумма нормализованных MAD-сигналов → LSI [0, 100].

    Каждый MAD z-score [-3, +8] сначала конвертируется в P(stress) [0,1],
    затем взвешенная сумма масштабируется в [0, 100].
    """
    if weights is None:
        weights = [1.0 / len(mad_scores)] * len(mad_scores)
    assert abs(sum(weights) - 1.0) < 1e-6, "Веса должны суммироваться в 1.0"

    result = None
    for score, w in zip(mad_scores, weights):
        p = stress_probability(score)
        if result is None:
            result = p * w
        else:
            result = result + p * w

    return (result * 100).clip(0, 100)