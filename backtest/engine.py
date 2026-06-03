"""
RU Liquidity Sentinel — Бэктест на исторических стресс-эпизодах

Валидирует систему на трёх эпизодах:
  — Декабрь 2014: рублёвый кризис, ставка → 17%
  — Февраль–март 2022: санкционный шок, ставка → 20%
  — Август 2023: ослабление рубля, ставка → 12%
"""

import pandas as pd
import numpy as np
from config import STRESS_EPISODES, LSI_THRESHOLDS


def run_backtest(lsi_df: pd.DataFrame) -> dict:
    """
    Запускает бэктест по всем трём стресс-эпизодам.

    Параметры
    ---------
    lsi_df : DataFrame с индексом datetime и колонкой 'lsi'

    Возвращает
    ----------
    dict с результатами по каждому эпизоду и сводной статистикой
    """
    results = {}
    for ep_id, ep in STRESS_EPISODES.items():
        mask = (lsi_df.index >= pd.Timestamp(ep["start"])) & \
               (lsi_df.index <= pd.Timestamp(ep["end"]))
        ep_df = lsi_df[mask].copy()

        if len(ep_df) == 0:
            results[ep_id] = {"error": "Нет данных за этот период"}
            continue

        # Основные метрики
        lsi_vals = ep_df["lsi"]
        peak_lsi    = float(lsi_vals.max())
        mean_lsi    = float(lsi_vals.mean())
        peak_date   = lsi_vals.idxmax()

        # За 14 дней до пика — опережение
        pre_peak_mask = (
            (lsi_df.index >= pd.Timestamp(ep["start"])) &
            (lsi_df.index <= peak_date - pd.Timedelta(days=14))
        )
        pre_peak_lsi = float(lsi_df[pre_peak_mask]["lsi"].mean()) if pre_peak_mask.sum() > 0 else None

        # Дни в красной зоне
        red_days = int((ep_df["lsi"] >= 70).sum())

        # Ранний сигнал: первый день LSI > 40 (переход в жёлтое)
        early_signal_mask = ep_df["lsi"] > 40
        early_signal_date = ep_df[early_signal_mask].index.min() if early_signal_mask.any() else None

        # Lead time до пика
        lead_time = None
        if early_signal_date is not None:
            lead_time = (peak_date - early_signal_date).days

        # Успех: система достигла red-zone (>= 70) во время эпизода
        success = peak_lsi >= ep["expected_lsi_min"]

        # Вклады модулей в пиковый момент
        peak_idx = peak_date
        contrib_at_peak = {}
        for col in ["contrib_m1", "contrib_m2", "contrib_m3", "contrib_m5"]:
            if col in ep_df.columns:
                contrib_at_peak[col] = round(float(ep_df.loc[peak_idx, col]), 2)

        results[ep_id] = {
            "label":              ep["label"],
            "description":        ep["description"],
            "start":              str(ep["start"]),
            "end":                str(ep["end"]),
            "peak_lsi":           round(peak_lsi, 1),
            "mean_lsi":           round(mean_lsi, 1),
            "peak_date":          str(peak_date.date()),
            "red_days":           red_days,
            "early_signal_date":  str(early_signal_date.date()) if early_signal_date else "N/A",
            "lead_time_days":     lead_time,
            "expected_lsi_min":   ep["expected_lsi_min"],
            "success":            success,
            "pre_peak_lsi_mean":  round(pre_peak_lsi, 1) if pre_peak_lsi else None,
            "contribs_at_peak":   contrib_at_peak,
            "series":             ep_df["lsi"].round(1),
        }

    # Сводная таблица
    summary_rows = []
    for ep_id, res in results.items():
        if "error" in res:
            continue
        summary_rows.append({
            "Эпизод":          res["label"],
            "Пик LSI":         res["peak_lsi"],
            "Дата пика":       res["peak_date"],
            "Ранний сигнал":   res["early_signal_date"],
            "Lead time (дней)":res["lead_time_days"] or "—",
            "Красных дней":    res["red_days"],
            "Ожидался":        f"≥ {res['expected_lsi_min']}",
            "Результат":       "✅ ДА" if res["success"] else "❌ НЕТ",
        })

    results["_summary"] = pd.DataFrame(summary_rows)
    return results


def false_alarm_rate(lsi_df: pd.DataFrame, threshold: float = 70) -> dict:
    """
    Рассчитывает частоту ложных срабатываний:
    сколько % дней вне стресс-эпизодов система была в красной зоне.
    """
    # Все стресс-дни
    stress_days = set()
    for ep in STRESS_EPISODES.values():
        mask = (lsi_df.index >= pd.Timestamp(ep["start"])) & \
               (lsi_df.index <= pd.Timestamp(ep["end"]))
        stress_days.update(lsi_df[mask].index.tolist())

    non_stress = lsi_df[~lsi_df.index.isin(stress_days)]
    false_alarms = (non_stress["lsi"] >= threshold).sum()
    total_non_stress = len(non_stress)

    return {
        "total_days":         len(lsi_df),
        "stress_days":        len(stress_days),
        "non_stress_days":    total_non_stress,
        "false_alarms":       int(false_alarms),
        "false_alarm_rate_pct": round(100 * false_alarms / max(total_non_stress, 1), 2),
    }