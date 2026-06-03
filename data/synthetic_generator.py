"""
RU Liquidity Sentinel — генератор синтетических данных
Создаёт реалистичные ряды данных с историческими стресс-эпизодами.
Используется для демо и бэктеста при отсутствии реального API.
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from config import KEY_RATE_HISTORY, STRESS_EPISODES, DATA_START_DATE, DATA_END_DATE

np.random.seed(42)


# ═══════════════════════════════════════════════════════════════════════════════
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ═══════════════════════════════════════════════════════════════════════════════

def _key_rate_series(dates: pd.DatetimeIndex) -> pd.Series:
    """Ключевая ставка ЦБ на каждую дату."""
    kr = pd.Series(index=dates, dtype=float)
    for change_date, rate in KEY_RATE_HISTORY:
        mask = dates >= pd.Timestamp(change_date)
        kr[mask] = rate
    return kr.ffill().fillna(KEY_RATE_HISTORY[0][1])


def _stress_factor(dt: pd.Timestamp, intensity: float = 1.0) -> float:
    """Возвращает мультипликатор стресса для заданной даты (0 = норма, 1 = пик)."""
    episodes = {
        "dec_2014": {"center": pd.Timestamp("2014-12-16"), "halfwidth": 45, "peak": 0.95 * intensity},
        "feb_2022": {"center": pd.Timestamp("2022-02-28"), "halfwidth": 60, "peak": 1.0  * intensity},
        "aug_2023": {"center": pd.Timestamp("2023-08-15"), "halfwidth": 35, "peak": 0.60 * intensity},
    }
    total = 0.0
    for ep in episodes.values():
        delta = abs((dt - ep["center"]).days)
        if delta <= ep["halfwidth"] * 2:
            total = max(total, ep["peak"] * np.exp(-0.5 * (delta / ep["halfwidth"]) ** 2))
    return total


def _is_tax_week(dt: pd.Timestamp) -> bool:
    """Налоговая неделя: ±5 дней от 28-го числа месяца."""
    day = dt.day
    return 23 <= day <= 28 or (day <= 3 and dt.month != 1)


def _ruonia_from_key_rate(key_rate: float, noise: float = 0.0, stress: float = 0.0) -> float:
    """RUONIA ≈ ключевая ставка − 0.2% ± шум + скачок при стрессе."""
    base = key_rate - 0.2 + noise
    spike = stress * (key_rate * 0.8)  # При стрессе RUONIA сильно вырастает
    return max(0.5, base + spike)


# ═══════════════════════════════════════════════════════════════════════════════
# М1 — ОБЯЗАТЕЛЬНЫЕ РЕЗЕРВЫ (месячные данные)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_m1_data() -> pd.DataFrame:
    """
    Месячные данные: корсчета, обязательные резервы, спред, RUONIA.
    Период: янв 2012 — июнь 2026.
    """
    dates = pd.date_range(DATA_START_DATE, DATA_END_DATE, freq="MS")
    n = len(dates)
    key_rates = _key_rate_series(dates)

    # Обязательные резервы ≈ 1000–1600 млрд, растут с активами банков
    trend = np.linspace(1000, 1600, n)
    mandatory_reserves = trend + np.random.normal(0, 30, n)
    mandatory_reserves = np.maximum(mandatory_reserves, 900)

    # Фактические остатки обычно = обязательные + спред
    rows = []
    for i, (dt, kr) in enumerate(zip(dates, key_rates)):
        sf = _stress_factor(dt)

        # Спред усреднения: норма 50–150, при стрессе — 200–600
        base_spread  = 80 + np.random.normal(0, 25)
        stress_extra = sf * 500 + np.random.normal(0, 20) * sf
        # В налоговые периоды банки перестраховываются
        tax_bonus = 60 if _is_tax_week(dt) else 0
        spread = max(10, base_spread + stress_extra + tax_bonus)

        actual = mandatory_reserves[i] + spread
        noise  = np.random.normal(0, 0.3)
        ruonia = _ruonia_from_key_rate(float(kr), noise, sf)

        rows.append({
            "date":                dt,
            "mandatory_reserves":  round(mandatory_reserves[i], 1),
            "actual_balances":     round(actual, 1),
            "spread":              round(spread, 1),
            "ruonia_avg":          round(ruonia, 2),
            "key_rate":            float(kr),
            "end_of_period_flag":  int(_is_end_of_period(dt)),
        })

    return pd.DataFrame(rows).set_index("date")


def _is_end_of_period(dt: pd.Timestamp) -> bool:
    """Конец периода усреднения — последние 3 дня месяца."""
    next_m = dt + pd.offsets.MonthEnd(0)
    return (next_m - dt).days <= 3


# ═══════════════════════════════════════════════════════════════════════════════
# М2 — АУКЦИОНЫ РЕПО ЦБ (ежедневные данные, только торговые дни)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_m2_data() -> pd.DataFrame:
    """
    Ежедневные данные по 7-дневным аукционам репо ЦБ.
    Период: янв 2012 — июнь 2026.
    """
    # Торговые дни (упрощённо — все буднии, кроме главных праздников)
    all_days = pd.bdate_range(DATA_START_DATE, DATA_END_DATE)
    key_rates = _key_rate_series(all_days)

    rows = []
    for dt, kr in zip(all_days, key_rates):
        sf = _stress_factor(dt)
        is_tax = _is_tax_week(dt)

        # Не каждый день проходят аукционы — примерно 3 раза в неделю
        # (реально — по средам для 7-дн, но для простоты каждый день с вероятностью)
        if dt.weekday() not in (1, 3):  # вторник и четверг
            continue

        kr_val = float(kr)

        # Базовые объёмы: 50–200 млрд, при стрессе — до 1500 млрд
        base_offer    = 150 + np.random.exponential(50)
        stress_demand = sf * 1200 + (100 if is_tax else 0)
        demand = base_offer * (1.1 + np.random.exponential(0.3)) + stress_demand + np.random.normal(0, 20)
        placement = min(base_offer * (0.8 + np.random.uniform(0, 0.4)), demand)
        cover_ratio = demand / max(placement, 1)

        # Ставка отсечения ≈ ключевая ставка + спред
        base_spread_rate  = 0.1 + np.random.normal(0, 0.05)
        stress_rate_extra = sf * 2.5
        cutoff_rate = kr_val + base_spread_rate + stress_rate_extra
        wt_rate = cutoff_rate - np.random.uniform(0, 0.1)

        rows.append({
            "date":           dt,
            "tenor_days":     7,
            "demand_bln":     round(max(10, demand), 1),
            "placement_bln":  round(max(5, placement), 1),
            "cutoff_rate":    round(max(kr_val, cutoff_rate), 2),
            "wt_rate":        round(max(kr_val - 0.1, wt_rate), 2),
            "key_rate":       kr_val,
            "cover_ratio":    round(max(0.5, cover_ratio), 3),
            "rate_spread":    round(max(0, cutoff_rate - kr_val), 3),
        })

    return pd.DataFrame(rows).set_index("date")


# ═══════════════════════════════════════════════════════════════════════════════
# М3 — АУКЦИОНЫ ОФЗ (2 раза в неделю — среда и иногда доп. день)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_m3_data() -> pd.DataFrame:
    """
    Данные аукционов ОФЗ (Минфин). Только среды.
    """
    all_days = pd.bdate_range(DATA_START_DATE, DATA_END_DATE)
    key_rates = _key_rate_series(all_days)

    # Доходность ОФЗ ≈ ключевая ставка + спред (зависит от срока)
    rows = []
    for dt, kr in zip(all_days, key_rates):
        if dt.weekday() != 2:  # только среды
            continue

        sf = _stress_factor(dt)
        is_tax = _is_tax_week(dt)
        kr_val = float(kr)

        # Во время сильного стресса аукционы отменяются
        if sf > 0.7 and np.random.random() < sf * 0.6:
            rows.append({
                "date":            dt,
                "series":          "ОФЗ-ПД",
                "offer_bln":       200,
                "demand_bln":      0,
                "placement_bln":   0,
                "cover_ratio":     0.0,
                "wt_yield":        kr_val + 3.5,
                "yield_spread":    3.5,
                "flag_cancelled":  1,
            })
            continue

        offer   = 150 + np.random.normal(0, 50)
        # При стрессе — спрос падает ниже предложения
        base_demand_mult  = 1.5 + np.random.exponential(0.4)
        stress_demand_cut = sf * 1.8 + (0.3 if is_tax else 0)
        demand_mult = max(0.1, base_demand_mult - stress_demand_cut)
        demand = offer * demand_mult + np.random.normal(0, 20)
        placement = min(offer, demand)
        cover = demand / max(offer, 1)

        # Доходность ОФЗ
        base_yield_spread = 1.5 + np.random.normal(0, 0.3)
        stress_yield_extra = sf * 5.0
        wt_yield = kr_val + base_yield_spread + stress_yield_extra
        yield_spread = wt_yield - kr_val

        rows.append({
            "date":            dt,
            "series":          "ОФЗ-ПД",
            "offer_bln":       round(max(10, offer), 1),
            "demand_bln":      round(max(0, demand), 1),
            "placement_bln":   round(max(0, placement), 1),
            "cover_ratio":     round(max(0, cover), 3),
            "wt_yield":        round(max(0, wt_yield), 2),
            "yield_spread":    round(max(0, yield_spread), 3),
            "flag_cancelled":  0,
        })

    return pd.DataFrame(rows).set_index("date")


# ═══════════════════════════════════════════════════════════════════════════════
# М4 — НАЛОГОВЫЙ КАЛЕНДАРЬ (детерминированный)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_m4_data() -> pd.DataFrame:
    """
    Детерминированный налоговый календарь: флаги и сезонный множитель.
    """
    all_days = pd.bdate_range(DATA_START_DATE, DATA_END_DATE)
    rows = []

    for dt in all_days:
        is_tax   = int(_is_tax_week(dt))
        is_eom   = int(dt.day >= 25 and (dt + pd.offsets.BDay(1)).month != dt.month)
        is_eoq   = int(is_eom and dt.month in (3, 6, 9, 12))

        # Сезонный множитель: наибольший при комбинации флагов
        factor = 1.0
        if is_tax:
            factor = max(factor, 1.25)
        if is_eom:
            factor = max(factor, 1.08)
        if is_eoq:
            factor = max(factor, 1.15)
        if is_tax and is_eoq:
            factor = min(1.40, factor * 1.15)

        rows.append({
            "date":              dt,
            "tax_week_flag":     is_tax,
            "eom_flag":          is_eom,
            "eoq_flag":          is_eoq,
            "seasonal_factor":   round(factor, 3),
        })

    return pd.DataFrame(rows).set_index("date")


# ═══════════════════════════════════════════════════════════════════════════════
# М5 — СРЕДСТВА ФЕДЕРАЛЬНОГО КАЗНАЧЕЙСТВА (еженедельные данные)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_m5_data() -> pd.DataFrame:
    """
    Данные об остатках ЕКС и размещениях в банках.
    """
    dates = pd.date_range(DATA_START_DATE, DATA_END_DATE, freq="W-FRI")
    key_rates = _key_rate_series(dates)
    rows = []

    # Начальный уровень ЕКС
    eks_balance = 3000.0  # млрд руб.

    for dt, kr in zip(dates, key_rates):
        sf = _stress_factor(dt)
        is_tax = _is_tax_week(dt)
        kr_val = float(kr)

        # При налоговой неделе — отток из банков в бюджет (ЕКС растёт)
        base_delta = np.random.normal(0, 80)  # обычное колебание
        tax_effect  = 250 + np.random.normal(0, 50) if is_tax else 0
        stress_drain = -sf * 400 + np.random.normal(0, 30) * sf
        # Иногда большие выплаты из бюджета
        budget_payment = -200 if (dt.day_of_week == 0 and dt.day <= 7) else 0

        delta = base_delta + tax_effect + stress_drain + budget_payment
        eks_balance = max(500, eks_balance + delta)

        # Размещения ЕКС на депозитах в банках
        # При оттоке казначейство размещает меньше, при избытке — больше
        placement_volume = max(0, eks_balance * 0.15 + np.random.normal(0, 50))
        stress_cut = sf * eks_balance * 0.2
        placement_volume = max(0, placement_volume - stress_cut)

        rows.append({
            "date":                    dt,
            "eks_balance_bln":         round(eks_balance, 1),
            "eks_delta_bln":           round(delta, 1),
            "placement_bln":           round(placement_volume, 1),
            "key_rate":                kr_val,
            "flag_budget_drain":       int(delta < -300),
        })

    return pd.DataFrame(rows).set_index("date")


# ═══════════════════════════════════════════════════════════════════════════════
# ГЛАВНАЯ ФУНКЦИЯ
# ═══════════════════════════════════════════════════════════════════════════════

def generate_all_data() -> dict:
    """Генерирует все пять наборов данных."""
    print("Генерация синтетических данных...")
    data = {
        "m1": generate_m1_data(),
        "m2": generate_m2_data(),
        "m3": generate_m3_data(),
        "m4": generate_m4_data(),
        "m5": generate_m5_data(),
    }
    print(f"  M1: {len(data['m1'])} строк (месячные)")
    print(f"  M2: {len(data['m2'])} строк (торговые дни, вт/чт)")
    print(f"  M3: {len(data['m3'])} строк (среды)")
    print(f"  M4: {len(data['m4'])} строк (рабочие дни)")
    print(f"  M5: {len(data['m5'])} строк (недельные)")
    return data


if __name__ == "__main__":
    data = generate_all_data()
    for k, df in data.items():
        print(f"\n{k.upper()} — первые строки:")
        print(df.head(3))