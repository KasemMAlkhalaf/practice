"""
RU Liquidity Sentinel — сборщики реальных данных
Парсеры публичных источников: ЦБ РФ, Минфин, Росказна.
При недоступности источника возвращает None и логирует ошибку.
"""

import io
import logging
import requests
import pandas as pd
from datetime import date, timedelta

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; LiquiditySentinel/1.0)",
    "Accept":     "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}
TIMEOUT = 30


def _get(url: str, **kwargs) -> requests.Response | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, **kwargs)
        r.raise_for_status()
        return r
    except Exception as e:
        logger.warning(f"[HTTP ERROR] {url}: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# М1 — ОБЯЗАТЕЛЬНЫЕ РЕЗЕРВЫ (ЦБ РФ)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_m1_reserves() -> pd.DataFrame | None:
    """
    Скачивает Excel-файл обязательных резервов с сайта ЦБ.
    Источник: https://www.cbr.ru/vfs/hd_base/RReserves/required_reserves_table.xlsx
    """
    url = "https://www.cbr.ru/vfs/hd_base/RReserves/required_reserves_table.xlsx"
    r = _get(url)
    if r is None:
        return None

    try:
        df = pd.read_excel(io.BytesIO(r.content), header=1)
        # ЦБ-файл: первый столбец = дата начала периода усреднения
        df = df.dropna(how="all")
        df.columns = [
            "period_start", "mandatory_reserves",
            "actual_balances", "accounting_reserves"
        ] + list(df.columns[4:])
        df["date"] = pd.to_datetime(df["period_start"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["date"])
        df["spread"] = df["actual_balances"] - df["mandatory_reserves"]
        return df[["date", "mandatory_reserves", "actual_balances", "accounting_reserves", "spread"]] \
                 .set_index("date").sort_index()
    except Exception as e:
        logger.error(f"[M1 PARSE ERROR] {e}")
        return None


def fetch_m1_ruonia(from_date: str = "01.01.2012") -> pd.DataFrame | None:
    """
    Скачивает ряд RUONIA с сайта ЦБ.
    Источник: https://www.cbr.ru/hd_base/ruonia/
    """
    url = (
        f"https://www.cbr.ru/hd_base/ruonia/"
        f"?UniDbQuery.Posted=True"
        f"&UniDbQuery.From={from_date}"
        f"&UniDbQuery.To={date.today().strftime('%d.%m.%Y')}"
    )
    r = _get(url)
    if r is None:
        return None

    try:
        tables = pd.read_html(r.text, decimal=",", thousands=".")
        df = tables[0].copy()
        df.columns = ["date", "ruonia"]
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["date"])
        df["ruonia"] = pd.to_numeric(df["ruonia"], errors="coerce")
        return df.set_index("date").sort_index()
    except Exception as e:
        logger.error(f"[RUONIA PARSE ERROR] {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# М2 — АУКЦИОНЫ РЕПО ЦБ
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_m2_repo(from_date: str = "01.01.2012") -> pd.DataFrame | None:
    """
    Парсит таблицу аукционов репо ЦБ.
    Источник: https://www.cbr.ru/hd_base/repo/
    """
    url = (
        f"https://www.cbr.ru/hd_base/repo/"
        f"?UniDbQuery.Posted=True"
        f"&UniDbQuery.From={from_date}"
        f"&UniDbQuery.To={date.today().strftime('%d.%m.%Y')}"
    )
    r = _get(url)
    if r is None:
        return None

    try:
        tables = pd.read_html(r.text, decimal=",", thousands=".")
        df = tables[0].copy()
        # Стандартные колонки ЦБ
        df.columns = [str(c).strip() for c in df.columns]
        col_map = {
            df.columns[0]: "date",
            df.columns[1]: "tenor_days",
            df.columns[2]: "demand_bln",
            df.columns[3]: "placement_bln",
            df.columns[4]: "cutoff_rate",
            df.columns[5]: "wt_rate",
        }
        df = df.rename(columns=col_map)
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        for col in ["demand_bln", "placement_bln", "cutoff_rate", "wt_rate", "tenor_days"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["date"])
        df["cover_ratio"] = df["demand_bln"] / df["placement_bln"].replace(0, float("nan"))
        return df.set_index("date").sort_index()
    except Exception as e:
        logger.error(f"[M2 PARSE ERROR] {e}")
        return None


def fetch_key_rate(from_date: str = "01.01.2012") -> pd.DataFrame | None:
    """Ключевая ставка ЦБ. Источник: cbr.ru/hd_base/keyrate/"""
    url = (
        f"https://www.cbr.ru/hd_base/keyrate/"
        f"?UniDbQuery.Posted=True"
        f"&UniDbQuery.From={from_date}"
        f"&UniDbQuery.To={date.today().strftime('%d.%m.%Y')}"
    )
    r = _get(url)
    if r is None:
        return None

    try:
        tables = pd.read_html(r.text, decimal=",", thousands=".")
        df = tables[0].copy()
        df.columns = ["date", "key_rate"]
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        df["key_rate"] = pd.to_numeric(df["key_rate"], errors="coerce")
        df = df.dropna().set_index("date").sort_index()
        return df
    except Exception as e:
        logger.error(f"[KEY RATE PARSE ERROR] {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# М3 — АУКЦИОНЫ ОФЗ (Минфин)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_m3_ofz_minfin(year: int | None = None) -> pd.DataFrame | None:
    """
    Парсит результаты аукционов ОФЗ с сайта Минфина.
    Источник: minfin.gov.ru
    """
    if year is None:
        year = date.today().year
    url = (
        f"https://minfin.gov.ru/ru/document/"
        f"?id_4=315131-rezultaty_provedennykh_auktsionov"
        f"_po_razmeshcheniyu_gosudarstvennykh_tsennykh_bumag_v_{year}_godu"
    )
    r = _get(url)
    if r is None:
        return None

    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.text, "lxml")
        tables = pd.read_html(r.text, decimal=",", thousands=" ")
        if not tables:
            return None
        df = tables[0].copy()
        df.columns = [str(c).strip() for c in df.columns]
        return df
    except Exception as e:
        logger.error(f"[M3 MINFIN PARSE ERROR] {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# М5 — СРЕДСТВА КАЗНАЧЕЙСТВА (ЦБ РФ, Росказна)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_m5_bliquidity(
    from_date: str = "01.01.2014",
    to_date:   str | None = None,
) -> pd.DataFrame | None:
    """
    Таблица ликвидности банковского сектора — ground truth.
    Источник: cbr.ru/hd_base/bliquidity/
    """
    if to_date is None:
        to_date = date.today().strftime("%d.%m.%Y")
    url = (
        f"https://www.cbr.ru/hd_base/bliquidity/"
        f"?UniDbQuery.Posted=True"
        f"&UniDbQuery.From={from_date}"
        f"&UniDbQuery.To={to_date}"
    )
    r = _get(url)
    if r is None:
        return None

    try:
        tables = pd.read_html(r.text, decimal=",", thousands=" ")
        df = tables[0].copy()
        df.columns = [str(c).strip() for c in df.columns]
        # Первый столбец — дата, второй — структурный баланс ликвидности
        df = df.iloc[:, :2]
        df.columns = ["date", "structural_balance_bln"]
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        df["structural_balance_bln"] = pd.to_numeric(df["structural_balance_bln"], errors="coerce")
        df = df.dropna().set_index("date").sort_index()
        return df
    except Exception as e:
        logger.error(f"[M5 BLIQUIDITY PARSE ERROR] {e}")
        return None


def fetch_all_real_data() -> dict:
    """
    Пытается собрать все реальные данные.
    Возвращает словарь {module: DataFrame | None}.
    """
    print("Попытка загрузки реальных данных...")
    results = {
        "m1_reserves": fetch_m1_reserves(),
        "m1_ruonia":   fetch_m1_ruonia(),
        "m2_repo":     fetch_m2_repo(),
        "m2_keyrate":  fetch_key_rate(),
        "m3_minfin":   fetch_m3_ofz_minfin(),
        "m5_bliq":     fetch_m5_bliquidity(),
    }
    for k, v in results.items():
        status = f"OK ({len(v)} строк)" if v is not None else "НЕДОСТУПНО"
        print(f"  {k}: {status}")
    return results