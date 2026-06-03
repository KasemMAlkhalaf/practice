"""
RU Liquidity Sentinel — LLM-модуль (OLLAMA VERSION)
Автоматический комментарий + RAG-чат поверх данных системы.
"""

import json
import pandas as pd
import numpy as np
import requests
from datetime import date, timedelta
from config import LLM_MODEL, LLM_MAX_TOKENS, LLM_AUTO_COMMENT_MAX


# ═══════════════════════════════════════════════════════
# 🧠 OLLAMA CALL
# ═══════════════════════════════════════════════════════

def call_ollama(prompt: str, model: str = "mistral") -> str:
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]


# ═══════════════════════════════════════════════════════
# 🧠 AUTO COMMENT
# ═══════════════════════════════════════════════════════
import json
import pandas as pd
import numpy as np
from datetime import date, timedelta
from config import LLM_MODEL, LLM_MAX_TOKENS, LLM_AUTO_COMMENT_MAX
 
try:
    import anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# АВТОКОММЕНТАРИЙ
# ═══════════════════════════════════════════════════════════════════════════════
 
def _build_auto_prompt(
    lsi_value:      float,
    status:         str,
    contribs:       dict,
    flags:          dict,
    m1_summary:     dict,
    m2_summary:     dict,
    m3_summary:     dict,
    m4_summary:     dict,
    m5_summary:     dict,
    upcoming_events: str = "",
) -> str:
    """Формирует структурированный промпт для автокомментария."""
 
    status_ru = {"green": "НОРМА", "yellow": "ПОВЫШЕННОЕ ВНИМАНИЕ", "red": "СТРЕСС"}.get(status, status)
    contribs_str = ", ".join(
        f"{k.replace('contrib_','').upper()}={v:.1f}пт"
        for k, v in sorted(contribs.items(), key=lambda x: -x[1])
    )
    active_flags = [k for k, v in flags.items() if v]
 
    return f"""Ты — аналитик казначейства крупного российского банка.
Проанализируй текущее состояние рублёвого денежного рынка и сформируй профессиональный комментарий.
 
ТЕКУЩИЕ ДАННЫЕ:
LSI = {lsi_value:.1f} / 100, Статус: {status_ru}
Вклад модулей: {contribs_str}
Активные флаги: {', '.join(active_flags) if active_flags else 'нет'}
 
ДЕТАЛИ ПО МОДУЛЯМ:
М1 (Резервы): спред={m1_summary.get('spread_bln', 'N/A')} млрд, RUONIA={m1_summary.get('ruonia', 'N/A')}%, MAD_спред={m1_summary.get('mad_spread', 'N/A')}
М2 (Репо ЦБ): cover={m2_summary.get('cover_ratio', 'N/A')}, спред_ставки={m2_summary.get('rate_spread', 'N/A')}%, флаг_переспроса={m2_summary.get('flag_demand', False)}
М3 (ОФЗ): cover={m3_summary.get('cover_ratio', 'N/A')}, доходность_спред={m3_summary.get('yield_spread', 'N/A')}%, флаг_недоспроса={m3_summary.get('flag_nedospros', False)}
М4 (Сезонность): налоговая_нед={m4_summary.get('tax_week_flag', False)}, конец_квартала={m4_summary.get('eoq_flag', False)}, множитель={m4_summary.get('seasonal_factor', 1.0)}
М5 (Казначейство): остаток_ЕКС={m5_summary.get('eks_balance_bln', 'N/A')} млрд, delta={m5_summary.get('eks_delta_bln', 'N/A')} млрд/нед, флаг_оттока={m5_summary.get('flag_budget_drain', False)}
 
БЛИЖАЙШИЕ СОБЫТИЯ:
{upcoming_events or 'Стандартный торговый период.'}
 
ЗАДАЧА: Напиши аналитический комментарий строго в формате JSON:
{{
  "current": "что происходит сейчас на денежном рынке (2-3 предложения)",
  "drivers": "какие факторы создают текущее давление (1-2 предложения)",
  "outlook": "чего ожидать в ближайшие 5-10 дней (1-2 предложения)",
  "risk": "главный риск-фактор для мониторинга (1 предложение)"
}}
Отвечай только JSON, без пояснений."""
 
 
def generate_auto_comment(
    lsi_value: float,
    status:    str,
    contribs:  dict,
    flags:     dict,
    summaries: dict,
    api_key:   str | None = None,
    upcoming_events: str = "",
) -> dict:
    """
    Генерирует автоматический комментарий через Claude API.
    При отсутствии API-ключа возвращает заглушку на основе правил.
    """
    prompt = _build_auto_prompt(
        lsi_value=lsi_value,
        status=status,
        contribs=contribs,
        flags=flags,
        m1_summary=summaries.get("m1", {}),
        m2_summary=summaries.get("m2", {}),
        m3_summary=summaries.get("m3", {}),
        m4_summary=summaries.get("m4", {}),
        m5_summary=summaries.get("m5", {}),
        upcoming_events=upcoming_events,
    )
 
    if not _ANTHROPIC_AVAILABLE:
        return _rule_based_comment(lsi_value, status, contribs, flags, summaries)
 
    try:
        client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        msg = client.messages.create(
            model=LLM_MODEL,
            max_tokens=LLM_AUTO_COMMENT_MAX,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.content[0].text.strip()
        # Парсим JSON
        if "```" in raw:
            raw = raw.split("```")[1].replace("json", "").strip()
        return json.loads(raw)
    except Exception as e:
        return _rule_based_comment(lsi_value, status, contribs, flags, summaries)
 
 
def _rule_based_comment(
    lsi_value: float,
    status:    str,
    contribs:  dict,
    flags:     dict,
    summaries: dict,
) -> dict:
    """Резервный генератор комментариев на основе правил (без LLM)."""
    top_driver = max(contribs, key=lambda k: contribs[k])
    driver_names = {
        "contrib_m1": "усреднение обязательных резервов",
        "contrib_m2": "аукционы репо ЦБ",
        "contrib_m3": "размещение ОФЗ",
        "contrib_m5": "движение средств казначейства",
    }
 
    if status == "green":
        current = f"Денежный рынок функционирует в нормальном режиме. LSI = {lsi_value:.1f}, стресс-сигналов не выявлено."
        outlook = "Ожидается сохранение текущей ситуации. Мониторинг в штатном режиме."
        risk = "Стандартные риски налогового периода и плановых аукционов ОФЗ."
    elif status == "yellow":
        current = f"На денежном рынке отмечается повышенное напряжение. LSI = {lsi_value:.1f}. Основной драйвер: {driver_names.get(top_driver, top_driver)}."
        outlook = "Повышенное внимание к аукционам репо и динамике ЕКС. Возможно дальнейшее нарастание давления."
        risk = "Риск перехода в красную зону при комбинации налогового периода и оттока казначейства."
    else:
        current = f"ВЫСОКИЙ УРОВЕНЬ СТРЕССА ЛИКВИДНОСТИ. LSI = {lsi_value:.1f}. Критическое давление со стороны: {driver_names.get(top_driver, top_driver)}."
        outlook = "Ожидается сохранение стрессовых условий. Рекомендуется превентивное привлечение ликвидности."
        risk = "Риск дефицита краткосрочной ликвидности. Мониторинг cover ratio репо в режиме реального времени."
 
    active = [k for k, v in flags.items() if v]
    drivers_text = f"Основное давление исходит от модуля {driver_names.get(top_driver, top_driver)}."
    if active:
        drivers_text += f" Активны флаги: {', '.join(active)}."
 
    return {
        "current": current,
        "drivers": drivers_text,
        "outlook": outlook,
        "risk":    risk,
    }
 
 
# ═══════════════════════════════════════════════════════
# 🧠 RAG CHAT (OLLAMA)
# ═══════════════════════════════════════════════════════

class LiquidityAnalyst:

    def __init__(self, lsi_df: pd.DataFrame, signals: dict):
        self.lsi_df = lsi_df
        self.signals = signals
        self.history = []

        self._system_prompt = "Ты аналитик денежного рынка РФ. Отвечай кратко и точно."

    def _retrieve_context(self, query: str) -> str:
        context = []

        for year in range(2012, 2027):
            if str(year) in query:
                df = self.lsi_df[self.lsi_df.index.year == year]
                if len(df):
                    context.append(
                        f"{year}: max={df['lsi'].max():.1f}, mean={df['lsi'].mean():.1f}"
                    )

        if not context:
            last = self.lsi_df.tail(20)
            context.append(
                f"recent: {last['lsi'].min():.1f}-{last['lsi'].max():.1f}"
            )

        return "\n".join(context)

    def chat(self, user_message: str) -> str:

        context = self._retrieve_context(user_message)

        prompt = f"""
SYSTEM:
{self._system_prompt}

DATA:
{context}

USER:
{user_message}
"""

        try:
            response = call_ollama(prompt, model="llama3.1")
            self.history.append({"user": user_message, "assistant": response})
            return response

        except Exception as e:
            return f"error: {e}"

    def clear_history(self):
        self.history = []