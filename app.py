"""
RU Liquidity Sentinel — Главный дашборд
ПСБ Казначейство, 2026

Запуск: streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import date, timedelta

# Импорт модулей системы
from config import (
    COLORS, STRESS_EPISODES, MODULE_WEIGHTS,
    LSI_STATUS_LABELS, LSI_STATUS_COLORS, LSI_THRESHOLDS,
)
from data.synthetic_generator import generate_all_data
from modules.m1_reserves    import compute_m1_signals, m1_latest_summary
from modules.m2_repo        import compute_m2_signals, m2_latest_summary
from modules.m3_ofz         import compute_m3_signals, m3_latest_summary
from modules.m4_tax         import compute_m4_signals, m4_latest_summary
from modules.m5_treasury    import compute_m5_signals, m5_latest_summary
from aggregator.lsi         import compute_full_lsi, sensitivity_analysis, lsi_explanation
from backtest.engine        import run_backtest, false_alarm_rate
from llm.analyst            import LiquidityAnalyst, generate_auto_comment

# ═══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ СТРАНИЦЫ
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="RU Liquidity Sentinel · ПСБ",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS-переопределения
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
code, .metric-value {
    font-family: 'JetBrains Mono', monospace;
}

.main { background: #0d0f1a; }
[data-testid="stSidebar"] { background: #0a0c17; border-right: 1px solid #1e2240; }
[data-testid="stSidebar"] * { color: #c4c9e2 !important; }

div[data-testid="metric-container"] {
    background: #131624;
    border: 1px solid #1e2240;
    border-radius: 8px;
    padding: 16px;
}
div[data-testid="metric-container"] label { color: #636b8a !important; font-size: 0.75rem; }
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem !important;
    font-weight: 700;
}

.status-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.05em;
}
.lsi-title {
    font-size: 0.70rem;
    color: #636b8a;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 4px;
}
.comment-card {
    background: #131624;
    border: 1px solid #1e2240;
    border-left: 3px solid #00d4ff;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 8px 0;
}
.alert-banner {
    padding: 12px 20px;
    border-radius: 8px;
    margin: 8px 0;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# КЭШИРОВАННЫЕ ВЫЧИСЛЕНИЯ
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def load_and_compute():
    """Загрузка данных и расчёт всех сигналов (кэш 1 час)."""
    raw = generate_all_data()

    s1 = compute_m1_signals(raw["m1"])
    s2 = compute_m2_signals(raw["m2"])
    s3 = compute_m3_signals(raw["m3"])
    s4 = compute_m4_signals(raw["m4"])
    s5 = compute_m5_signals(raw["m5"])

    lsi_df = compute_full_lsi({"m1": s1, "m2": s2, "m3": s3, "m4": s4, "m5": s5})

    summaries = {
        "m1": m1_latest_summary(s1),
        "m2": m2_latest_summary(s2),
        "m3": m3_latest_summary(s3),
        "m4": m4_latest_summary(s4),
        "m5": m5_latest_summary(s5),
    }

    return {
        "raw": raw, "signals": {"m1": s1, "m2": s2, "m3": s3, "m4": s4, "m5": s5},
        "lsi_df": lsi_df, "summaries": summaries,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_backtest(lsi_dict):
    lsi_df = pd.DataFrame(lsi_dict)
    lsi_df.index = pd.to_datetime(lsi_df.index)
    return run_backtest(lsi_df), false_alarm_rate(lsi_df)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🛡️ RU Liquidity Sentinel")
    st.markdown("**ПСБ Казначейство · 2026**")
    st.divider()

    page = st.radio(
        "Раздел",
        ["📊 Главная", "🔬 Модули", "📈 Бэктест", "🤖 Аналитик"],
        index=0,
    )
    st.divider()

    st.markdown("### Настройки")
    data_mode = st.radio(
        "Источник данных",
        ["Синтетические (демо)", "Реальные (ЦБ РФ/Минфин)"],
        index=0,
    )
    if data_mode == "Реальные (ЦБ РФ/Минфин)":
        st.info("Реальные данные будут загружены при следующем запуске пайплайна.", icon="ℹ️")

    # st.divider()
    # api_key = st.text_input("Claude API Key (для LLM)", type="password", placeholder="sk-ant-...")

    st.divider()
    st.markdown(
        "<div style='font-size:0.72rem; color:#636b8a;'>"
        "Метод агрегации: Взвешенная сумма<br>"
        "Нормализация: MAD (окно 3 года)<br>"
        "Версия: 1.Июнь.2026"
        "</div>", unsafe_allow_html=True
    )


# ═══════════════════════════════════════════════════════════════════════════════
# ЗАГРУЗКА ДАННЫХ
# ═══════════════════════════════════════════════════════════════════════════════

with st.spinner("Пересчёт индикаторов..."):
    data = load_and_compute()

lsi_df   = data["lsi_df"]
signals  = data["signals"]
summaries = data["summaries"]

# Текущие значения
last_lsi    = float(lsi_df["lsi"].iloc[-1])
last_status = lsi_df["status"].iloc[-1]
last_date   = lsi_df.index[-1]
last_contribs = {
    col: float(lsi_df[col].iloc[-1])
    for col in ["contrib_m1", "contrib_m2", "contrib_m3", "contrib_m5"]
}
last_sf = float(lsi_df["seasonal_factor"].iloc[-1])

status_color = LSI_STATUS_COLORS[last_status]
status_label = LSI_STATUS_LABELS[last_status]


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER: PLOTLY THEME
# ═══════════════════════════════════════════════════════════════════════════════

LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="#0d0f1a",
    plot_bgcolor="#0d0f1a",
    font=dict(family="IBM Plex Sans, sans-serif", color="#c4c9e2", size=12),
    margin=dict(l=10, r=10, t=35, b=10),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        bordercolor="#1e2240",
        borderwidth=1,
    ),
)


def add_stress_bands(fig, row=1, col=1):
    """Добавляет вертикальные полосы стресс-эпизодов."""
    episode_colors = {
        "dec_2014": "rgba(232,59,59,0.08)",
        "feb_2022": "rgba(232,59,59,0.08)",
        "aug_2023": "rgba(245,166,35,0.08)",
    }
    for ep_id, ep in STRESS_EPISODES.items():
        fig.add_vrect(
            x0=str(ep["start"]), x1=str(ep["end"]),
            fillcolor=episode_colors.get(ep_id, "rgba(100,100,200,0.08)"),
            opacity=1, line_width=0,
            row=row, col=col,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# СТРАНИЦА 1: ГЛАВНАЯ
# ═══════════════════════════════════════════════════════════════════════════════

if page == "📊 Главная":
    # ── Заголовок и алерт
    col_hdr, col_date = st.columns([3, 1])
    with col_hdr:
        st.markdown(f"## RU Liquidity Sentinel")
        st.markdown(f"*Рублёвый денежный рынок · {last_date.strftime('%d.%m.%Y')}*")
    with col_date:
        badge_style = f"background:{status_color}22; color:{status_color}; border:1px solid {status_color}44;"
        st.markdown(
            f"<div style='text-align:right; padding-top:16px;'>"
            f"<span class='status-badge' style='{badge_style}'>{status_label}</span>"
            f"</div>", unsafe_allow_html=True
        )

    # Алерт-баннер
    if last_status == "red":
        st.markdown(
            f"<div class='alert-banner' style='background:#e83b3b22; border:1px solid #e83b3b44; color:#ff6b6b;'>"
            f"⚠️ СТРЕСС ЛИКВИДНОСТИ: LSI = {last_lsi:.1f}. Активировано оповещение казначейства.</div>",
            unsafe_allow_html=True
        )
    elif last_status == "yellow":
        st.markdown(
            f"<div class='alert-banner' style='background:#f5a62322; border:1px solid #f5a62344; color:#f5a623;'>"
            f"⚡ ПОВЫШЕННОЕ ВНИМАНИЕ: LSI = {last_lsi:.1f}. Мониторинг усилен.</div>",
            unsafe_allow_html=True
        )

    st.divider()

    # ── Метрики верхнего ряда
    col1, col2, col3, col4, col5 = st.columns(5)

    def lsi_delta_color(v):
        return "normal" if abs(v) < 3 else ("inverse" if v < 0 else "normal")

    prev_lsi = float(lsi_df["lsi"].iloc[-2]) if len(lsi_df) > 1 else last_lsi
    delta_lsi = last_lsi - prev_lsi

    with col1:
        st.metric("LSI (0–100)", f"{last_lsi:.1f}",
                  delta=f"{delta_lsi:+.1f} от пред.", delta_color=lsi_delta_color(delta_lsi))
    with col2:
        m2_s = summaries["m2"]
        st.metric("Cover репо (М2)", f"{m2_s.get('cover_ratio', 0):.2f}",
                  delta="⚠️ переспрос" if m2_s.get("flag_demand") else "норма")
    with col3:
        m3_s = summaries["m3"]
        st.metric("Cover ОФЗ (М3)", f"{m3_s.get('cover_ratio', 0):.2f}",
                  delta="⛔ недоспрос" if m3_s.get("flag_nedospros") else "норма")
    with col4:
        m1_s = summaries["m1"]
        st.metric("RUONIA (М1)", f"{m1_s.get('ruonia', 0):.2f}%")
    with col5:
        m4_s = summaries["m4"]
        sf_val = m4_s.get("seasonal_factor", 1.0)
        sf_label = "налог. неделя" if m4_s.get("tax_week_flag") else ("конец кв." if m4_s.get("eoq_flag") else "норма")
        st.metric("Сезон. мульт. (М4)", f"×{sf_val:.2f}", delta=sf_label)

    st.markdown("---")

    # ── Главный график LSI
    col_chart, col_gauge = st.columns([3, 1])

    with col_chart:
        fig_lsi = go.Figure()
        add_stress_bands(fig_lsi)

        # Фон зоны
        x_range = lsi_df.index.tolist()
        fig_lsi.add_hrect(y0=0, y1=40, fillcolor="rgba(0,194,122,0.05)", line_width=0)
        fig_lsi.add_hrect(y0=40, y1=70, fillcolor="rgba(245,166,35,0.05)", line_width=0)
        fig_lsi.add_hrect(y0=70, y1=100, fillcolor="rgba(232,59,59,0.05)", line_width=0)

        # Линия LSI с градиентной заливкой
        fig_lsi.add_trace(go.Scatter(
            x=lsi_df.index, y=lsi_df["lsi"],
            mode="lines",
            line=dict(color=COLORS["primary"], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(0,212,255,0.07)",
            name="LSI",
            hovertemplate="<b>%{x|%d.%m.%Y}</b><br>LSI = %{y:.1f}<extra></extra>",
        ))

        # Пороговые линии
        for y, color, label in [(40, COLORS["stress_yel"], "Жёлт. зона"),
                                  (70, COLORS["stress_red"], "Красн. зона")]:
            fig_lsi.add_hline(
                y=y, line_dash="dot", line_color=color, opacity=0.5,
                annotation_text=label, annotation_position="right",
                annotation_font_size=10, annotation_font_color=color,
            )

        fig_lsi.update_layout(
            **LAYOUT_BASE,
            title="Liquidity Stress Index (LSI)",
            yaxis_title="LSI", yaxis_range=[0, 105],
            height=320,
            showlegend=False,
        )
        st.plotly_chart(fig_lsi, use_container_width=True)

    with col_gauge:
        # Gauge
        gauge_color = status_color
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=last_lsi,
            number={"font": {"size": 36, "color": gauge_color, "family": "JetBrains Mono"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#636b8a",
                         "tickvals": [0, 40, 70, 100]},
                "bar": {"color": gauge_color, "thickness": 0.25},
                "bgcolor": "#131624",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40],  "color": "rgba(0,194,122,0.15)"},
                    {"range": [40, 70], "color": "rgba(245,166,35,0.15)"},
                    {"range": [70, 100],"color": "rgba(232,59,59,0.15)"},
                ],
                "threshold": {
                    "line": {"color": gauge_color, "width": 3},
                    "thickness": 0.75,
                    "value": last_lsi,
                },
            },
            title={"text": "Текущий LSI", "font": {"size": 13, "color": "#636b8a"}},
        ))
        fig_gauge.update_layout(
            **LAYOUT_BASE,
            height=280,
            # margin=dict(l=20, r=20, t=40, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown(
            f"<div style='text-align:center;'><span class='status-badge' "
            f"style='background:{gauge_color}22; color:{gauge_color}; "
            f"border:1px solid {gauge_color}44;'>{status_label}</span></div>",
            unsafe_allow_html=True
        )

    # ── Вклады модулей (стекированный бар + SHAP-стрип)
    st.markdown("### Вклад модулей в LSI")
    col_bar, col_strip = st.columns([2, 1])

    with col_bar:
        # Последние 90 дней
        recent = lsi_df.tail(90)
        fig_contrib = go.Figure()
        contrib_map = {
            "contrib_m1": ("М1 — Резервы", COLORS["m1_color"]),
            "contrib_m2": ("М2 — Репо ЦБ", COLORS["m2_color"]),
            "contrib_m3": ("М3 — ОФЗ",    COLORS["m3_color"]),
            "contrib_m5": ("М5 — Казначейство", COLORS["m5_color"]),
        }
        for col, (label, color) in contrib_map.items():
            fig_contrib.add_trace(go.Bar(
                x=recent.index, y=recent[col],
                name=label, marker_color=color,
                hovertemplate=f"<b>{label}</b><br>%{{x|%d.%m.%Y}}: %{{y:.1f}} пт<extra></extra>",
            ))
        layout_contrib = {
            **LAYOUT_BASE,
            "barmode": "stack",
            "title": "Вклад модулей — последние 90 дней",
            "yaxis_title": "Пунктов LSI",
            "height": 280,
            "legend": {
                **LAYOUT_BASE["legend"],
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
            },
        }

        fig_contrib.update_layout(**layout_contrib)
        st.plotly_chart(fig_contrib, use_container_width=True)

    with col_strip:
        # Текущие вклады — горизонтальные бары
        labels = ["М1 — Резервы", "М2 — Репо ЦБ", "М3 — ОФЗ", "М5 — Казначейство"]
        values = [last_contribs[k] for k in ["contrib_m1", "contrib_m2", "contrib_m3", "contrib_m5"]]
        colors = [COLORS["m1_color"], COLORS["m2_color"], COLORS["m3_color"], COLORS["m5_color"]]

        fig_shap = go.Figure(go.Bar(
            x=values, y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f} пт" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1f} пт<extra></extra>",
        ))
        fig_shap.update_layout(
            **LAYOUT_BASE,
            title="Сейчас (пт)",
            height=280,
            showlegend=False,
            xaxis_range=[0, max(values) * 1.3 + 1],
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        # ── LLM-комментарий
        st.markdown("### 🤖 Автоматический комментарий")

        with st.spinner("Генерация..."):
            flags = {
                "Flag_Demand_M2": summaries["m2"].get("flag_demand", False),
                "Flag_Nedospros_M3": summaries["m3"].get("flag_nedospros", False),
                "Flag_BudgetDrain_M5": summaries["m5"].get("flag_budget_drain", False),
                "Tax_Week": summaries["m4"].get("tax_week_flag", False),
                "End_of_Quarter": summaries["m4"].get("eoq_flag", False),
            }

            comment = generate_auto_comment(
                lsi_value=last_lsi,
                status=last_status,
                contribs=last_contribs,
                flags=flags,
                summaries=summaries,
            )

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown(
            f"<div class='comment-card'>"
            f"<div class='lsi-title'>📍 ТЕКУЩАЯ СИТУАЦИЯ</div>"
            f"{comment.get('current', '—')}"
            f"</div>", unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='comment-card' style='border-left-color:{COLORS['accent']};'>"
            f"<div class='lsi-title'>🔍 КЛЮЧЕВЫЕ ФАКТОРЫ</div>"
            f"{comment.get('drivers', '—')}"
            f"</div>", unsafe_allow_html=True
        )
    with col_c2:
        st.markdown(
            f"<div class='comment-card' style='border-left-color:{COLORS['stress_grn']};'>"
            f"<div class='lsi-title'>📅 ОЖИДАНИЯ</div>"
            f"{comment.get('outlook', '—')}"
            f"</div>", unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='comment-card' style='border-left-color:{COLORS['stress_red']};'>"
            f"<div class='lsi-title'>⚠️ ОСНОВНОЙ РИСК</div>"
            f"{comment.get('risk', '—')}"
            f"</div>", unsafe_allow_html=True
        )


# ═══════════════════════════════════════════════════════════════════════════════
# СТРАНИЦА 2: ДЕТАЛИ МОДУЛЕЙ
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔬 Модули":
    st.markdown("## Детальный анализ модулей")

    tab_m1, tab_m2, tab_m3, tab_m4, tab_m5 = st.tabs(
        ["М1 — Резервы", "М2 — Репо ЦБ", "М3 — ОФЗ", "М4 — Сезонность", "М5 — Казначейство"]
    )

    # ── М1
    with tab_m1:
        s1 = signals["m1"]
        st.markdown("#### М1 — Усреднение обязательных резервов")
        st.caption(
            "Спред усреднения = фактические остатки − обязательные резервы. "
            "Рост спреда + рост RUONIA = стресс межбанковского рынка."
        )
        col_m, col_m2, _ = st.columns(3)
        with col_m:
            st.metric("Спред, млрд руб.", f"{summaries['m1'].get('spread_bln', 0):.1f}")
        with col_m2:
            st.metric("RUONIA, %", f"{summaries['m1'].get('ruonia', 0):.2f}")
        with st.columns(3)[2]:
            st.metric("MAD z-score спред", f"{summaries['m1'].get('mad_spread', 0):.2f}")

        fig_m1 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                row_heights=[0.6, 0.4], vertical_spacing=0.05)
        add_stress_bands(fig_m1, row=1, col=1)
        add_stress_bands(fig_m1, row=2, col=1)

        fig_m1.add_trace(go.Scatter(
            x=s1.index, y=s1["spread"],
            name="Спред усреднения", line=dict(color=COLORS["m1_color"], width=1.5),
            fill="tozeroy", fillcolor="rgba(96,165,250,0.08)",
        ), row=1, col=1)
        fig_m1.add_trace(go.Scatter(
            x=s1.index, y=s1["ruonia_avg"],
            name="RUONIA (%)", line=dict(color=COLORS["accent"], width=1.2, dash="dot"),
        ), row=1, col=1)
        fig_m1.add_trace(go.Scatter(
            x=s1.index, y=s1["mad_score_spread"],
            name="MAD z-score", line=dict(color=COLORS["m1_color"], width=1.2),
        ), row=2, col=1)
        fig_m1.add_hline(y=2, line_dash="dot", line_color=COLORS["stress_yel"], opacity=0.5, row=2, col=1)
        fig_m1.add_hline(y=4, line_dash="dot", line_color=COLORS["stress_red"], opacity=0.5, row=2, col=1)

        fig_m1.update_layout(**LAYOUT_BASE, height=400, title="М1: Спред резервов + RUONIA")
        fig_m1.update_yaxes(title_text="Млрд руб. / %", row=1, col=1)
        fig_m1.update_yaxes(title_text="MAD z-score", row=2, col=1)
        st.plotly_chart(fig_m1, use_container_width=True)

    # ── М2
    with tab_m2:
        s2 = signals["m2"]
        st.markdown("#### М2 — Аукционы репо ЦБ (7-дневные)")
        st.caption(
            "Cover ratio > 2.0 = переспрос → стресс ликвидности. "
            "Ставка отсечения близко к верхней границе коридора = дополнительный сигнал."
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("Cover ratio", f"{summaries['m2'].get('cover_ratio', 0):.3f}",
                    delta="⚠️ > 2.0" if summaries['m2'].get('flag_demand') else "норма")
        col2.metric("Rate spread, %", f"{summaries['m2'].get('rate_spread', 0):.3f}")
        col3.metric("MAD cover", f"{summaries['m2'].get('mad_cover', 0):.2f}")

        fig_m2 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                row_heights=[0.5, 0.5], vertical_spacing=0.05)
        add_stress_bands(fig_m2, row=1, col=1)

        fig_m2.add_trace(go.Scatter(
            x=s2.index, y=s2["cover_ratio"],
            name="Cover ratio", line=dict(color=COLORS["m2_color"], width=1.5),
        ), row=1, col=1)
        fig_m2.add_hline(y=2.0, line_dash="dash", line_color=COLORS["stress_yel"],
                          annotation_text="Переспрос (2.0)", row=1, col=1)
        fig_m2.add_trace(go.Scatter(
            x=s2.index, y=s2["rate_spread"],
            name="Rate spread (%)", line=dict(color=COLORS["accent"], width=1.2),
            fill="tozeroy", fillcolor="rgba(245,166,35,0.06)",
        ), row=2, col=1)
        fig_m2.update_layout(**LAYOUT_BASE, height=400, title="М2: Cover ratio и спред ставки репо")
        st.plotly_chart(fig_m2, use_container_width=True)

    # ── М3
    with tab_m3:
        s3 = signals["m3"]
        st.markdown("#### М3 — Аукционы ОФЗ")
        st.caption(
            "Недоспрос (cover < 1.2) — прямой сигнал стресса. "
            "Отменённые аукционы = максимальный сигнал."
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("Cover ratio ОФЗ", f"{summaries['m3'].get('cover_ratio', 0):.3f}",
                    delta="⛔ недоспрос" if summaries['m3'].get('flag_nedospros') else "норма")
        col2.metric("Yield spread, %", f"{summaries['m3'].get('yield_spread', 0):.3f}")
        cancelled = int(s3.get("flag_cancelled", pd.Series([0])).sum())
        col3.metric("Отмен. аукционов", str(cancelled))

        fig_m3 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4])
        add_stress_bands(fig_m3, row=1, col=1)

        fig_m3.add_trace(go.Scatter(
            x=s3.index, y=s3["cover_ratio"],
            name="Cover ratio ОФЗ", line=dict(color=COLORS["m3_color"], width=1.5),
        ), row=1, col=1)
        fig_m3.add_hline(y=1.2, line_dash="dash", line_color=COLORS["stress_red"],
                          annotation_text="Недоспрос (1.2)", row=1, col=1)
        fig_m3.add_hline(y=2.0, line_dash="dot", line_color=COLORS["stress_grn"],
                          annotation_text="Переспрос (2.0)", row=1, col=1)
        fig_m3.add_trace(go.Scatter(
            x=s3.index, y=s3["yield_spread"],
            name="Yield spread (%)", line=dict(color=COLORS["accent"], width=1.2),
            fill="tozeroy", fillcolor="rgba(245,166,35,0.06)",
        ), row=2, col=1)
        fig_m3.update_layout(**LAYOUT_BASE, height=400, title="М3: Cover ratio и доходность ОФЗ")
        st.plotly_chart(fig_m3, use_container_width=True)

    # ── М4
    with tab_m4:
        s4 = signals["m4"]
        st.markdown("#### М4 — Налоговый период и сезонность")
        st.caption(
            "Детерминированный модуль. Применяется как мультипликатор итогового LSI. "
            "Решение проблемы двойного счёта: условное взвешивание М1/М2/М5 при Tax_Week_Flag=1."
        )

        # Распределение сезонных факторов
        fig_m4 = make_subplots(rows=1, cols=2)
        fig_m4.add_trace(go.Scatter(
            x=s4.index, y=s4["seasonal_factor"],
            name="Seasonal Factor", line=dict(color=COLORS["m4_color"], width=1),
        ), row=1, col=1)
        # Гистограмма факторов по месяцам
        s4_month = s4.copy()
        s4_month["month"] = s4_month.index.month
        monthly_avg = s4_month.groupby("month")["seasonal_factor"].mean()
        fig_m4.add_trace(go.Bar(
            x=[f"{m:02d}" for m in monthly_avg.index],
            y=monthly_avg.values,
            name="Средний фактор по месяцу",
            marker_color=COLORS["m4_color"],
        ), row=1, col=2)
        fig_m4.update_layout(**LAYOUT_BASE, height=300, title="М4: Сезонный мультипликатор")
        st.plotly_chart(fig_m4, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        tax_days = int(s4["tax_week_flag"].sum())
        eoq_days = int(s4["eoq_flag"].sum())
        col1.metric("Налоговых недель", f"{tax_days // 5} нед")
        col2.metric("Кварт. закрытий", str(eoq_days))
        col3.metric("Текущий множитель", f"×{summaries['m4'].get('seasonal_factor', 1.0):.2f}")

        st.info(
            "**Устранение двойного счёта (M4 × M1/M2/M5):** "
            "В налоговую неделю сигналы M1, M2, M5 уже отражают налоговый эффект. "
            "Система применяет conditional discount −15% на веса этих модулей, "
            "затем умножает base_LSI на Seasonal_Factor. "
            "Результат: правильное усиление без двойного учёта.",
            icon="ℹ️"
        )

    # ── М5
    with tab_m5:
        s5 = signals["m5"]
        st.markdown("#### М5 — Средства федерального казначейства")
        st.caption(
            "Отток ЕКС = средства уходят с корсчетов банков в бюджет. "
            "Ведущий опережающий индикатор."
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("Остаток ЕКС, млрд", f"{summaries['m5'].get('eks_balance_bln', 0):.1f}")
        col2.metric("Delta (нед), млрд", f"{summaries['m5'].get('eks_delta_bln', 0):.1f}",
                    delta="⛔ отток" if summaries['m5'].get('flag_budget_drain') else "норма")
        col3.metric("Размещения, млрд", f"{summaries['m5'].get('placement_bln', 0):.1f}")

        fig_m5 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4])
        add_stress_bands(fig_m5, row=1, col=1)

        fig_m5.add_trace(go.Scatter(
            x=s5.index, y=s5["eks_balance_bln"],
            name="Остаток ЕКС", line=dict(color=COLORS["m5_color"], width=1.5),
        ), row=1, col=1)
        fig_m5.add_trace(go.Bar(
            x=s5.index, y=s5["eks_delta_bln"],
            name="Delta ЕКС",
            marker_color=np.where(s5["eks_delta_bln"] < 0, COLORS["stress_red"], COLORS["stress_grn"]),
        ), row=2, col=1)
        fig_m5.update_layout(**LAYOUT_BASE, height=400, title="М5: Динамика ЕКС")
        st.plotly_chart(fig_m5, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# СТРАНИЦА 3: БЭКТЕСТ
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📈 Бэктест":
    st.markdown("## Бэктест на исторических стресс-эпизодах")

    with st.spinner("Расчёт бэктеста..."):
        lsi_dict = lsi_df.to_dict()
        # Конвертируем в сериализуемый формат
        lsi_for_backtest = lsi_df.copy()
        bt_results, far_results = run_backtest(lsi_for_backtest), false_alarm_rate(lsi_for_backtest)

    # Сводная таблица
    st.markdown("### Результаты валидации")
    if "_summary" in bt_results:
        summary_df = bt_results["_summary"]
        st.dataframe(
            summary_df.style.applymap(
                lambda v: "background-color: rgba(0,194,122,0.2)" if "✅" in str(v)
                else ("background-color: rgba(232,59,59,0.2)" if "❌" in str(v) else ""),
            ),
            use_container_width=True,
            hide_index=True,
        )

    # False alarm rate
    col_far1, col_far2, col_far3 = st.columns(3)
    col_far1.metric("Всего торговых дней", far_results["total_days"])
    col_far2.metric("Стресс-дней", far_results["stress_days"])
    col_far3.metric("Ложных срабатываний", f"{far_results['false_alarm_rate_pct']:.1f}%",
                    delta="целевой уровень < 5%")

    st.divider()

    # Графики по эпизодам
    st.markdown("### Детальный анализ эпизодов")
    ep_tabs = st.tabs([bt_results[k]["label"] for k in ["dec_2014", "feb_2022", "aug_2023"]])

    for tab, ep_id in zip(ep_tabs, ["dec_2014", "feb_2022", "aug_2023"]):
        with tab:
            ep = bt_results[ep_id]
            if "error" in ep:
                st.error(ep["error"])
                continue

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Пик LSI",     f"{ep['peak_lsi']:.1f}",
                        delta="✅ выше порога" if ep["success"] else "❌ ниже порога")
            col2.metric("Дата пика",   ep["peak_date"])
            col3.metric("Lead time",   f"{ep['lead_time_days'] or '—'} дн.")
            col4.metric("Красных дней", str(ep["red_days"]))

            st.caption(f"📌 {ep['description']}")

            # График эпизода с контекстом ±60 дней
            ep_start = pd.Timestamp(ep["start"]) - pd.Timedelta(days=60)
            ep_end   = pd.Timestamp(ep["end"])   + pd.Timedelta(days=60)
            ep_data  = lsi_df[(lsi_df.index >= ep_start) & (lsi_df.index <= ep_end)]

            fig_ep = go.Figure()
            fig_ep.add_hrect(y0=0,  y1=40,  fillcolor="rgba(0,194,122,0.05)",  line_width=0)
            fig_ep.add_hrect(y0=40, y1=70,  fillcolor="rgba(245,166,35,0.05)", line_width=0)
            fig_ep.add_hrect(y0=70, y1=100, fillcolor="rgba(232,59,59,0.05)",  line_width=0)

            # Окно стресс-эпизода
            fig_ep.add_vrect(
                x0=str(ep["start"]), x1=str(ep["end"]),
                fillcolor="rgba(232,59,59,0.12)", line_width=0,
                annotation_text=ep["label"], annotation_position="top left",
            )

            fig_ep.add_trace(go.Scatter(
                x=ep_data.index, y=ep_data["lsi"],
                line=dict(color=COLORS["primary"], width=2),
                fill="tozeroy", fillcolor="rgba(0,212,255,0.07)",
                name="LSI",
            ))

            # Пик
            peak_date = pd.to_datetime(ep["peak_date"])

            fig_ep.add_vline(
                x=peak_date,
                line_dash="dash",
                line_color=COLORS["stress_red"],
            )

            fig_ep.add_annotation(
                x=peak_date,
                y=ep["peak_lsi"],
                text=f"Пик: {ep['peak_lsi']:.1f}",
                showarrow=True,
                arrowhead=1,
            )
            
            # import pandas as pd

            signal_date = pd.to_datetime(ep["early_signal_date"])
            # Ранний сигнал
            
            fig_ep.add_vline(
                x=signal_date,
                line_dash="dot",
                line_color=COLORS["stress_yel"],
            )

            fig_ep.update_layout(
                **LAYOUT_BASE,
                height=300,
                title=f"LSI вокруг эпизода «{ep['label']}»",
                yaxis_range=[0, 105],
            )
            st.plotly_chart(fig_ep, use_container_width=True)

            # Вклады при пике
            if ep["contribs_at_peak"]:
                peak_labels = {"contrib_m1": "М1", "contrib_m2": "М2",
                               "contrib_m3": "М3", "contrib_m5": "М5"}
                peak_vals   = [ep["contribs_at_peak"].get(k, 0) for k in peak_labels]
                peak_clrs   = [COLORS["m1_color"], COLORS["m2_color"],
                               COLORS["m3_color"], COLORS["m5_color"]]
                fig_pk = go.Figure(go.Bar(
                    x=list(peak_labels.values()), y=peak_vals,
                    marker_color=peak_clrs,
                    text=[f"{v:.1f}" for v in peak_vals], textposition="outside",
                ))
                fig_pk.update_layout(**LAYOUT_BASE, height=200,
                                      title="Вклады модулей в момент пика", showlegend=False)
                st.plotly_chart(fig_pk, use_container_width=True)

    # ── Sensitivity Analysis
    st.divider()
    st.markdown("### Sensitivity Analysis (±20% весов)")
    st.caption("Устойчивость LSI к изменению весов модулей. Чем меньше отклонение — тем надёжнее система.")

    with st.spinner("Расчёт чувствительности..."):
        sa = sensitivity_analysis(
            signals["m1"]["m1_composite"],
            signals["m2"]["m2_composite"],
            signals["m3"]["m3_composite"],
            signals["m5"]["m5_composite"],
            signals["m4"]["seasonal_factor"],
        )

    base_val = float(sa["base"].iloc[0])
    sa_rows = []
    for module in ("m1", "m2", "m3", "m5"):
        for dir_label, suffix in [("+ 20%", "up"), ("- 20%", "down")]:
            key = f"{module}_{suffix}"
            val = float(sa[key].iloc[0])
            sa_rows.append({
                "Модуль": module.upper(),
                "Изменение": dir_label,
                "Среднее LSI (год)": round(val, 2),
                "Отклонение": round(val - base_val, 2),
            })
    sa_df = pd.DataFrame(sa_rows)
    st.dataframe(sa_df, use_container_width=True, hide_index=True)
    st.metric("Базовое среднее LSI", round(base_val, 2))


# ═══════════════════════════════════════════════════════════════════════════════
# СТРАНИЦА 4: LLM-АНАЛИТИК (RAG ЧАТ)
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🤖 Аналитик":
    st.markdown("## 🤖 ИИ-аналитик рублёвого денежного рынка")
    st.caption(
        "RAG-чат по данным системы. Задавайте вопросы о ликвидности, "
        "исторических эпизодах и текущем состоянии рынка."
    )

    # Инициализация аналитика
    if "analyst" not in st.session_state:
        st.session_state.analyst = LiquidityAnalyst(
            lsi_df=lsi_df, signals=signals,
            # api_key=api_key if api_key else None,
        )
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Колонки: чат слева, справка справа
    col_chat, col_help = st.columns([2, 1])

    with col_help:
        st.markdown("#### Примеры вопросов")
        example_questions = [
            "Что происходило с ликвидностью в феврале 2022?",
            "Почему в декабре 2014 вырос LSI?",
            "Покажи периоды максимального стресса за последний год",
            "Как ведёт себя RUONIA в конце квартала?",
            "Что обычно происходит с ОФЗ при оттоке казначейства?",
            "Если ставка репо продолжит расти — чего ожидать?",
        ]
        for q in example_questions:
            if st.button(q, key=f"ex_{q[:20]}", use_container_width=True):
                st.session_state._pending_question = q

        st.divider()
        st.markdown("#### Данные системы")
        st.markdown(f"📅 Диапазон: 2012–2026")
        st.markdown(f"📊 LSI текущий: **{last_lsi:.1f}** ({status_label})")
        st.markdown(f"📈 Пик за весь период: **{lsi_df['lsi'].max():.1f}**")
        st.markdown(f"🔴 Дней в red-zone: **{int((lsi_df['lsi']>=70).sum())}**")

        if st.button("🗑️ Очистить историю", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.analyst.clear_history()
            st.rerun()

    with col_chat:
        # История чата
        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "user" else "🤖"):
                    st.markdown(msg["content"])

        # Ввод
        pending = getattr(st.session_state, "_pending_question", None)
        user_input = st.chat_input("Задайте вопрос о рублёвом денежном рынке...")

        if pending:
            user_input = pending
            del st.session_state._pending_question

        if user_input:
            # Показываем вопрос
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            with st.chat_message("user", avatar="🧑‍💼"):
                st.markdown(user_input)

            # Получаем ответ
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Анализирую..."):
                    response = st.session_state.analyst.chat(user_input)
                st.markdown(response)

            st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    "<div style='text-align:center; font-size:0.72rem; color:#636b8a;'>"
    "RU Liquidity Sentinel · ПСБ Казначейство · 2026 · "
    "Метод агрегации: Взвешенная сумма с MAD-нормализацией · "
    "Данные: ЦБ РФ, Минфин, Росказна, Мосбиржа"
    "</div>",
    unsafe_allow_html=True
)