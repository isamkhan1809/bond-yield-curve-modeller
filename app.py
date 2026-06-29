"""
Bond Yield Curve Modeller — Streamlit App
==========================================
Tabs:
  1. 📈 Live Yield Curve
  2. 📉 Inversion History
  3. 🔮 Rate Shift Simulator
  4. 📊 Historical Comparison
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from model.fred_client import (
    fetch_yield_curve,
    fetch_historical_spread,
    fetch_historical_curve,
    TENOR_SERIES,
    SAMPLE_YIELD_DATA,
)
from model.curve_math import (
    fit_nelson_siegel,
    nelson_siegel_yield,
    compute_duration,
    compute_convexity,
    price_change_from_yield_shift,
)

# ---------------------------------------------------------------------------
# Page config & theme
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Bond Yield Curve Modeller",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PURPLE = "#9333ea"
BG_DARK = "#0d1117"
BG_CARD = "#161b22"
BORDER = "#21262d"
TEXT_MUTED = "#8b949e"
GREEN = "#22c55e"
RED = "#ef4444"

st.markdown(
    f"""
    <style>
        /* Global dark background */
        .stApp {{
            background-color: {BG_DARK};
            color: #e6edf3;
        }}
        /* Main content area */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }}
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            background-color: {BG_CARD};
            border-radius: 12px;
            padding: 4px;
            gap: 4px;
            border: 1px solid {BORDER};
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: transparent;
            color: {TEXT_MUTED};
            border-radius: 8px;
            padding: 8px 20px;
            font-weight: 500;
            font-size: 0.9rem;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {PURPLE} !important;
            color: white !important;
        }}
        /* Metric cards */
        [data-testid="metric-container"] {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 1rem 1.25rem;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.6rem;
            font-weight: 700;
        }}
        /* Sliders */
        .stSlider [data-testid="stSlider"] {{
            accent-color: {PURPLE};
        }}
        /* Buttons */
        .stButton > button {{
            background-color: {PURPLE};
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 1.5rem;
            font-weight: 600;
        }}
        .stButton > button:hover {{
            background-color: #7c22ce;
        }}
        /* Info / warning boxes */
        .stAlert {{
            border-radius: 10px;
        }}
        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {BG_CARD};
            border-right: 1px solid {BORDER};
        }}
        /* Headers */
        h1, h2, h3 {{
            color: #e6edf3;
        }}
        /* Divider */
        hr {{
            border-color: {BORDER};
        }}
        /* DataFrame table */
        .dataframe {{
            background-color: {BG_CARD} !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TENOR_YEARS = {
    "1M": 1 / 12,
    "3M": 3 / 12,
    "6M": 6 / 12,
    "1Y": 1.0,
    "2Y": 2.0,
    "3Y": 3.0,
    "5Y": 5.0,
    "7Y": 7.0,
    "10Y": 10.0,
    "20Y": 20.0,
    "30Y": 30.0,
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG_DARK,
    plot_bgcolor=BG_CARD,
    font=dict(color="#e6edf3", family="JetBrains Mono, monospace"),
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
    margin=dict(l=40, r=40, t=60, b=40),
    legend=dict(bgcolor=BG_CARD, bordercolor=BORDER, borderwidth=1),
)


def _plotly_yield_curve(
    yield_data: dict,
    label: str = "Yield Curve",
    color: str = PURPLE,
    show_ns: bool = True,
) -> go.Figure:
    tenors = list(yield_data.keys())
    yields = list(yield_data.values())
    t_years = [TENOR_YEARS[t] for t in tenors]

    fig = go.Figure()

    # Nelson-Siegel fitted curve
    if show_ns and len(tenors) >= 4:
        try:
            params = fit_nelson_siegel(np.array(t_years), np.array(yields))
            t_fine = np.linspace(min(t_years), max(t_years), 300)
            y_fine = [nelson_siegel_yield(t, params) for t in t_fine]
            fig.add_trace(
                go.Scatter(
                    x=t_fine,
                    y=y_fine,
                    mode="lines",
                    name="Nelson-Siegel Fit",
                    line=dict(color=color, width=2, dash="dot"),
                    opacity=0.7,
                )
            )
        except Exception:
            pass

    # Raw data points + line
    fig.add_trace(
        go.Scatter(
            x=t_years,
            y=yields,
            mode="lines+markers",
            name=label,
            line=dict(color=color, width=3),
            marker=dict(size=9, color=color, line=dict(color="white", width=2)),
            hovertemplate="<b>%{text}</b><br>Yield: %{y:.2f}%<extra></extra>",
            text=tenors,
        )
    )

    fig.update_layout(
        **PLOTLY_LAYOUT,
        xaxis_title="Maturity (Years)",
        yaxis_title="Yield (%)",
        title=dict(text=label, font=dict(size=16, color=PURPLE)),
        hovermode="x unified",
    )
    return fig


def _inversion_badge(spread: float) -> str:
    if spread < 0:
        return f'<span style="background:{RED};color:white;padding:4px 12px;border-radius:20px;font-weight:700;font-size:0.85rem;">⚠️ INVERTED {spread:.2f}%</span>'
    return f'<span style="background:{GREEN};color:white;padding:4px 12px;border-radius:20px;font-weight:700;font-size:0.85rem;">✅ NORMAL +{spread:.2f}%</span>'


# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------

api_key = os.environ.get("FRED_API_KEY", "").strip() or None
demo_mode = api_key is None

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div style="text-align:center;padding:1.5rem 0 0.5rem 0;">
        <h1 style="font-size:2.4rem;font-weight:800;
                   background:linear-gradient(135deg,{PURPLE},#c084fc,#e879f9);
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   margin-bottom:0.25rem;">
            📈 Bond Yield Curve Modeller
        </h1>
        <p style="color:{TEXT_MUTED};font-size:1rem;margin:0;">
            FRED API &nbsp;·&nbsp; Nelson-Siegel &nbsp;·&nbsp; Inversion Tracker &nbsp;·&nbsp; Rate Shift Simulator
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if demo_mode:
    st.info(
        "🔑 **Demo Mode** — Set the `FRED_API_KEY` environment variable to fetch live data. "
        "Sample hardcoded yields are displayed.",
        icon="ℹ️",
    )

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 Live Yield Curve", "📉 Inversion History", "🔮 Rate Shift Simulator", "📊 Historical Comparison"]
)

# ============================================================
# TAB 1 — Live Yield Curve
# ============================================================
with tab1:
    st.markdown("### 🇺🇸 US Treasury Yield Curve")

    with st.spinner("Fetching yield data…"):
        yield_data = fetch_yield_curve(api_key)

    # Key metrics row
    two_y = yield_data.get("2Y", 0)
    ten_y = yield_data.get("10Y", 0)
    thirty_y = yield_data.get("30Y", 0)
    spread_2_10 = ten_y - two_y

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("2-Year Yield", f"{two_y:.2f}%")
    c2.metric("10-Year Yield", f"{ten_y:.2f}%")
    c3.metric("30-Year Yield", f"{thirty_y:.2f}%")
    c4.metric("2Y-10Y Spread", f"{spread_2_10:+.2f}%", delta_color="normal")

    st.markdown("<br>", unsafe_allow_html=True)

    # Inversion status
    st.markdown(
        f"**Curve Status:** {_inversion_badge(spread_2_10)}",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # Yield curve chart
    fig = _plotly_yield_curve(yield_data, label="US Treasury Yield Curve", show_ns=True)
    st.plotly_chart(fig, use_container_width=True)

    # Tenor table
    with st.expander("📋 Yield Data Table"):
        df_table = pd.DataFrame(
            {
                "Tenor": list(yield_data.keys()),
                "Maturity (Years)": [TENOR_YEARS[t] for t in yield_data],
                "Yield (%)": [f"{v:.3f}" for v in yield_data.values()],
            }
        )
        st.dataframe(df_table, use_container_width=True, hide_index=True)

    # Nelson-Siegel params
    with st.expander("🔬 Nelson-Siegel Parameters"):
        t_arr = np.array([TENOR_YEARS[t] for t in yield_data])
        y_arr = np.array(list(yield_data.values()))
        try:
            params = fit_nelson_siegel(t_arr, y_arr)
            pc1, pc2, pc3, pc4 = st.columns(4)
            pc1.metric("β₀ (Level)", f"{params['beta0']:.4f}")
            pc2.metric("β₁ (Slope)", f"{params['beta1']:.4f}")
            pc3.metric("β₂ (Curvature)", f"{params['beta2']:.4f}")
            pc4.metric("τ (Decay)", f"{params['tau']:.4f}")
        except Exception as e:
            st.error(f"Could not fit Nelson-Siegel: {e}")

# ============================================================
# TAB 2 — Inversion History
# ============================================================
with tab2:
    st.markdown("### 📉 2Y–10Y Spread & Inversion History")

    col_l, col_r = st.columns([3, 1])
    with col_r:
        start_year = st.selectbox("Start Year", list(range(1990, 2026)), index=15)
    start_date = f"{start_year}-01-01"

    with st.spinner("Fetching historical spread data…"):
        df_spread = fetch_historical_spread(api_key, start=start_date)

    if df_spread is not None and not df_spread.empty:
        fig2 = go.Figure()

        # Recession shading
        rec = df_spread[df_spread["recession"] > 0.5]
        if not rec.empty:
            # Group consecutive recession dates
            rec_dates = pd.to_datetime(rec["date"])
            breaks = (rec_dates.diff() > pd.Timedelta(days=10)).cumsum()
            for _, grp in rec.groupby(breaks):
                fig2.add_vrect(
                    x0=grp["date"].iloc[0],
                    x1=grp["date"].iloc[-1],
                    fillcolor="rgba(239,68,68,0.12)",
                    layer="below",
                    line_width=0,
                    annotation_text="Recession",
                    annotation_position="top left",
                    annotation=dict(font=dict(color=RED, size=10)),
                )

        # Zero line
        fig2.add_hline(y=0, line_dash="dash", line_color=RED, opacity=0.6)

        # Inversion fill
        fig2.add_trace(
            go.Scatter(
                x=df_spread["date"],
                y=df_spread["spread"].clip(upper=0),
                fill="tozeroy",
                fillcolor="rgba(239,68,68,0.20)",
                line=dict(width=0),
                name="Inversion",
                showlegend=True,
            )
        )

        # Spread line
        fig2.add_trace(
            go.Scatter(
                x=df_spread["date"],
                y=df_spread["spread"],
                mode="lines",
                name="2Y-10Y Spread",
                line=dict(color=PURPLE, width=1.8),
                hovertemplate="Date: %{x}<br>Spread: %{y:.2f}%<extra></extra>",
            )
        )

        fig2.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(text="2Y–10Y Treasury Spread", font=dict(size=16, color=PURPLE)),
            xaxis_title="Date",
            yaxis_title="Spread (%)",
            hovermode="x unified",
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Stats
        n_inv = (df_spread["spread"] < 0).sum()
        pct_inv = n_inv / len(df_spread) * 100
        min_spread = df_spread["spread"].min()
        max_spread = df_spread["spread"].max()

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Days Inverted", f"{n_inv:,}")
        s2.metric("% Time Inverted", f"{pct_inv:.1f}%")
        s3.metric("Min Spread", f"{min_spread:.2f}%")
        s4.metric("Max Spread", f"{max_spread:.2f}%")
    else:
        st.error("Failed to load historical spread data.")

# ============================================================
# TAB 3 — Rate Shift Simulator
# ============================================================
with tab3:
    st.markdown("### 🔮 Rate Shift Simulator")
    st.markdown(
        f"<p style='color:{TEXT_MUTED};'>Adjust each tenor by ±300 bps and see the impact on the yield curve and bond prices.</p>",
        unsafe_allow_html=True,
    )

    base_data = fetch_yield_curve(api_key)

    # Sliders
    st.markdown("#### Yield Shift by Tenor (bps)")
    shifts = {}
    cols = st.columns(len(base_data))
    for i, tenor in enumerate(base_data):
        with cols[i]:
            shifts[tenor] = st.slider(
                tenor,
                min_value=-300,
                max_value=300,
                value=0,
                step=5,
                key=f"shift_{tenor}",
            )

    shifted_data = {t: max(0.01, base_data[t] + shifts[t] / 100) for t in base_data}

    # Chart
    t_years_list = [TENOR_YEARS[t] for t in base_data]
    base_yields = list(base_data.values())
    shifted_yields = list(shifted_data.values())

    fig3 = go.Figure()
    fig3.add_trace(
        go.Scatter(
            x=t_years_list,
            y=base_yields,
            mode="lines+markers",
            name="Original Curve",
            line=dict(color=PURPLE, width=3),
            marker=dict(size=8, color=PURPLE),
            hovertemplate="<b>%{text}</b><br>Original: %{y:.2f}%<extra></extra>",
            text=list(base_data.keys()),
        )
    )
    fig3.add_trace(
        go.Scatter(
            x=t_years_list,
            y=shifted_yields,
            mode="lines+markers",
            name="Shifted Curve",
            line=dict(color="#22c55e", width=3, dash="dash"),
            marker=dict(size=8, color="#22c55e"),
            hovertemplate="<b>%{text}</b><br>Shifted: %{y:.2f}%<extra></extra>",
            text=list(shifted_data.keys()),
        )
    )
    # Fill between
    fig3.add_trace(
        go.Scatter(
            x=t_years_list + t_years_list[::-1],
            y=shifted_yields + base_yields[::-1],
            fill="toself",
            fillcolor="rgba(147,51,234,0.10)",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig3.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Original vs Shifted Yield Curve", font=dict(size=16, color=PURPLE)),
        xaxis_title="Maturity (Years)",
        yaxis_title="Yield (%)",
        hovermode="x unified",
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Bond price impact table
    st.markdown("#### 💰 Bond Price Impact (Duration Approximation)")
    st.markdown(
        f"<p style='color:{TEXT_MUTED};'>Assumes par bonds (coupon = YTM) with semi-annual payments.</p>",
        unsafe_allow_html=True,
    )

    rows = []
    tenor_keys = list(base_data.keys())
    for tenor in tenor_keys:
        t_yr = TENOR_YEARS[tenor]
        if t_yr < 0.5:
            continue  # skip very short tenors for bond math
        ytm = base_data[tenor]
        shift_bps = shifts[tenor]
        if shift_bps == 0:
            rows.append(
                {
                    "Tenor": tenor,
                    "Base Yield (%)": f"{ytm:.3f}",
                    "Shift (bps)": "0",
                    "Mod. Duration": "N/A",
                    "Price Change (%)": "0.00",
                }
            )
            continue
        _, mod_dur = compute_duration(ytm, ytm, t_yr)
        convex = compute_convexity(ytm, ytm, t_yr)
        pct_chg = price_change_from_yield_shift(mod_dur, convex, shift_bps)
        rows.append(
            {
                "Tenor": tenor,
                "Base Yield (%)": f"{ytm:.3f}",
                "Shift (bps)": f"{shift_bps:+d}",
                "Mod. Duration": f"{mod_dur:.2f}",
                "Price Change (%)": f"{pct_chg:+.2f}",
            }
        )

    if rows:
        df_impact = pd.DataFrame(rows)
        st.dataframe(df_impact, use_container_width=True, hide_index=True)

    # Summary metrics
    any_shift = [t for t in base_data if shifts[t] != 0]
    if any_shift:
        st.markdown("#### 10Y Bond Quick Stats")
        ten_ytm = base_data.get("10Y", 4.0)
        ten_shift = shifts.get("10Y", 0)
        _, ten_dur = compute_duration(ten_ytm, ten_ytm, 10.0)
        ten_conv = compute_convexity(ten_ytm, ten_ytm, 10.0)
        ten_chg = price_change_from_yield_shift(ten_dur, ten_conv, ten_shift)

        m1, m2, m3 = st.columns(3)
        m1.metric("10Y Modified Duration", f"{ten_dur:.2f} yrs")
        m2.metric("10Y Convexity", f"{ten_conv:.2f}")
        m3.metric("10Y Price Change", f"{ten_chg:+.2f}%", delta_color="inverse")

# ============================================================
# TAB 4 — Historical Comparison
# ============================================================
with tab4:
    st.markdown("### 📊 Historical Yield Curve Comparison")
    st.markdown(
        f"<p style='color:{TEXT_MUTED};'>Pick any date to compare its yield curve against today's curve.</p>",
        unsafe_allow_html=True,
    )

    hist_date = st.date_input(
        "Select Historical Date",
        value=pd.Timestamp("2019-01-02"),
        min_value=pd.Timestamp("1990-01-01"),
        max_value=pd.Timestamp.today() - pd.Timedelta(days=1),
        key="hist_date_picker",
    )

    if st.button("📥 Load Historical Curve"):
        with st.spinner(f"Fetching yield curve for {hist_date}…"):
            hist_data = fetch_historical_curve(api_key, str(hist_date))
            today_data = fetch_yield_curve(api_key)

        # Align tenors
        common_tenors = [t for t in TENOR_YEARS if t in hist_data and t in today_data]
        t_years_c = [TENOR_YEARS[t] for t in common_tenors]
        hist_yields = [hist_data[t] for t in common_tenors]
        today_yields = [today_data[t] for t in common_tenors]

        fig4 = go.Figure()
        fig4.add_trace(
            go.Scatter(
                x=t_years_c,
                y=hist_yields,
                mode="lines+markers",
                name=f"Historical ({hist_date})",
                line=dict(color="#f59e0b", width=3),
                marker=dict(size=9, color="#f59e0b", line=dict(color="white", width=1.5)),
                hovertemplate="<b>%{text}</b><br>Historical: %{y:.2f}%<extra></extra>",
                text=common_tenors,
            )
        )
        fig4.add_trace(
            go.Scatter(
                x=t_years_c,
                y=today_yields,
                mode="lines+markers",
                name="Today",
                line=dict(color=PURPLE, width=3),
                marker=dict(size=9, color=PURPLE, line=dict(color="white", width=1.5)),
                hovertemplate="<b>%{text}</b><br>Today: %{y:.2f}%<extra></extra>",
                text=common_tenors,
            )
        )
        fig4.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(
                text=f"Yield Curve: {hist_date} vs Today",
                font=dict(size=16, color=PURPLE),
            ),
            xaxis_title="Maturity (Years)",
            yaxis_title="Yield (%)",
            hovermode="x unified",
        )
        st.plotly_chart(fig4, use_container_width=True)

        # Difference table
        st.markdown("#### Yield Difference (Today − Historical)")
        diff_rows = []
        for t in common_tenors:
            diff = today_data[t] - hist_data[t]
            diff_rows.append(
                {
                    "Tenor": t,
                    f"Historical {hist_date} (%)": f"{hist_data[t]:.3f}",
                    "Today (%)": f"{today_data[t]:.3f}",
                    "Δ (bps)": f"{diff * 100:+.1f}",
                }
            )
        df_diff = pd.DataFrame(diff_rows)
        st.dataframe(df_diff, use_container_width=True, hide_index=True)

        # Spread comparison
        hy_2 = hist_data.get("2Y", None)
        hy_10 = hist_data.get("10Y", None)
        ty_2 = today_data.get("2Y", None)
        ty_10 = today_data.get("10Y", None)
        if all(v is not None for v in [hy_2, hy_10, ty_2, ty_10]):
            hist_spread = hy_10 - hy_2
            today_spread = ty_10 - ty_2
            sc1, sc2 = st.columns(2)
            sc1.markdown(
                f"**Historical 2Y-10Y Spread:** {_inversion_badge(hist_spread)}",
                unsafe_allow_html=True,
            )
            sc2.markdown(
                f"**Today 2Y-10Y Spread:** {_inversion_badge(today_spread)}",
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f"""
            <div style="background:{BG_CARD};border:1px dashed {BORDER};border-radius:12px;
                        padding:3rem;text-align:center;color:{TEXT_MUTED};">
                Select a date above and click <strong>Load Historical Curve</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    f"""
    <div style="text-align:center;color:{TEXT_MUTED};font-size:0.8rem;
                border-top:1px solid {BORDER};padding-top:1.5rem;">
        Bond Yield Curve Modeller &nbsp;·&nbsp;
        Data via FRED (Federal Reserve Economic Data) &nbsp;·&nbsp;
        Nelson-Siegel model for curve fitting
    </div>
    """,
    unsafe_allow_html=True,
)
