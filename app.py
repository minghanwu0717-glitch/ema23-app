# -*- coding: utf-8 -*-
# Streamlit Web App: EMA23 Long-Swing Backtest (3% / 1% rule) — Plotly互動版

import io
import re
import time
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go

# ========= 全域預設參數 =========
DEFAULT_EMA_SPAN = 23
DEFAULT_CROSS_FILTER = 0.03   # 3%
DEFAULT_CONSEC_FILTER = 0.01  # 1%
DEFAULT_CONSEC_N = 2
DEFAULT_LOOKBACK = "2y"

st.set_page_config(page_title="EMA23 Strategy Backtest", page_icon="📈", layout="wide")

# ========= 小工具 =========
def normalize_ticker(raw: str) -> str:
    s = raw.strip().upper()
    if re.fullmatch(r"\d+[A-Z]?", s) and not s.endswith(".TW"):
        s = s.rstrip("T") + ".TW"
    return s

@st.cache_data(show_spinner=False, ttl=600)
def download_df(ticker: str, lookback: str) -> pd.DataFrame:
    df = yf.download(
        ticker, period=lookback, interval="1d",
        auto_adjust=True, group_by="column", progress=False
    ).reset_index()

    # 扁平欄位
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    # 別名處理
    rename_map = {}
    for c in list(df.columns):
        low = str(c).lower()
        if "date"  in low and "Date"  not in df.columns: rename_map[c] = "Date"
        if "close" in low and "Close" not in df.columns: rename_map[c] = "Close"
        if "high"  in low and "High"  not in df.columns: rename_map[c] = "High"
        if "low"   in low and "Low"   not in df.columns: rename_map[c] = "Low"
    if rename_map:
        df = df.rename(columns=rename_map)

    required = {"Date", "Close", "High", "Low"}
    missing = required - set(df.columns)
    if missing or df.empty:
        raise RuntimeError(f"Data unavailable or columns missing: {missing} | cols={list(df.columns)}")

    return df

def backtest(df: pd.DataFrame, ema_span: int, cross_filter: float, consec_filter: float, consec_n: int) -> pd.DataFrame:
    out = df.copy()
    out["EMA"] = out["Close"].ewm(span=ema_span, adjust=False).mean()
    first_valid = out["EMA"].first_valid_index()
    if first_valid is None:
        return pd.DataFrame(columns=["Buy Date","Sell Date","Buy Px","Sell Px","Profit %"])

    start_i = int(first_valid) + 1
    trades = []
    position = None
    above_cnt = 0
    below_cnt = 0

    for i in range(start_i, len(out)):
        pc = float(out["Close"].iat[i-1])
        pe = float(out["EMA"].iat[i-1])
        cc = float(out["Close"].iat[i])
        ce = float(out["EMA"].iat[i])
        ch = float(out["High"].iat[i])
        cl = float(out["Low"].iat[i])
        dt = pd.to_datetime(out["Date"].iat[i]).date()

        above_cnt = above_cnt + 1 if (cc - ce) / ce > consec_filter else 0
        below_cnt = below_cnt + 1 if (ce - cc) / ce > consec_filter else 0

        buy_A  = (pc <= pe) and (cc > ce)  and (ch >= ce * (1.0 + cross_filter))
        buy_B  = (above_cnt >= consec_n)
        sell_A = (pc >= pe) and (cc < ce)  and (cl <= ce * (1.0 - cross_filter))
        sell_B = (below_cnt >= consec_n)

        if position is None:
            if buy_A or buy_B:
                position = (dt, cc)
                above_cnt = below_cnt = 0
        else:
            if sell_A or sell_B:
                buy_date, buy_px = position
                sell_date, sell_px = dt, cc
                profit_pct = (sell_px - buy_px) / buy_px * 100.0
                trades.append({
                    "Buy Date":  buy_date,
                    "Sell Date": sell_date,
                    "Buy Px":    round(buy_px, 2),
                    "Sell Px":   round(sell_px, 2),
                    "Profit %":  round(profit_pct, 2),
                })
                position = None
                above_cnt = below_cnt = 0

    if position is not None:
        buy_date, buy_px = position
        trades.append({
            "Buy Date":  buy_date,
            "Sell Date": None,
            "Buy Px":    round(buy_px, 2),
            "Sell Px":   None,
            "Profit %":  None,
        })

    return pd.DataFrame(trades)

def summarize(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty or not trades_df["Profit %"].notna().any():
        return pd.DataFrame({
            "Metric": ["Total trades","Closed trades","Win rate (%)","Total return (%)","Avg per trade (%)"],
            "Value":  [len(trades_df), 0, 0.0, 0.0, 0.0]
        })
    profits = trades_df["Profit %"].dropna()
    total_trades = len(trades_df)
    closed = len(profits)
    win_rate = (profits > 0).mean() * 100
    total_ret = profits.sum()
    avg_ret = profits.mean()
    return pd.DataFrame({
        "Metric": ["Total trades","Closed trades","Win rate (%)","Total return (%)","Avg per trade (%)"],
        "Value":  [total_trades, closed, round(win_rate,2), round(total_ret,2), round(avg_ret,2)]
    })

def to_excel_bytes(trades_df: pd.DataFrame, summary_df: pd.DataFrame, ticker: str, ema_span: int) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as writer:
        trades_df.to_excel(writer, index=False, sheet_name="Trades")
        summary_df.to_excel(writer, index=False, sheet_name="Summary")
    bio.seek(0)
    return bio.read()

# ========= Plotly 繪圖（互動） =========
def make_plotly_figure(df: pd.DataFrame, trades_df: pd.DataFrame, ema_span: int, title: str) -> go.Figure:
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d["EMA"] = d["Close"].ewm(span=ema_span, adjust=False).mean()

    fig = go.Figure()

    # Close
    fig.add_trace(go.Scatter(
        x=d["Date"], y=d["Close"],
        mode="lines", name="Close",
        line=dict(color="black", width=1)
    ))
    # EMA
    fig.add_trace(go.Scatter(
        x=d["Date"], y=d["EMA"],
        mode="lines", name=f"EMA{ema_span}",
        line=dict(color="#ff8c00", width=2)
    ))

    # Buy/Sell/Open markers
    if not trades_df.empty:
        closed = trades_df[trades_df["Sell Date"].notna()]
        openpos = trades_df[trades_df["Sell Date"].isna()]

        if not closed.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(closed["Buy Date"]),
                y=closed["Buy Px"],
                mode="markers",
                name="Buy",
                marker=dict(symbol="triangle-up", size=12, color="green"),
                hovertemplate="Buy: %{y}<br>%{x|%Y-%m-%d}<extra></extra>"
            ))
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(closed["Sell Date"]),
                y=closed["Sell Px"],
                mode="markers",
                name="Sell",
                marker=dict(symbol="triangle-down", size=12, color="red"),
                hovertemplate="Sell: %{y}<br>%{x|%Y-%m-%d}<extra></extra>"
            ))
        if not openpos.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(openpos["Buy Date"]),
                y=openpos["Buy Px"],
                mode="markers",
                name="Open",
                marker=dict(symbol="triangle-up", size=14, color="gold", line=dict(color="black", width=1)),
                hovertemplate="Open: %{y}<br>%{x|%Y-%m-%d}<extra></extra>"
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    fig.update_xaxes(rangeslider_visible=False)
    return fig

def fig_to_png_bytes_plotly(fig: go.Figure) -> bytes:
    # 需要 kaleido
    png = fig.to_image(format="png", scale=2, engine="kaleido")
    return png

# ========= 介面 =========
st.title("📈 EMA23 Strategy Backtest (3% / 1% rule) — Interactive")

with st.sidebar:
    st.header("Settings")
    raw_ticker = st.text_input("Ticker (e.g., 2317 / 2330.TW / NVDA)", value="3645.TW").strip()
    lookback = st.selectbox("History", ["1y","2y","3y","5y"], index=1)
    ema_span = st.number_input("EMA span", min_value=5, max_value=200, value=DEFAULT_EMA_SPAN, step=1)
    cross_filter = st.number_input("Crossover filter (%)", min_value=0.0, max_value=10.0, value=DEFAULT_CROSS_FILTER*100, step=0.5) / 100.0
    consec_filter = st.number_input("Consecutive filter (%)", min_value=0.0, max_value=5.0, value=DEFAULT_CONSEC_FILTER*100, step=0.25) / 100.0
    consec_n = st.number_input("Consecutive bars (>=)", min_value=1, max_value=10, value=DEFAULT_CONSEC_N, step=1)
    run_btn = st.button("Run Backtest 🚀", use_container_width=True)

if run_btn:
    try:
        ticker = normalize_ticker(raw_ticker)
        st.write(f"**Using ticker:** `{ticker}`")
        with st.spinner("Downloading & backtesting..."):
            df = download_df(ticker, lookback)
            trades_df = backtest(df, ema_span, cross_filter, consec_filter, int(consec_n))
            summary_df = summarize(trades_df)
            time.sleep(0.2)

        col1, col2 = st.columns([2,1])
        with col1:
            st.subheader("Trades")
            if trades_df.empty:
                st.info("No trades found with current parameters.")
            else:
                st.dataframe(trades_df, use_container_width=True)

        with col2:
            st.subheader("Summary")
            st.table(summary_df)

        # 互動圖
        st.subheader("Chart (Pinch to zoom on mobile)")
        fig = make_plotly_figure(df, trades_df, ema_span, f"{ticker} EMA{ema_span} Strategy (3% / 1% rule)")
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

        # 下載區
        st.subheader("Download")
        xlsx_bytes = to_excel_bytes(trades_df, summary_df, ticker, ema_span)
        st.download_button(
            "📄 Download Excel (Trades + Summary)",
            data=xlsx_bytes,
            file_name=f"trades_{ticker.replace('.','_')}_EMA{ema_span}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

        # 圖片下載（Plotly -> PNG）
        try:
            png_bytes = fig_to_png_bytes_plotly(fig)
            st.download_button(
                "🖼️ Download Chart (PNG)",
                data=png_bytes,
                file_name=f"chart_{ticker.replace('.','_')}_EMA{ema_span}.png",
                mime="image/png",
                use_container_width=True
            )
        except Exception as e:
            st.info("若要下載圖檔，請在 requirements.txt 加入 `kaleido`。")

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()
else:
    st.info("輸入代碼與參數，按下 **Run Backtest 🚀** 開始。手機可雙指縮放圖表。")
