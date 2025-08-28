# -*- coding: utf-8 -*-
# Streamlit Web App: EMA23 Long-Swing Backtest (3% / 1% rule)
# 一個網址，手機可用；輸入代碼→回測→表格/績效/圖→下載報表&圖片

import io
import re
import time
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ===== Global Strategy Params (可在側欄調整) =====
DEFAULT_EMA_SPAN = 23
DEFAULT_CROSS_FILTER = 0.03   # 3% on crossover day
DEFAULT_CONSEC_FILTER = 0.01  # 1% consecutive filter
DEFAULT_CONSEC_N = 2
DEFAULT_LOOKBACK = "2y"

st.set_page_config(page_title="EMA23 Strategy Backtest", page_icon="📈", layout="wide")

# ===== Helpers =====
def normalize_ticker(raw: str) -> str:
    s = raw.strip().upper()
    # 純數字或數字+T 視為台股，自動補 .TW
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

    # 常見欄位別名處理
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

def plot_chart(df: pd.DataFrame, trades_df: pd.DataFrame, ema_span: int, title: str):
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d["EMA"] = d["Close"].ewm(span=ema_span, adjust=False).mean()

    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(d["Date"], d["Close"], label="Close", linewidth=1)
    ax.plot(d["Date"], d["EMA"],   label=f"EMA{ema_span}", linewidth=1.4)

    closed = trades_df[trades_df["Sell Date"].notna()]
    openpos = trades_df[trades_df["Sell Date"].isna()]
    for _, r in closed.iterrows():
        ax.scatter(pd.to_datetime(r["Buy Date"]),  r["Buy Px"],  marker="^", s=90, color="green", label="Buy")
        ax.scatter(pd.to_datetime(r["Sell Date"]), r["Sell Px"], marker="v", s=90, color="red",   label="Sell")
    for _, r in openpos.iterrows():
        ax.scatter(pd.to_datetime(r["Buy Date"]),  r["Buy Px"],  marker="^", s=110, color="gold", edgecolors="black", label="Open")

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_xlabel("Date"); ax.set_ylabel("Price")
    ax.set_title(title)
    # 去重 legend
    handles, labels = ax.get_legend_handles_labels()
    uniq = {}
    for h, l in zip(handles, labels):
        if l not in uniq: uniq[l] = h
    ax.legend(uniq.values(), uniq.keys())
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig

def to_excel_bytes(trades_df: pd.DataFrame, summary_df: pd.DataFrame, ticker: str, ema_span: int) -> bytes:
    bio = io.BytesIO()
    try:
        with pd.ExcelWriter(bio, engine="xlsxwriter") as writer:
            trades_df.to_excel(writer, index=False, sheet_name="Trades")
            summary_df.to_excel(writer, index=False, sheet_name="Summary")
        bio.seek(0)
    except Exception:
        # 退化：至少輸出交易表
        with pd.ExcelWriter(bio) as writer:
            trades_df.to_excel(writer, index=False, sheet_name="Trades")
        bio.seek(0)
    return bio.read()

def fig_to_png_bytes(fig) -> bytes:
    bio = io.BytesIO()
    fig.savefig(bio, format="png", dpi=150, bbox_inches="tight")
    bio.seek(0)
    return bio.read()

# ===== UI =====
st.title("📈 EMA23 Strategy Backtest (3% / 1% rule)")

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

        # Chart
        st.subheader("Chart")
        fig = plot_chart(df, trades_df, ema_span, f"{ticker} EMA{ema_span} Strategy (3% / 1% rule)")
        st.pyplot(fig, use_container_width=True)

        # Downloads
        st.subheader("Download")
        xlsx_bytes = to_excel_bytes(trades_df, summary_df, ticker, ema_span)
        st.download_button(
            "📄 Download Excel (Trades + Summary)",
            data=xlsx_bytes,
            file_name=f"trades_{ticker.replace('.','_')}_EMA{ema_span}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
        png_bytes = fig_to_png_bytes(fig)
        st.download_button(
            "🖼️ Download Chart (PNG)",
            data=png_bytes,
            file_name=f"chart_{ticker.replace('.','_')}_EMA{ema_span}.png",
            mime="image/png",
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()
else:
    st.info("輸入代碼與參數，按下 **Run Backtest 🚀** 開始。手機也能用喔！")
