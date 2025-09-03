# -*- coding: utf-8 -*-
# EMA23 回測（3% / 1% 規則）— Plotly 互動版 + 明日預掛觸發價 + K棒 + 成交量 + 最後價標示
# 圖上的線條/圖例用英文，其餘 UI 皆為繁體中文

import io
import re
import time
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests  # ← 新增：抓取台股中文名稱

# ============ 預設參數 ============
DEFAULT_EMA_SPAN = 23
DEFAULT_CROSS_FILTER = 0.03   # 3%
DEFAULT_CONSEC_FILTER = 0.01  # 1%
DEFAULT_CONSEC_N = 2

st.set_page_config(page_title="EMA23 回測（3%/1%）", page_icon="📈", layout="wide")

# ============ 小工具 ============
def normalize_ticker(raw: str) -> str:
    s = raw.strip().upper()
    # 台股只輸入數字（或尾碼一個英文字）時自動補 .TW 或 .TWO
    if re.fullmatch(r"\d+[A-Z]?", s) and not (s.endswith(".TW") or s.endswith(".TWO")):
        # 先試 .TW
        test_tw = s + ".TW"
        try:
            df = yf.download(test_tw, period="1d", progress=False)
            if not df.empty:
                return test_tw
        except Exception:
            pass
        # 再試 .TWO
        test_two = s + ".TWO"
        try:
            df = yf.download(test_two, period="1d", progress=False)
            if not df.empty:
                return test_two
        except Exception:
            pass
        # 都沒有就回傳原始
        return test_tw  # 預設回傳 .TW
    return s

def _has_cjk(s: str) -> bool:
    """偵測是否包含中日韓文字（用來判斷 yfinance 名稱是否已是中文）"""
    return any('\u4e00' <= ch <= '\u9fff' for ch in str(s))

@st.cache_data(show_spinner=False, ttl=60*60*24)
def get_stock_name(ticker: str) -> str:
    """
    取得股票名稱：台股優先用 TWSE API 中文，否則 fallback twstock，再否則 yfinance。
    回傳格式：鴻海（Hon Hai Precision Industry Co., Ltd.）或 Hon Hai Precision Industry Co., Ltd.
    """
    import re
    import yfinance as yf
    import requests

    s = ticker.upper()
    zh_name = ""
    en_name = ""

    # 1) 台股優先：TWSE 即時 API
    m_tse  = re.match(r"^(\d{4})\.TW$",  s)
    m_otc  = re.match(r"^(\d{4})\.TWO$", s)
    try:
        if m_tse or m_otc:
            code = (m_tse or m_otc).group(1)
            market = "tse" if m_tse else "otc"
            url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch={market}_{code}.tw&json=1&delay=0"
            headers = {
                "Referer": "https://mis.twse.com.tw/stock/index.jsp",
                "User-Agent": "Mozilla/5.0"
            }
            r = requests.get(url, headers=headers, timeout=5)
            if r.ok:
                j = r.json()
                arr = j.get("msgArray") or []
                if arr and isinstance(arr, list):
                    name_tw = (arr[0].get("n") or "").strip()
                    name_en = (arr[0].get("nf") or "").strip()
                    # 判斷 n 欄位是否為中文
                    if re.search(r'[\u4e00-\u9fff]', name_tw):
                        zh_name = name_tw
                        en_name = name_en if name_en and name_en != zh_name else ""
                    else:
                        en_name = name_en or name_tw
    except Exception:
        pass

    # 2) fallback: twstock 套件（如有安裝）
    try:
        import twstock
        m = re.match(r"^(\d{4})\.TW$", s)
        if m:
            code = m.group(1)
            stock = twstock.codes.get(code)
            if stock:
                zh_name = stock.name
    except Exception:
        pass

    # 3) fallback: yfinance
    try:
        info = yf.Ticker(s).get_info()
    except Exception:
        info = {}

    def _has_cjk(s):
        return any('\u4e00' <= ch <= '\u9fff' for ch in str(s))

    # 補英文名稱
    if not en_name:
        en_name = info.get("longName") or info.get("shortName") or ""

    # 組合顯示
    if zh_name:
        if en_name and zh_name not in en_name:
            return f"{zh_name}（{en_name}）"
        return zh_name
    # 沒中文，直接顯示英文
    return en_name or ""

@st.cache_data(show_spinner=False, ttl=600)
def download_df(ticker: str, lookback: str) -> pd.DataFrame:
    df = yf.download(
        ticker, period=lookback, interval="1d",
        auto_adjust=True, group_by="column", progress=False
    ).reset_index()

    # 扁平化欄位
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    # 常見別名對應
    rename = {}
    for c in list(df.columns):
        low = str(c).lower()
        if "date"   in low and "Date"   not in df.columns: rename[c] = "Date"
        if "open"   in low and "Open"   not in df.columns: rename[c] = "Open"
        if "close"  in low and "Close"  not in df.columns: rename[c] = "Close"
        if "high"   in low and "High"   not in df.columns: rename[c] = "High"
        if "low"    in low and "Low"    not in df.columns: rename[c] = "Low"
        if "volume" in low and "Volume" not in df.columns: rename[c] = "Volume"
    if rename:
        df = df.rename(columns=rename)

    need = {"Date", "Open", "Close", "High", "Low", "Volume"}
    if df.empty or (need - set(df.columns)):
        raise RuntimeError(f"資料不足或缺欄位：{need - set(df.columns)}，實際欄位：{list(df.columns)}")
    return df

def backtest(df: pd.DataFrame, ema_span: int,
             cross_filter: float, consec_filter: float, consec_n: int) -> pd.DataFrame:
    out = df.copy()
    out["EMA"] = out["Close"].ewm(span=ema_span, adjust=False).mean()

    first_valid = out["EMA"].first_valid_index()
    if first_valid is None:
        return pd.DataFrame(columns=["買進日", "賣出日", "進價", "賣價", "利潤%"])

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

        # 連續 >1% / < -1% 統計
        above_cnt = above_cnt + 1 if (cc - ce) / ce > consec_filter else 0
        below_cnt = below_cnt + 1 if (ce - cc) / ce > consec_filter else 0

        # 規則 A：突破/跌破 3%（同時要求昨收在 EMA 下/上）
        buy_A  = (pc <= pe) and (cc > ce)  and (ch >= ce * (1.0 + cross_filter))
        sell_A = (pc >= pe) and (cc < ce)  and (cl <= ce * (1.0 - cross_filter))
        # 規則 B：連續 N 根（每根 >= 1%）
        buy_B  = (above_cnt >= consec_n)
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
                    "買進日":  buy_date,
                    "賣出日":  sell_date,
                    "進價":    round(buy_px, 2),
                    "賣價":    round(sell_px, 2),
                    "利潤%":   round(profit_pct, 2),
                })
                position = None
                above_cnt = below_cnt = 0

    if position is not None:
        buy_date, buy_px = position
        trades.append({
            "買進日":  buy_date,
            "賣出日":  None,
            "進價":    round(buy_px, 2),
            "賣價":    None,
            "利潤%":   None,
        })
    return pd.DataFrame(trades)

def summarize(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty or not trades_df["利潤%"].notna().any():
        return pd.DataFrame({
            "項目": ["總交易數", "已平倉數", "勝率(%)", "總報酬(%)", "每筆平均(%)"],
            "數值": [len(trades_df), 0, 0.0, 0.0, 0.0]
        })
    profits = trades_df["利潤%"].dropna()
    return pd.DataFrame({
        "項目": ["總交易數", "已平倉數", "勝率(%)", "總報酬(%)", "每筆平均(%)"],
        "數值": [
            len(trades_df),
            len(profits),
            round((profits > 0).mean() * 100, 2),
            round(profits.sum(), 2),
            round(profits.mean(), 2)
        ]
    })

def to_excel_bytes(trades_df: pd.DataFrame, summary_df: pd.DataFrame,
                   ticker: str, ema_span: int) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as writer:
        trades_df.to_excel(writer, index=False, sheet_name="交易明細")
        summary_df.to_excel(writer, index=False, sheet_name="摘要統計")
    bio.seek(0)
    return bio.read()

# ============ 圖表（英文圖例） ============
def make_plotly_figure(df: pd.DataFrame, trades_df: pd.DataFrame,
                       ema_span: int, title: str) -> go.Figure:
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d["EMA"] = d["Close"].ewm(span=ema_span, adjust=False).mean()

    # 成交量顏色：漲紅跌綠（以當日 Close vs Open）
    vol_colors = np.where(d["Close"] >= d["Open"], "red", "green")

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.75, 0.25], vertical_spacing=0.05,
        subplot_titles=(title, "Volume")
    )

    # --- K 棒（漲紅、跌綠）---
    fig.add_trace(go.Candlestick(
        x=d["Date"], open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
        name="Candle",
        increasing_line_color="red",   increasing_fillcolor="red",
        decreasing_line_color="green", decreasing_fillcolor="green",
        showlegend=True
    ), row=1, col=1)

    # --- Close（亮藍） ---
    fig.add_trace(go.Scatter(
        x=d["Date"], y=d["Close"], mode="lines", name="Close",
        line=dict(color="#1f77b4", width=1.2)
    ), row=1, col=1)

    # --- EMA（橘色）---
    fig.add_trace(go.Scatter(
        x=d["Date"], y=d["EMA"], mode="lines", name=f"EMA{ema_span}",
        line=dict(color="#ff8c00", width=2)
    ), row=1, col=1)

    # --- 成交量（下圖，柱狀） ---
    fig.add_trace(go.Bar(
        x=d["Date"], y=d["Volume"], name="Volume",
        marker=dict(color=vol_colors), opacity=0.8, showlegend=False
    ), row=2, col=1)

    # --- 買賣點標記 ---
    if not trades_df.empty:
        closed = trades_df[trades_df["賣出日"].notna()]
        openpos = trades_df[trades_df["賣出日"].isna()]

        if not closed.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(closed["買進日"]), y=closed["進價"],
                mode="markers", name="Buy",
                marker=dict(symbol="triangle-up", size=12, color="goldenrod", line=dict(width=0.5, color="black")),
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(closed["賣出日"]), y=closed["賣價"],
                mode="markers", name="Sell",
                marker=dict(symbol="triangle-down", size=12, color="purple", line=dict(width=0.5, color="black")),
            ), row=1, col=1)
        if not openpos.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(openpos["買進日"]), y=openpos["進價"],
                mode="markers", name="Open",
                marker=dict(symbol="triangle-up", size=14, color="gold",
                            line=dict(color="black", width=1)),
            ), row=1, col=1)

    # --- 顯示最後一筆數值（右上角註記） ---
    last = d.iloc[-1]
    last_text = f"Close: {last['Close']:.2f}<br>EMA{ema_span}: {last['EMA']:.2f}<br>Vol: {int(last['Volume']):,}"
    fig.add_annotation(
        x=last["Date"], y=last["High"] if pd.notna(last["High"]) else last["Close"],
        xref="x", yref="y1",
        text=last_text, showarrow=True, arrowhead=2, ax=40, ay=-60,
        bgcolor="rgba(255,255,255,0.8)", bordercolor="black", borderwidth=1,
        align="left"
    )

    # 版面 & 座標
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=60, b=10),
    )
    fig.update_xaxes(rangeslider_visible=False, row=1, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig

# ============ 明日「預掛」觸發價 ============
def compute_nextday_triggers(today_close: float, today_ema: float, ema_span: int,
                              cross_filter: float, consec_filter: float, consec_n: int,
                              streak_up: int, streak_dn: int):
    """
    回傳明日可預掛觸發價：
      - 突破/跌破 3%：需昨收在 EMA 下/上 → 建議才有效
      - 連續 1%：僅當今天已連續 (N-1) 根時，才提供隔日達標價
    公式：
      K = 2 / (span + 1),  E_t = 今日 EMA
      買進(3%): P >= [(1+f)(1-K)]/[1-K(1+f)] * E_t
      賣出(3%): P <= [(1-f)(1-K)]/[1-K+Kf]   * E_t
      連續(1%) 類同，將 f 換 g
    """
    K = 2.0 / (ema_span + 1.0)
    E = float(today_ema)

    den_buy = 1.0 - K * (1.0 + cross_filter)
    den_sel = 1.0 - K + K * cross_filter
    crossover_buy_price  = ((1.0 + cross_filter) * (1.0 - K) / den_buy) * E if den_buy > 0 else np.nan
    crossover_sell_price = ((1.0 - cross_filter) * (1.0 - K) / den_sel) * E if den_sel > 0 else np.nan

    consec_buy_price = np.nan
    consec_sell_price = np.nan
    if streak_up >= max(0, consec_n - 1):
        den_cb = 1.0 - K * (1.0 + consec_filter)
        consec_buy_price = ((1.0 + consec_filter) * (1.0 - K) / den_cb) * E if den_cb > 0 else np.nan
    if streak_dn >= max(0, consec_n - 1):
        den_cs = 1.0 - K + K * consec_filter
        consec_sell_price = ((1.0 - consec_filter) * (1.0 - K) / den_cs) * E if den_cs > 0 else np.nan

    return dict(
        crossover_buy = round(float(crossover_buy_price), 2)  if np.isfinite(crossover_buy_price)  else None,
        crossover_sell= round(float(crossover_sell_price), 2) if np.isfinite(crossover_sell_price) else None,
        consec_buy    = round(float(consec_buy_price), 2)     if np.isfinite(consec_buy_price)     else None,
        consec_sell   = round(float(consec_sell_price), 2)    if np.isfinite(consec_sell_price)    else None,
        prereq_buy_ok  = (today_close <= today_ema),
        prereq_sell_ok = (today_close >= today_ema)
    )

# ============ UI ============
st.title("📈 EMA23 回測（3% / 1% 規則）— 互動圖 + 明日預掛 + K棒&量")

with st.sidebar:
    st.header("參數設定")
    raw_ticker = st.text_input("股票代碼（例：2317 / 2330.TW / NVDA）", value="3645.TW").strip()
    lookback = st.selectbox("歷史期間", ["1y", "2y", "3y", "5y"], index=1)
    ema_span = st.number_input("EMA 期間（天）", min_value=5, max_value=200, value=DEFAULT_EMA_SPAN, step=1)
    cross_filter = st.number_input("突破/跌破門檻（%）", min_value=0.0, max_value=10.0,
                                   value=DEFAULT_CROSS_FILTER*100, step=0.5) / 100.0
    consec_filter = st.number_input("連續門檻（每根至少 %）", min_value=0.0, max_value=5.0,
                                    value=DEFAULT_CONSEC_FILTER*100, step=0.25) / 100.0
    consec_n = st.number_input("連續根數（≥）", min_value=1, max_value=10,
                               value=DEFAULT_CONSEC_N, step=1)
    show_triggers = st.checkbox("顯示明日『預掛』觸發價", value=True)
    run_btn = st.button("開始回測 🚀", use_container_width=True)

if run_btn:
    try:
        ticker = normalize_ticker(raw_ticker)

        # 取得股票名稱（台股優先中文）
        stock_name = get_stock_name(ticker)

        # 顯示代碼 + 名稱
        if stock_name:
            st.write(f"**目前代碼：** `{ticker}`　｜　**股票名稱：** {stock_name}")
        else:
            st.write(f"**目前代碼：** `{ticker}`　｜　**股票名稱：** —")

        with st.spinner("下載資料與回測中…"):
            df = download_df(ticker, lookback)
            trades_df = backtest(df, int(ema_span), cross_filter, consec_filter, int(consec_n))
            summary_df = summarize(trades_df)
            time.sleep(0.2)

        # 畫面：交易明細 / 摘要
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("交易明細")
            if trades_df.empty:
                st.info("本次參數下尚無交易訊號。")
            else:
                st.dataframe(trades_df, use_container_width=True)
        with c2:
            st.subheader("摘要統計")
            st.table(summary_df)

            # 顯示「最後一筆」數值（同步圖上的 annotation）
            last_row = df.iloc[-1].copy()
            ema_last = df["Close"].ewm(span=int(ema_span), adjust=False).mean().iloc[-1]
            st.metric("最新收盤 Close", f"{last_row['Close']:.2f}")
            st.metric(f"最新 EMA{int(ema_span)}", f"{ema_last:.2f}")
            st.metric("最新成交量 Volume", f"{int(last_row['Volume']):,}")

        # 互動圖（K棒 + Close + EMA；下方成交量）
        st.subheader("走勢圖（手機可雙指縮放）")
        fig = make_plotly_figure(
            df, trades_df, int(ema_span),
            f"{ticker} EMA{int(ema_span)} Strategy (3% / 1% rule)"
        )
        st.plotly_chart(
            fig, use_container_width=True,
            config={"displaylogo": False, "responsive": True}
        )

        # ===== 明日預掛觸發價（中文） =====
        if show_triggers:
            d = df.copy()
            d["EMA"] = d["Close"].ewm(span=int(ema_span), adjust=False).mean()
            d = d.dropna().reset_index(drop=True)

            # 計算最後一天的「已連續」狀態
            up_streak = 0; dn_streak = 0
            for i in range(len(d)):
                c = float(d["Close"].iat[i]); e = float(d["EMA"].iat[i])
                if (c - e) / e > consec_filter:
                    up_streak += 1; dn_streak = 0
                elif (e - c) / e > consec_filter:
                    dn_streak += 1; up_streak = 0
                else:
                    up_streak = dn_streak = 0

            last = d.iloc[-1]
            trig = compute_nextday_triggers(
                today_close=float(last["Close"]),
                today_ema=float(last["EMA"]),
                ema_span=int(ema_span),
                cross_filter=cross_filter,
                consec_filter=consec_filter,
                consec_n=int(consec_n),
                streak_up=up_streak,
                streak_dn=dn_streak
            )

            st.subheader("明日『預掛』觸發價")
            colA, colB, colC = st.columns([1, 1, 1])
            with colA:
                st.metric("突破預掛買價（3%）≥", trig["crossover_buy"])
                if not trig["prereq_buy_ok"]:
                    st.caption("⚠️ 昨收未在 EMA 下方，嚴格規則下此條件不成立。")
            with colB:
                st.metric("突破預掛賣價（3%）≤", trig["crossover_sell"])
                if not trig["prereq_sell_ok"]:
                    st.caption("⚠️ 昨收未在 EMA 上方，嚴格規則下此條件不成立。")
            with colC:
                cb = "—" if trig["consec_buy"]  is None else trig["consec_buy"]
                cs = "—" if trig["consec_sell"] is None else trig["consec_sell"]
                st.metric("連續預掛買價（1%）≥", cb)
                st.metric("連續預掛賣價（1%）≤", cs)
            st.caption("說明：以上價格為**明天日內一旦觸價即成立**之門檻，係以今日 EMA 推導。")

        # 下載
        st.subheader("下載")
        xlsx_bytes = to_excel_bytes(trades_df, summary_df, ticker, int(ema_span))
        st.download_button(
            "📄 下載 Excel（交易明細＋摘要）",
            data=xlsx_bytes,
            file_name=f"trades_{ticker.replace('.','_')}_EMA{int(ema_span)}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

        # ===== 程式與策略說明 =====
        with st.expander("🧭 程式與策略說明（點我展開）", expanded=False):
            st.markdown(r"""
**策略概念（長波段、單次入出）：**

- 指標：EMA（指數移動平均），期間為 *N*（預設 23）。
- 兩組進出規則：
  1. **突破/跌破 3% 規則**  
     - 買進：昨收 ≤ EMA、且當日價格上穿 EMA，**盤中最高價 ≥ EMA × (1+3%)**  
     - 賣出：昨收 ≥ EMA、且當日價格下破 EMA，**盤中最低價 ≤ EMA × (1−3%)**
  2. **連續 1% 規則（≥ 2 根）**  
     - 連續 *n* 根，每根與 EMA 偏離 ≥ 1%（上或下），觀發對應買/賣。

**EMA 更新**  
`pandas.Series.ewm(span=N, adjust=False).mean()` 的平滑係數  
\[
K = \frac{2}{N+1}, \quad EMA_{t+1} = K \cdot P_{t+1} + (1-K)\cdot EMA_t
\]

**前一晚預掛觸發價（隔日 intraday 觸發即可成立）：**

- 由上式推得隔日觸發價（以今日 EMA 估）  
  - **突破買（3%）**  
    \[
    P_{\text{buy}} \ge \frac{(1+f)(1-K)}{1-K(1+f)} \cdot EMA_t
    \]
  - **突破賣（3%）**  
    \[
    P_{\text{sell}} \le \frac{(1-f)(1-K)}{1-K+Kf} \cdot EMA_t
    \]
  - **連續買/賣（1%）**：同上，將 \( f \) 替換為 \( g \)（你的 1%），且需「今天已連續 \(n-1\) 根」才顯示隔日價。

**注意事項**

- 以上僅為教學研究示範，**非投資建議**。盤中跳空、流動性與手續費、掛單型態（市價/限價/停損單）均會影響實作結果。
- 資料來源：Yahoo Finance（`yfinance`），可能存在延遲或調整差異。
- 手機操作：圖表支援**雙指縮放與拖曳**；點圖例可隱藏/顯示線條。
""")

    except Exception as e:
        st.error(f"發生錯誤：{e}")
else:
    st.info("輸入代碼與參數後，按下 **開始回測 🚀**。圖表圖例維持英文，其餘介面為繁體中文。")
