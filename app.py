from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf


st.set_page_config(
    page_title="股票策略回測",
    page_icon="📈",
    layout="wide",
)


@dataclass
class BacktestResult:
    data: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, float | int]


def _flatten_yfinance_columns(data: pd.DataFrame) -> pd.DataFrame:
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


@st.cache_data(ttl=60 * 30, show_spinner=False)
def load_price_data(ticker: str, start: date, end: date) -> pd.DataFrame:
    data = yf.download(
        ticker,
        start=start,
        end=end + timedelta(days=1),
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    data = _flatten_yfinance_columns(data)
    if data.empty:
        return data

    data = data.rename(columns={column: column.title() for column in data.columns})
    data.index = pd.to_datetime(data.index).tz_localize(None)
    return data.dropna(subset=["Close"])


@st.cache_data(ttl=60 * 60 * 8, show_spinner=False)
def load_google_trends(keyword: str, start: date, end: date, geo: str) -> pd.DataFrame:
    if not keyword.strip():
        return pd.DataFrame()

    try:
        from pytrends.request import TrendReq

        pytrends = TrendReq(hl="zh-TW", tz=480, timeout=(10, 25), retries=1, backoff_factor=0.2)
        timeframe = f"{start.strftime('%Y-%m-%d')} {end.strftime('%Y-%m-%d')}"
        pytrends.build_payload([keyword], cat=0, timeframe=timeframe, geo=geo, gprop="")
        trends = pytrends.interest_over_time()
    except Exception:
        return pd.DataFrame()

    if trends.empty or keyword not in trends.columns:
        return pd.DataFrame()

    trends = trends[[keyword]].rename(columns={keyword: "Trend"})
    trends.index = pd.to_datetime(trends.index).tz_localize(None)
    trends = trends[~trends.index.duplicated(keep="last")]
    return trends


def add_indicators(
    data: pd.DataFrame,
    rsi_window: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
    trend_window: int,
    trends: Optional[pd.DataFrame],
) -> pd.DataFrame:
    df = data.copy()
    close = df["Close"]

    df["Return"] = close.pct_change().fillna(0)
    df["EmaFast"] = close.ewm(span=macd_fast, adjust=False).mean()
    df["EmaSlow"] = close.ewm(span=macd_slow, adjust=False).mean()
    df["Macd"] = df["EmaFast"] - df["EmaSlow"]
    df["MacdSignal"] = df["Macd"].ewm(span=macd_signal, adjust=False).mean()
    df["MacdHist"] = df["Macd"] - df["MacdSignal"]

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / rsi_window, min_periods=rsi_window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / rsi_window, min_periods=rsi_window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["Rsi"] = (100 - (100 / (1 + rs))).fillna(50)

    if trends is not None and not trends.empty:
        trend_daily = trends.reindex(df.index.union(trends.index)).sort_index().ffill().reindex(df.index)
        df["Trend"] = trend_daily["Trend"].fillna(method="ffill").fillna(0)
    else:
        df["Trend"] = 50.0

    df["TrendMa"] = df["Trend"].rolling(trend_window, min_periods=1).mean()
    df["TrendMomentum"] = df["Trend"].diff(5).fillna(0)
    return df


def run_backtest(
    df: pd.DataFrame,
    use_macd: bool,
    use_rsi: bool,
    use_trends: bool,
    min_confirmations: int,
    rsi_buy_level: int,
    rsi_sell_level: int,
    initial_capital: float,
    fee_rate: float,
) -> BacktestResult:
    data = df.copy()

    buy_signals = []
    sell_signals = []

    if use_macd:
        buy_signals.append(data["Macd"] > data["MacdSignal"])
        sell_signals.append(data["Macd"] < data["MacdSignal"])
    if use_rsi:
        buy_signals.append((data["Rsi"] >= rsi_buy_level) & (data["Rsi"] < rsi_sell_level))
        sell_signals.append((data["Rsi"] >= rsi_sell_level) | (data["Rsi"] < 30))
    if use_trends:
        buy_signals.append((data["Trend"] >= data["TrendMa"]) & (data["TrendMomentum"] >= 0))
        sell_signals.append((data["Trend"] < data["TrendMa"]) & (data["TrendMomentum"] < 0))

    if not buy_signals:
        buy_score = pd.Series(0, index=data.index)
        sell_score = pd.Series(0, index=data.index)
    else:
        buy_score = pd.concat(buy_signals, axis=1).sum(axis=1)
        sell_score = pd.concat(sell_signals, axis=1).sum(axis=1)

    active_signal_count = max(len(buy_signals), 1)
    threshold = min(min_confirmations, active_signal_count)
    raw_position = pd.Series(0, index=data.index, dtype=int)

    in_position = False
    for idx in data.index:
        if not in_position and buy_score.loc[idx] >= threshold:
            in_position = True
        elif in_position and sell_score.loc[idx] >= 1:
            in_position = False
        raw_position.loc[idx] = int(in_position)

    data["BuyScore"] = buy_score
    data["SellScore"] = sell_score
    data["SignalPosition"] = raw_position
    data["Position"] = raw_position.shift(1).fillna(0)
    data["Trade"] = data["SignalPosition"].diff().fillna(data["SignalPosition"])
    data["StrategyReturn"] = data["Position"] * data["Return"] - data["Trade"].abs() * fee_rate
    data["Portfolio"] = initial_capital * (1 + data["StrategyReturn"]).cumprod()
    data["Benchmark"] = initial_capital * (1 + data["Return"]).cumprod()
    data["Drawdown"] = data["Portfolio"] / data["Portfolio"].cummax() - 1

    trades = build_trade_log(data, initial_capital)
    metrics = calculate_metrics(data, trades)
    return BacktestResult(data=data, trades=trades, metrics=metrics)


def build_trade_log(data: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    entries = data[data["Trade"] == 1]
    exits = data[data["Trade"] == -1]
    rows = []

    open_entry = None
    for dt, row in data.iterrows():
        if row["Trade"] == 1:
            open_entry = (dt, row["Close"], row["Portfolio"])
        elif row["Trade"] == -1 and open_entry is not None:
            entry_dt, entry_price, entry_value = open_entry
            exit_price = row["Close"]
            pnl = (exit_price / entry_price) - 1
            rows.append(
                {
                    "買進日期": entry_dt.date(),
                    "買進價": entry_price,
                    "賣出日期": dt.date(),
                    "賣出價": exit_price,
                    "單筆報酬率": pnl,
                    "持有天數": (dt - entry_dt).days,
                    "資產變化": row["Portfolio"] - entry_value,
                }
            )
            open_entry = None

    if open_entry is not None:
        entry_dt, entry_price, entry_value = open_entry
        last = data.iloc[-1]
        rows.append(
            {
                "買進日期": entry_dt.date(),
                "買進價": entry_price,
                "賣出日期": "尚未賣出",
                "賣出價": last["Close"],
                "單筆報酬率": (last["Close"] / entry_price) - 1,
                "持有天數": (data.index[-1] - entry_dt).days,
                "資產變化": last["Portfolio"] - entry_value,
            }
        )

    if not rows:
        return pd.DataFrame(columns=["買進日期", "買進價", "賣出日期", "賣出價", "單筆報酬率", "持有天數", "資產變化"])
    return pd.DataFrame(rows)


def calculate_metrics(data: pd.DataFrame, trades: pd.DataFrame) -> dict[str, float | int]:
    total_return = data["Portfolio"].iloc[-1] / data["Portfolio"].iloc[0] - 1
    benchmark_return = data["Benchmark"].iloc[-1] / data["Benchmark"].iloc[0] - 1
    years = max((data.index[-1] - data.index[0]).days / 365.25, 1 / 365.25)
    annual_return = (1 + total_return) ** (1 / years) - 1
    annual_volatility = data["StrategyReturn"].std() * np.sqrt(252)
    sharpe = annual_return / annual_volatility if annual_volatility else 0
    max_drawdown = data["Drawdown"].min()
    trade_count = len(trades)
    win_rate = float((trades["單筆報酬率"] > 0).mean()) if trade_count else 0

    return {
        "total_return": total_return,
        "benchmark_return": benchmark_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "trade_count": trade_count,
        "win_rate": win_rate,
    }


def format_percent(value: float) -> str:
    return f"{value * 100:,.2f}%"


def build_chart(result: BacktestResult) -> go.Figure:
    data = result.data
    buys = data[data["Trade"] == 1]
    sells = data[data["Trade"] == -1]

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.42, 0.2, 0.18, 0.2],
        subplot_titles=("價格與買賣點", "策略資產 vs. 買進持有", "MACD", "RSI / Google Trends"),
    )

    fig.add_trace(go.Scatter(x=data.index, y=data["Close"], name="收盤價", line=dict(color="#2563eb", width=2)), row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=buys.index,
            y=buys["Close"],
            mode="markers",
            name="買進",
            marker=dict(symbol="triangle-up", size=12, color="#16a34a", line=dict(width=1, color="white")),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sells.index,
            y=sells["Close"],
            mode="markers",
            name="賣出",
            marker=dict(symbol="triangle-down", size=12, color="#dc2626", line=dict(width=1, color="white")),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(go.Scatter(x=data.index, y=data["Portfolio"], name="策略資產", line=dict(color="#0f766e", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["Benchmark"], name="買進持有", line=dict(color="#64748b", width=2, dash="dot")), row=2, col=1)

    fig.add_trace(go.Scatter(x=data.index, y=data["Macd"], name="MACD", line=dict(color="#7c3aed", width=1.6)), row=3, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MacdSignal"], name="MACD Signal", line=dict(color="#f97316", width=1.4)), row=3, col=1)
    fig.add_trace(go.Bar(x=data.index, y=data["MacdHist"], name="MACD Hist", marker_color="#94a3b8"), row=3, col=1)

    fig.add_trace(go.Scatter(x=data.index, y=data["Rsi"], name="RSI", line=dict(color="#0891b2", width=1.8)), row=4, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["Trend"], name="Google Trends", line=dict(color="#ea580c", width=1.5)), row=4, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#dc2626", row=4, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="#94a3b8", row=4, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#16a34a", row=4, col=1)

    fig.update_layout(
        height=940,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=70, b=20),
    )
    fig.update_yaxes(title_text="價格", row=1, col=1)
    fig.update_yaxes(title_text="資產", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    fig.update_yaxes(title_text="RSI / 熱度", range=[0, 100], row=4, col=1)
    return fig


def render_metric_cards(metrics: dict[str, float | int]) -> None:
    cols = st.columns(4)
    cols[0].metric("策略總收益率", format_percent(float(metrics["total_return"])))
    cols[1].metric("買進持有收益率", format_percent(float(metrics["benchmark_return"])))
    cols[2].metric("年化收益率", format_percent(float(metrics["annual_return"])))
    cols[3].metric("最大回撤", format_percent(float(metrics["max_drawdown"])))

    cols = st.columns(4)
    cols[0].metric("Sharpe", f"{float(metrics['sharpe']):.2f}")
    cols[1].metric("年化波動率", format_percent(float(metrics["annual_volatility"])))
    cols[2].metric("交易次數", f"{int(metrics['trade_count'])}")
    cols[3].metric("勝率", format_percent(float(metrics["win_rate"])))


def main() -> None:
    st.title("股票策略回測")
    st.caption("使用歷史價格、MACD、RSI 與 Google Trends 熱度做多空訊號模擬。結果僅供研究，不構成投資建議。")

    with st.sidebar:
        st.header("資料")
        ticker = st.text_input("股票代號", value="AAPL", help="美股如 AAPL、TSLA；台股可試 2330.TW。").strip().upper()
        today = date.today()
        default_start = today.replace(year=today.year - 5)
        start = st.date_input("開始日期", value=default_start, max_value=today - timedelta(days=30))
        end = st.date_input("結束日期", value=today, max_value=today)

        st.header("策略")
        use_macd = st.checkbox("使用 MACD", value=True)
        use_rsi = st.checkbox("使用 RSI", value=True)
        use_trends = st.checkbox("使用 Google Trends", value=True)
        min_confirmations = st.slider("進場至少符合幾個訊號", 1, 3, 2)

        st.subheader("MACD")
        macd_fast = st.number_input("快線 EMA", 5, 30, 12)
        macd_slow = st.number_input("慢線 EMA", 10, 80, 26)
        macd_signal = st.number_input("訊號線 EMA", 3, 30, 9)

        st.subheader("RSI")
        rsi_window = st.number_input("RSI 週期", 5, 40, 14)
        rsi_buy_level = st.slider("RSI 進場下限", 30, 60, 45)
        rsi_sell_level = st.slider("RSI 過熱出場", 60, 90, 72)

        st.subheader("Google Trends")
        trend_keyword = st.text_input("搜尋關鍵字", value=ticker.split(".")[0])
        trend_geo = st.selectbox("地區", options=["", "US", "TW"], format_func=lambda x: "全球" if x == "" else x, index=0)
        trend_window = st.number_input("熱度均線天數", 5, 120, 30)

        st.header("回測")
        initial_capital = st.number_input("初始資金", min_value=1000, value=100000, step=10000)
        fee_rate = st.number_input("單次交易成本", min_value=0.0, max_value=0.05, value=0.001, step=0.0005, format="%.4f")

    if start >= end:
        st.error("開始日期必須早於結束日期。")
        return

    if macd_fast >= macd_slow:
        st.error("MACD 快線 EMA 必須小於慢線 EMA。")
        return

    with st.spinner("下載歷史價格與 Google Trends 資料..."):
        prices = load_price_data(ticker, start, end)
        trends = load_google_trends(trend_keyword, start, end, trend_geo) if use_trends else pd.DataFrame()

    if prices.empty:
        st.error("找不到這個股票代號的歷史價格，請確認 ticker 是否正確。")
        return

    if use_trends and trends.empty:
        st.warning("Google Trends 目前無法取得資料，這次回測會以中性熱度處理。部署後若 pytrends 可連線，會自動套用真實熱度。")

    enriched = add_indicators(
        prices,
        rsi_window=int(rsi_window),
        macd_fast=int(macd_fast),
        macd_slow=int(macd_slow),
        macd_signal=int(macd_signal),
        trend_window=int(trend_window),
        trends=trends,
    ).dropna()

    result = run_backtest(
        enriched,
        use_macd=use_macd,
        use_rsi=use_rsi,
        use_trends=use_trends,
        min_confirmations=int(min_confirmations),
        rsi_buy_level=int(rsi_buy_level),
        rsi_sell_level=int(rsi_sell_level),
        initial_capital=float(initial_capital),
        fee_rate=float(fee_rate),
    )

    render_metric_cards(result.metrics)
    st.plotly_chart(build_chart(result), use_container_width=True)

    tab_trades, tab_data, tab_rules = st.tabs(["交易紀錄", "回測資料", "策略規則"])

    with tab_trades:
        if result.trades.empty:
            st.info("這段期間沒有觸發完整交易。可以調低進場確認數，或放寬 RSI / Trends 條件。")
        else:
            formatted = result.trades.copy()
            for column in ["買進價", "賣出價", "資產變化"]:
                formatted[column] = formatted[column].map(lambda value: f"{value:,.2f}" if isinstance(value, (int, float, np.floating)) else value)
            formatted["單筆報酬率"] = formatted["單筆報酬率"].map(format_percent)
            st.dataframe(formatted, use_container_width=True, hide_index=True)

    with tab_data:
        export = result.data.copy()
        export.index.name = "Date"
        st.download_button(
            "下載回測 CSV",
            data=export.to_csv().encode("utf-8-sig"),
            file_name=f"{ticker}_strategy_backtest.csv",
            mime="text/csv",
        )
        st.dataframe(export.tail(300), use_container_width=True)

    with tab_rules:
        st.markdown(
            """
            - MACD：MACD 線高於 Signal 線視為多方，低於 Signal 線視為出場風險。
            - RSI：RSI 介於進場下限與過熱區間時視為可進場，過熱或跌破 30 時出場。
            - Google Trends：搜尋熱度高於熱度均線且五期動能為正時視為需求增溫。
            - 回測使用隔日持倉：今天產生訊號，下一個交易日才計入報酬，以降低未來函數偏誤。
            """
        )


if __name__ == "__main__":
    main()
