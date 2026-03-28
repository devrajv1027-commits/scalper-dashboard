import streamlit as st
import requests
import pandas as pd
import numpy as np
import json
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Config ────────────────────────────────────────────────────────
GIST_TOKEN    = st.secrets.get("GIST_TOKEN", "")
GIST_FILENAME = "scalper_bot_state.json"

DNA = {
    "fast_ema"        : 11,
    "slow_ema"        : 27,
    "rsi_period"      : 7,
    "rsi_max_entry"   : 61,
    "rsi_min_entry"   : 22,
    "stop_loss_pct"   : 0.014,
    "take_profit_pct" : 0.3126,
    "min_volume_ratio": 0.3374,
}

STARTING_CAPITAL = 10_000.00

st.set_page_config(
    page_title="Scalper Bot Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Styling ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 16px;
        margin: 4px;
        border: 1px solid #2d3247;
    }
    .metric-value { font-size: 28px; font-weight: bold; color: #ffffff; }
    .metric-label { font-size: 12px; color: #8b8fa8; margin-bottom: 4px; }
    .status-waiting { color: #f0a500; font-size: 18px; font-weight: bold; }
    .status-holding { color: #00c853; font-size: 18px; font-weight: bold; }
    .status-bought  { color: #00c853; font-size: 18px; font-weight: bold; }
    .thinking-box {
        background: #1e2130;
        border-radius: 10px;
        padding: 20px;
        border-left: 4px solid #f0a500;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Data fetchers ─────────────────────────────────────────────────

@st.cache_data(ttl=60)
def fetch_eth_data():
    r = requests.get("https://api.kraken.com/0/public/OHLC",
                     params={"pair": "ETHUSD", "interval": 60}, timeout=10)
    data = r.json()
    pair_key = [k for k in data["result"] if k != "last"][0]
    df = pd.DataFrame(data["result"][pair_key],
                      columns=["timestamp","open","high","low","close","vwap","volume","trades"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df = df.set_index("timestamp")
    for col in ["open","high","low","close","volume"]:
        df[col] = df[col].astype(float)
    df = df[["open","high","low","close","volume"]].dropna()

    close = df["close"]
    for p in [DNA["fast_ema"], DNA["slow_ema"]]:
        df[f"ema_{p}"] = close.ewm(span=p, adjust=False).mean()

    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(DNA["rsi_period"]).mean()
    loss  = (-delta.clip(upper=0)).rolling(DNA["rsi_period"]).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    df["volume_sma_20"] = df["volume"].rolling(20).mean()
    df["volume_ratio"]  = df["volume"] / df["volume_sma_20"].replace(0, np.nan)

    return df.dropna()

@st.cache_data(ttl=60)
def fetch_bot_state():
    if not GIST_TOKEN:
        return None
    r = requests.get("https://api.github.com/gists",
                     headers={"Authorization": f"token {GIST_TOKEN}"}, timeout=10)
    for g in r.json():
        if GIST_FILENAME in g.get("files", {}):
            r2 = requests.get(f"https://api.github.com/gists/{g['id']}",
                              headers={"Authorization": f"token {GIST_TOKEN}"}, timeout=10)
            content = r2.json()["files"][GIST_FILENAME]["content"]
            return json.loads(content)
    return None

# ── Load data ─────────────────────────────────────────────────────

df    = fetch_eth_data()
state = fetch_bot_state() or {
    "capital": STARTING_CAPITAL, "position": 0, "entry_price": None,
    "stop_loss": None, "take_profit": None, "trades": [], "total_checks": 0
}

current_price = float(df.iloc[-1]["close"])
fast_ema      = float(df.iloc[-1][f"ema_{DNA['fast_ema']}"])
slow_ema      = float(df.iloc[-1][f"ema_{DNA['slow_ema']}"])
rsi           = float(df.iloc[-1]["rsi"])
vol_ratio     = float(df.iloc[-1]["volume_ratio"])

position    = state.get("position", 0)
capital     = state.get("capital", STARTING_CAPITAL)
entry_price = state.get("entry_price")
stop_loss   = state.get("stop_loss")
take_profit = state.get("take_profit")
trades      = state.get("trades", [])

portfolio   = capital + (position * current_price if position > 0 else 0)
total_return = (portfolio - STARTING_CAPITAL) / STARTING_CAPITAL * 100
wins        = len([t for t in trades if t.get("pnl_usd", 0) > 0])
win_rate    = wins / len(trades) * 100 if trades else 0
total_pnl   = sum(t.get("pnl_usd", 0) for t in trades)

# ── Signal analysis ───────────────────────────────────────────────

ema_gap_pct    = (fast_ema - slow_ema) / slow_ema * 100
rsi_in_range   = DNA["rsi_min_entry"] < rsi < DNA["rsi_max_entry"]
vol_ok         = vol_ratio >= DNA["min_volume_ratio"]
ema_crossed_up = fast_ema > slow_ema

prev_fast = float(df.iloc[-2][f"ema_{DNA['fast_ema']}"])
prev_slow = float(df.iloc[-2][f"ema_{DNA['slow_ema']}"])
just_crossed = (prev_fast <= prev_slow) and (fast_ema > slow_ema)
buy_signal = just_crossed and rsi_in_range and vol_ok

# ── Header ────────────────────────────────────────────────────────

st.title("📈 Scalper Bot — Live Dashboard")
st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Auto-refreshes every 60s  |  Checks: {state.get('total_checks', 0)}")

# ── Top metrics ───────────────────────────────────────────────────

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("ETH Price", f"${current_price:,.2f}")
with col2:
    color = "normal" if total_return >= 0 else "inverse"
    st.metric("Portfolio", f"${portfolio:,.2f}", f"{total_return:+.2f}%")
with col3:
    st.metric("Trades", len(trades), f"{win_rate:.0f}% win rate" if trades else "No trades yet")
with col4:
    st.metric("Total P&L", f"${total_pnl:+,.2f}")
with col5:
    st.metric("Cash Available", f"${capital:,.2f}")

st.divider()

# ── Bot status ────────────────────────────────────────────────────

col_status, col_thinking = st.columns([1, 2])

with col_status:
    st.subheader("🤖 Bot Status")
    if buy_signal:
        st.markdown('<div class="status-bought">🟢 BUY SIGNAL FIRING!</div>', unsafe_allow_html=True)
    elif position > 0:
        unrealised = (current_price - entry_price) / entry_price * 100 if entry_price else 0
        unrealised_usd = position * (current_price - entry_price) if entry_price else 0
        st.markdown('<div class="status-holding">📦 HOLDING ETH</div>', unsafe_allow_html=True)
        st.metric("Entry Price", f"${entry_price:,.2f}")
        st.metric("Unrealised P&L", f"${unrealised_usd:+,.2f}", f"{unrealised:+.2f}%")
        st.metric("Stop Loss", f"${stop_loss:,.2f}")
        st.metric("Take Profit", f"${take_profit:,.2f}")
    else:
        st.markdown('<div class="status-waiting">⏳ WAITING FOR SIGNAL</div>', unsafe_allow_html=True)

with col_thinking:
    st.subheader("🧠 What The Bot Is Thinking")

    conditions = {
        f"EMA {DNA['fast_ema']}h crossed above EMA {DNA['slow_ema']}h": just_crossed,
        f"RSI between {DNA['rsi_min_entry']} and {DNA['rsi_max_entry']} (currently {rsi:.1f})": rsi_in_range,
        f"Volume ratio ≥ {DNA['min_volume_ratio']} (currently {vol_ratio:.2f})": vol_ok,
    }

    for condition, met in conditions.items():
        icon = "✅" if met else "❌"
        st.markdown(f"{icon} {condition}")

    st.markdown("---")

    if position == 0:
        if ema_crossed_up:
            st.info(f"EMA 11h is ABOVE EMA 27h by {abs(ema_gap_pct):.2f}% — waiting for crossover on next candle")
        else:
            st.warning(f"EMA 11h is BELOW EMA 27h by {abs(ema_gap_pct):.2f}% — need upward crossover to buy")
    else:
        dist_to_sl = (current_price - stop_loss) / current_price * 100 if stop_loss else 0
        dist_to_tp = (take_profit - current_price) / current_price * 100 if take_profit else 0
        st.success(f"Holding {position:.4f} ETH — {dist_to_sl:.1f}% above stop loss, {dist_to_tp:.1f}% below take profit")

st.divider()

# ── Price chart ───────────────────────────────────────────────────

st.subheader("📊 ETH Price Chart — Last 168 Hours (7 Days)")

chart_df = df.tail(168)

fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                    row_heights=[0.6, 0.2, 0.2],
                    subplot_titles=("ETH/USD Price with EMAs", "RSI", "Volume"))

# Candlestick
fig.add_trace(go.Candlestick(
    x=chart_df.index, open=chart_df["open"], high=chart_df["high"],
    low=chart_df["low"], close=chart_df["close"],
    name="ETH", increasing_line_color="#00c853", decreasing_line_color="#ff1744"
), row=1, col=1)

# EMAs
fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df[f"ema_{DNA['fast_ema']}"],
    line=dict(color="#00bcd4", width=2), name=f"EMA {DNA['fast_ema']}h"), row=1, col=1)

fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df[f"ema_{DNA['slow_ema']}"],
    line=dict(color="#ff9800", width=2), name=f"EMA {DNA['slow_ema']}h"), row=1, col=1)

# Mark trades on chart
for t in trades:
    trade_time = pd.to_datetime(t.get("time", ""))
    entry_p = t.get("entry")
    exit_p  = t.get("exit")
    pnl     = t.get("pnl_usd", 0)
    if entry_p:
        fig.add_trace(go.Scatter(x=[trade_time], y=[entry_p],
            mode="markers", marker=dict(symbol="triangle-up", size=12, color="#00c853"),
            name="Buy", showlegend=False), row=1, col=1)
    if exit_p:
        color = "#00c853" if pnl > 0 else "#ff1744"
        fig.add_trace(go.Scatter(x=[trade_time], y=[exit_p],
            mode="markers", marker=dict(symbol="triangle-down", size=12, color=color),
            name="Sell", showlegend=False), row=1, col=1)

# Mark current position
if position > 0 and entry_price:
    fig.add_hline(y=entry_price, line_dash="dash", line_color="#ffffff",
                  annotation_text=f"Entry ${entry_price:,.2f}", row=1, col=1)
    if stop_loss:
        fig.add_hline(y=stop_loss, line_dash="dash", line_color="#ff1744",
                      annotation_text=f"Stop ${stop_loss:,.2f}", row=1, col=1)
    if take_profit:
        fig.add_hline(y=take_profit, line_dash="dash", line_color="#00c853",
                      annotation_text=f"TP ${take_profit:,.2f}", row=1, col=1)

# RSI
fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["rsi"],
    line=dict(color="#9c27b0", width=1.5), name="RSI"), row=2, col=1)
fig.add_hline(y=DNA["rsi_max_entry"], line_dash="dot", line_color="#ff9800", row=2, col=1)
fig.add_hline(y=DNA["rsi_min_entry"], line_dash="dot", line_color="#00bcd4", row=2, col=1)

# Volume
colors = ["#00c853" if chart_df["close"].iloc[i] >= chart_df["open"].iloc[i]
          else "#ff1744" for i in range(len(chart_df))]
fig.add_trace(go.Bar(x=chart_df.index, y=chart_df["volume"],
    marker_color=colors, name="Volume"), row=3, col=1)

fig.update_layout(
    height=700, template="plotly_dark",
    xaxis_rangeslider_visible=False,
    paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
fig.update_yaxes(gridcolor="#1e2130")
fig.update_xaxes(gridcolor="#1e2130")

st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Indicators ────────────────────────────────────────────────────

st.subheader("📡 Live Indicators")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(f"EMA {DNA['fast_ema']}h (Fast)", f"${fast_ema:,.2f}",
              "Above slow ✅" if fast_ema > slow_ema else "Below slow ❌")
with col2:
    st.metric(f"EMA {DNA['slow_ema']}h (Slow)", f"${slow_ema:,.2f}")
with col3:
    rsi_status = "Overbought ⚠️" if rsi > DNA["rsi_max_entry"] else "Oversold ⚠️" if rsi < DNA["rsi_min_entry"] else "Normal ✅"
    st.metric("RSI", f"{rsi:.1f}", rsi_status)
with col4:
    st.metric("Volume Ratio", f"{vol_ratio:.2f}",
              "OK ✅" if vol_ok else "Low ❌")

st.divider()

# ── Trade history ─────────────────────────────────────────────────

st.subheader("📋 Trade History")

if trades:
    trade_rows = []
    for t in reversed(trades):
        pnl = t.get("pnl_usd", 0)
        trade_rows.append({
            "Time"      : t.get("time", "")[:16],
            "Reason"    : t.get("reason", ""),
            "Entry $"   : f"${t.get('entry', 0):,.2f}",
            "Exit $"    : f"${t.get('exit', 0):,.2f}",
            "P&L $"     : f"${pnl:+,.2f}",
            "P&L %"     : f"{t.get('pnl_pct', 0):+.2f}%",
            "Result"    : "✅ WIN" if pnl > 0 else "❌ LOSS",
        })
    st.dataframe(pd.DataFrame(trade_rows), use_container_width=True, hide_index=True)

    # P&L chart
    if len(trades) > 1:
        cumulative_pnl = []
        running = 0
        for t in trades:
            running += t.get("pnl_usd", 0)
            cumulative_pnl.append({"time": t.get("time", "")[:16], "pnl": running})

        pnl_df = pd.DataFrame(cumulative_pnl)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=pnl_df["time"], y=pnl_df["pnl"],
            fill="tozeroy",
            line=dict(color="#00c853" if running >= 0 else "#ff1744", width=2),
            name="Cumulative P&L"
        ))
        fig2.update_layout(
            title="Cumulative P&L Over Time",
            height=300, template="plotly_dark",
            paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        )
        st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No trades yet — the bot is waiting for the right signal.")

st.divider()

# ── Analytics ─────────────────────────────────────────────────────

if trades:
    st.subheader("📊 Analytics")
    col1, col2, col3, col4 = st.columns(4)

    losses = [t for t in trades if t.get("pnl_usd", 0) <= 0]
    avg_win  = sum(t["pnl_usd"] for t in trades if t["pnl_usd"] > 0) / wins if wins else 0
    avg_loss = sum(t["pnl_usd"] for t in losses) / len(losses) if losses else 0
    profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")
    best_trade  = max(trades, key=lambda t: t.get("pnl_usd", 0))
    worst_trade = min(trades, key=lambda t: t.get("pnl_usd", 0))

    with col1:
        st.metric("Win Rate", f"{win_rate:.1f}%")
    with col2:
        st.metric("Profit Factor", f"{profit_factor:.2f}")
    with col3:
        st.metric("Best Trade", f"${best_trade.get('pnl_usd', 0):+,.2f}")
    with col4:
        st.metric("Worst Trade", f"${worst_trade.get('pnl_usd', 0):+,.2f}")

    st.divider()

# ── Auto refresh ──────────────────────────────────────────────────

st.caption("Dashboard auto-refreshes every 60 seconds")
st.markdown("""
<script>
setTimeout(function() { window.location.reload(); }, 60000);
</script>
""", unsafe_allow_html=True)
