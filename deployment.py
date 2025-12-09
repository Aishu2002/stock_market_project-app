import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import datetime, timedelta

# PAGE CONFIG
st.set_page_config(
    page_title="Stock Price Forecasting App",
    page_icon="📈",
    layout="wide"
)

# CSS for padding
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

.description-box {
    background-color: #f5f7fa;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #4a90e2;
    margin-top: 15px;
    font-size: 15px;
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)


# LOAD DATA
@st.cache_data
def load_data():
    df = pd.read_csv("full_stock_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").asfreq("D").ffill()
    return df

@st.cache_data
def load_model_comparison():
    dfc = pd.read_csv("model_comparison.csv")
    dfc["Date"] = pd.to_datetime(dfc["Date"])
    dfc = dfc.set_index("Date")
    return dfc

compare_df = load_model_comparison()

@st.cache_resource
def load_model():
    return joblib.load("arima_model.pkl")

df = load_data()
model = load_model()

ts = df["Close"]


# SIDEBAR INPUTS
st.sidebar.header("⚙️ Controls")

min_date = ts.index.min().date()
max_date = ts.index.max().date()

start_date_input = st.sidebar.date_input("Start Date", value=min_date, min_value=min_date, max_value=max_date)
end_date_input   = st.sidebar.date_input("End Date",   value=max_date, min_value=min_date, max_value=max_date)

if start_date_input > end_date_input:
    st.sidebar.error("❌ Start date cannot exceed end date.")
    st.stop()

forecast_days = st.sidebar.slider("Forecast Days", 7, 60, 30)

start = pd.to_datetime(start_date_input)
end = pd.to_datetime(end_date_input)

hist = df.loc[start:end]


# TITLE
st.title("📈 Stock Price Forecasting Dashboard (ARIMA)")
st.subheader("Interactive Forecasting with Data-Driven Insights")


# FORECASTING
last_date = ts.index[-1]
forecast_vals = model.forecast(steps=forecast_days)
forecast_index = pd.date_range(last_date + timedelta(days=1), periods=forecast_days)
forecast_series = pd.Series(forecast_vals, index=forecast_index)

forecast_start = forecast_series.index[0].date()
forecast_end   = forecast_series.index[-1].date()


# METRIC CARDS
m1, m2, m3 = st.columns([1, 2, 2])
m1.metric("Last Close", f"{ts.iloc[-1]:.2f}")
m2.metric("Forecast Range", f"{forecast_start} → {forecast_end}")
m3.metric("Selected Range", f"{start.date()} → {end.date()}")

st.markdown("---")


# ---------------------------------------------------------
# 1️⃣ MAIN GRAPH — FULL + SELECTED + FORECAST
# ---------------------------------------------------------
st.header("1️⃣ Close Price – Full History + Selected Range + Forecast")

fig_main = go.Figure()
fig_main.add_trace(go.Scatter(x=ts.index, y=ts, name="Full History", line=dict(color="lightgrey")))
fig_main.add_trace(go.Scatter(x=hist.index, y=hist["Close"], name="Selected Range", line=dict(color="blue", width=3)))
fig_main.add_trace(go.Scatter(x=forecast_series.index, y=forecast_series, name="Forecast", line=dict(color="red", dash="dash", width=3)))

fig_main.update_layout(height=500, xaxis_title="Date", yaxis_title="Close Price")
st.plotly_chart(fig_main, use_container_width=True)

# 🔵 Dynamic Description
price_change = hist["Close"].iloc[-1] - hist["Close"].iloc[0]
pct_change = (price_change / hist["Close"].iloc[0]) * 100

if price_change > 0:
    direction = f"an upward movement of <strong>{pct_change:.2f}%</strong>"
else:
    direction = f"a downward movement of <strong>{abs(pct_change):.2f}%</strong>"

st.markdown(f"""
<div class="description-box">
The line chart shows the evolution of closing prices over the full dataset with your selected period highlighted.
During the chosen range from <strong>{start.date()}</strong> to <strong>{end.date()}</strong>, the stock experienced {direction}, indicating short-term price momentum.
The red dashed curve extends this pattern into the future, offering a model-generated forecast for the next <strong>{forecast_days} days</strong>.
This visualization helps you assess both recent behavior and expected near-term direction.
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ---------------------------------------------------------
# 2️⃣ IN-SAMPLE MODEL FIT
# ---------------------------------------------------------
st.header("2️⃣ Actual vs Model Prediction")

start_i, end_i = 1, len(ts)-1
fitted_vals = model.predict(start=start_i, end=end_i)
fitted_vals.index = ts.index[start_i:end_i+1]

fig_fit = go.Figure()
fig_fit.add_trace(go.Scatter(x=ts.index, y=ts, name="Actual", line=dict(color="blue")))
fig_fit.add_trace(go.Scatter(x=fitted_vals.index, y=fitted_vals, name="Model Fit", line=dict(color="orange", width=2)))
fig_fit.update_layout(height=450, xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig_fit, use_container_width=True)

# 🔵 Description
st.markdown(f"""
<div class="description-box">
This graph compares the <strong>actual historical prices</strong> with the <strong>ARIMA model’s fitted values</strong>.  
A strong overlap between the blue and orange curves indicates that ARIMA captures underlying price behavior accurately.  
Areas where the model diverges often represent market shocks, high volatility, or non-linear fluctuations.  
Understanding this fit helps evaluate how reliable the forecasts may be for future periods.
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ---------------------------------------------------------
# 3️⃣ OHLC CANDLESTICK
# ---------------------------------------------------------
st.header("3️⃣ OHLC Candlestick Chart with Moving Averages")

fig_ohlc = go.Figure([
    go.Candlestick(x=hist.index, open=hist["Open"], high=hist["High"],
                   low=hist["Low"], close=hist["Close"])
])

hist_ma = hist.copy()
hist_ma["MA20"] = hist["Close"].rolling(20).mean()
hist_ma["MA50"] = hist["Close"].rolling(50).mean()

fig_ohlc.add_trace(go.Scatter(x=hist_ma.index, y=hist_ma["MA20"], name="MA20", line=dict(color="blue")))
fig_ohlc.add_trace(go.Scatter(x=hist_ma.index, y=hist_ma["MA50"], name="MA50", line=dict(color="orange")))

fig_ohlc.update_layout(height=450, xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig_ohlc, use_container_width=True)

# 🔵 Description
st.markdown(f"""
<div class="description-box">
The candlestick chart highlights <strong>daily trading behavior</strong>, revealing intraday volatility through highs and lows.
Large candles or long wicks signify strong buying or selling pressure during the selected period.  
Moving averages MA20 and MA50 help smooth short-term noise, showing clearer directional trends.
Crossovers between these averages can serve as early signals for bullish or bearish shifts.
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ---------------------------------------------------------
# 4️⃣ VOLATILITY
# ---------------------------------------------------------
st.header("4️⃣ 10-Day Rolling Volatility")

df["Vol_10"] = df["Close"].rolling(10).std()

fig_vol = go.Figure()
fig_vol.add_trace(go.Scatter(x=df.index, y=df["Vol_10"], name="Volatility", line=dict(width=2)))
fig_vol.update_layout(height=400, xaxis_title="Date", yaxis_title="Volatility")
st.plotly_chart(fig_vol, use_container_width=True)

# 🔵 Description
vol_mean = df["Vol_10"].loc[start:end].mean()
vol_state = "higher-than-normal" if vol_mean > df["Vol_10"].mean() else "relatively stable"

st.markdown(f"""
<div class="description-box">
This chart tracks <strong>10-day rolling volatility</strong>, indicating how quickly and unpredictably prices are changing.
During your selected period, volatility appears <strong>{vol_state}</strong>, reflecting the level of market uncertainty.
Higher volatility usually accompanies price breakouts or corrections, while low volatility suggests consolidation.
This indicator provides a sense of short-term risk and market behavior.
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ---------------------------------------------------------
# 5️⃣ ALL MODELS COMPARISON
# ---------------------------------------------------------
st.header("5️⃣ Actual vs All Models Comparison")

fig_all = go.Figure()
for name in ["Actual", "ARIMA", "SARIMA", "XGBoost", "LSTM"]:
    fig_all.add_trace(go.Scatter(x=compare_df.index, y=compare_df[name], mode="lines", name=name, line=dict(width=2)))

fig_all.update_layout(height=550, xaxis_title="Date", yaxis_title="Price", legend=dict(orientation="h"))
st.plotly_chart(fig_all, use_container_width=True)


st.markdown(f"""
<div class="description-box">
This comparison graph evaluates forecast accuracy across all models using historical data.  
Based on the provided metrics, <strong>LSTM achieved the highest R² score (0.9597)</strong>, indicating the strongest pattern capture,  
while <strong>ARIMA delivered the lowest error overall (RMSE = 2.54)</strong>, making it the most stable traditional model.  
In contrast, <strong>XGBoost struggled (R² = -0.10, RMSE = 32.22)</strong>, showing poor alignment with the actual trend.
This view helps identify which model performs best across the full historical dataset.
</div>
""", unsafe_allow_html=True)

st.markdown("---")



# 6️⃣ FORECAST TABLE
st.header("6️⃣ Forecast Table")

forecast_table = pd.DataFrame({"Predicted Close": forecast_series})
st.dataframe(forecast_table.style.format({"Predicted Close": "{:.2f}"}))

csv = forecast_table.to_csv().encode("utf-8")
st.download_button("📥 Download Forecast CSV", csv, "forecast.csv", "text/csv")
