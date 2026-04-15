# ----------------------------
# IMPORT LIBRARIES
# ----------------------------
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

# ----------------------------
# PAGE CONFIG & TITLE
# ----------------------------
st.set_page_config(page_title="RiskLens", layout='wide')
st.title("Market Risk Analysis Dashboard")

# ----------------------------
# USER INPUT
# ----------------------------
ticker = st.text_input("Enter Stock Ticker (e.g. RELIANCE.NS)", "RELIANCE.NS")

# ----------------------------
# LOAD DATA
# ----------------------------
@st.cache_data
def load_data(ticker):
    data = yf.download(ticker, period="5y")
    return data

data = load_data(ticker)

# ----------------------------
# HANDLE INVALID DATA
# ----------------------------
if data.empty:
    st.error("Invalid ticker or no data found")
    st.stop()

# ----------------------------
# RETURNS CALCULATION
# ----------------------------
data['return'] = data['Close'].pct_change()
data = data.dropna()

# ----------------------------
# SHOW DATA
# ----------------------------
st.subheader(f"Stock Data for {ticker}")
st.write(data.tail())

# ----------------------------
# RISK METRICS CALCULATION
# ----------------------------

# Volatility
daily_vol = data['return'].std()
annual_vol = daily_vol * np.sqrt(252)

# Sharpe Ratio
sharpe = (data['return'].mean() / data['return'].std()) * np.sqrt(252)

# VaR
var_95 = np.percentile(data['return'], 5)

# CVaR
cvar = data['return'][data['return'] <= var_95].mean()

# Max Drawdown
cum = (1 + data['return']).cumprod()
peak = cum.cummax()
drawdown = (cum - peak) / peak
max_dd = drawdown.min()

# ----------------------------
# MARKET DATA (NIFTY)
# ----------------------------
@st.cache_data
def get_nifty():
    nifty = yf.download("^NSEI", period="5y")
    nifty['return'] = nifty['Close'].pct_change()
    return nifty

nifty = get_nifty()

combined = pd.concat([data['return'], nifty['return']], axis=1).dropna()
combined.columns = ['stock', 'market']

# Beta Calculation
beta = combined.cov().iloc[0,1] / combined['market'].var()

# Confidence Interval
conf_int = daily_vol * 1.96

# ----------------------------
# RISK SCORE CALCULATION
# ----------------------------
score = (
(daily_vol * 100) * 0.3 +
abs(max_dd) * 0.3 +
abs(beta) * 0.2 +
(1 / (sharpe + 0.1)) * 0.2
)

score = min(max(score, 0), 10)

# ----------------------------
# DISPLAY METRICS
# ----------------------------
st.subheader("Key Risk Metrics")

col1,col2, col3 = st.columns(3)

col1.metric("Daily Volatility", f"{daily_vol:.4f}")
col2.metric("Annual Volatility", f"{annual_vol:.4f}")
col3.metric("Sharpe Ratio", f"{sharpe:.2f}")

col4,col5, col6 = st.columns(3)
col4.metric("VaR (95%)", f"{var_95:.4f}")
col5.metric("CVaR", f"{cvar:.4f}")
col6.metric("Max Drawdown", f"{max_dd:.4f}")

col7,col8 = st.columns(2)
col7.metric("Beta (Nifty)", f"{beta:.2f}")
col8.metric("Confidence Interval", f"±{conf_int:.4f}")

# ----------------------------
# RISK SCORE DISPLAY
# ----------------------------
st.subheader("Risk Score")

if score < 3:
    st.success(f"Low Risk: {score:.2f}")
elif score < 7:
    st.warning(f"Medium Risk: {score:.2f}")
else:
    st.error(f"High Risk: {score:.2f}")

# ----------------------------
# PRICE CHART
# ----------------------------
st.header("Price Trend")
st.line_chart(data['Close'])

# ----------------------------
# RETURN DISTRIBUTION
# ----------------------------
st.subheader("📊 Return Distribution")

fig, ax = plt.subplots()
ax.hist(data['return'], bins = 50, color='skyblue', edgecolor= 'black')
ax.set_title("Return Distribution")
ax.set_xlabel("Return")
ax.set_ylabel("Frequency")
st.pyplot(fig)

# ----------------------------
# INVESTMENT SIMULATION
# ----------------------------
st.subheader('Investment Simulation (₹1 Lakh)')

investment = 100000

potential_loss = investment * abs(var_95)
expected_return = investment * data['return'].mean()

st.write(f"Potential Loss (VaR 95%): ₹{potential_loss:.2f}")
st.write(f"Expected Daily Return: ₹{expected_return:.2f}")

# ----------------------------
# RAW DATA VIEW
# ----------------------------
with st.expander("View Raw Data"):
    st.write(data.tail())