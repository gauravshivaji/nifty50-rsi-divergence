
import streamlit as st
import yfinance as yf
import pandas as pd
from ta.momentum import RSIIndicator
import plotly.graph_objects as go
import numpy as np
from scipy.signal import argrelextrema

# ----- Nifty 50 Companies List -----
nifty_50_list = [
    {"name": "Reliance Industries", "ticker": "RELIANCE.NS"},
    {"name": "TCS", "ticker": "TCS.NS"},
    {"name": "HDFC Bank", "ticker": "HDFCBANK.NS"},
    {"name": "ICICI Bank", "ticker": "ICICIBANK.NS"},
    {"name": "Infosys", "ticker": "INFY.NS"},
    {"name": "Kotak Mahindra Bank", "ticker": "KOTAKBANK.NS"},
    {"name": "HDFC", "ticker": "HDFC.NS"},
    {"name": "ITC", "ticker": "ITC.NS"},
    {"name": "State Bank of India", "ticker": "SBIN.NS"},
    {"name": "Bharti Airtel", "ticker": "BHARTIARTL.NS"},
    {"name": "Asian Paints", "ticker": "ASIANPAINT.NS"},
    {"name": "Hindustan Unilever", "ticker": "HINDUNILVR.NS"},
    {"name": "Bajaj Finance", "ticker": "BAJFINANCE.NS"},
    {"name": "Axis Bank", "ticker": "AXISBANK.NS"},
    {"name": "L&T", "ticker": "LT.NS"},
    {"name": "Maruti Suzuki", "ticker": "MARUTI.NS"},
    {"name": "Nestle India", "ticker": "NESTLEIND.NS"},
    {"name": "Titan", "ticker": "TITAN.NS"},
    {"name": "UltraTech Cement", "ticker": "ULTRACEMCO.NS"},
    {"name": "Tech Mahindra", "ticker": "TECHM.NS"},
    {"name": "ONGC", "ticker": "ONGC.NS"},
    {"name": "Power Grid", "ticker": "POWERGRID.NS"},
    {"name": "Bharat Petroleum", "ticker": "BPCL.NS"},
    {"name": "Wipro", "ticker": "WIPRO.NS"},
    {"name": "Dr Reddy's Laboratories", "ticker": "DRREDDY.NS"},
    {"name": "JSW Steel", "ticker": "JSWSTEEL.NS"},
    {"name": "HCL Tech", "ticker": "HCLTECH.NS"},
    {"name": "Tata Steel", "ticker": "TATASTEEL.NS"},
    {"name": "Coal India", "ticker": "COALINDIA.NS"},
    {"name": "IndusInd Bank", "ticker": "INDUSINDBK.NS"},
    {"name": "SBI Life", "ticker": "SBILIFE.NS"},
    {"name": "Bajaj Auto", "ticker": "BAJAJ-AUTO.NS"},
    {"name": "Grasim", "ticker": "GRASIM.NS"},
    {"name": "Divi's Lab", "ticker": "DIVISLAB.NS"},
    {"name": "BPCL", "ticker": "BPCL.NS"},
    {"name": "IOC", "ticker": "IOC.NS"},
    {"name": "Adani Ports", "ticker": "ADANIPORTS.NS"},
    {"name": "Cipla", "ticker": "CIPLA.NS"},
    {"name": "Eicher Motors", "ticker": "EICHERMOT.NS"},
    {"name": "Tata Motors", "ticker": "TATAMOTORS.NS"},
    {"name": "Britannia", "ticker": "BRITANNIA.NS"},
    {"name": "M&M", "ticker": "M&M.NS"},
    {"name": "Shree Cement", "ticker": "SHREECEM.NS"},
    {"name": "UPL", "ticker": "UPL.NS"},
    {"name": "HDFC Life", "ticker": "HDFCLIFE.NS"},
    {"name": "Zee Entertainment", "ticker": "ZEEL.NS"},
    {"name": "Hindalco", "ticker": "HINDALCO.NS"},
    {"name": "IndiGo", "ticker": "INDIGO.NS"},
    {"name": "GAIL", "ticker": "GAIL.NS"},
]

company_names = [item['name'] for item in nifty_50_list]
selected_company = st.selectbox("Select Nifty 50 Company:", company_names, index=1)
selected_ticker = next(item['ticker'] for item in nifty_50_list if item['name'] == selected_company)
period = st.selectbox("Select period:", ["1y", "2y", "5y"], index=0)

def classify_support_levels(levels, strong_tol=0.015, strong_touches=3, med_tol=0.025, med_touches=2):
    strong, medium = [], []
    for lvl in levels:
        count_strong = np.sum(np.abs(levels - lvl) / lvl < strong_tol)
        count_medium = np.sum(np.abs(levels - lvl) / lvl < med_tol)
        if count_strong >= strong_touches:
            strong.append(lvl)
        elif count_medium >= med_touches:
            medium.append(lvl)
    return np.round(list(set(strong)), 2), np.round(list(set(medium)), 2)

# ---- Nifty 50 Index Check ----
nifty_index = "^NSEI"
try:
    # Get Nifty data for last 2 months
    index_hist = yf.download(nifty_index, period="2mo", interval="1d")
    index_hist = index_hist[['Close']].dropna()
    if len(index_hist) > 0:
        price_now = float(index_hist['Close'][-1])
        price_2mo_ago = float(index_hist['Close'][0])
        percent_fall = 100 * (price_2mo_ago - price_now) / price_2mo_ago
        nifty_fall_too_much = percent_fall > 5
    else:
        nifty_fall_too_much = False
except Exception:
    nifty_fall_too_much = False

try:
    # Download and process selected stock
    daily = yf.download(selected_ticker, period=period, interval="1d")
    daily = daily[['Close']].dropna()
    daily['Daily_RSI_14'] = RSIIndicator(close=daily['Close'].squeeze()).rsi()

    weekly = yf.download(selected_ticker, period=period, interval="1wk")
    weekly = weekly[['Close']].dropna()
    weekly['Weekly_RSI_14'] = RSIIndicator(close=weekly['Close'].squeeze()).rsi()
    weekly_rsi = weekly[['Weekly_RSI_14']]

    weekly_rsi_daily_index = weekly_rsi.reindex(daily.index, method='ffill')
    combined = pd.concat([daily[['Close', 'Daily_RSI_14']], weekly_rsi_daily_index], axis=1)
    combined = combined.dropna().reset_index()
    combined.columns = ['Date', 'Closing_Price', 'Daily_RSI', 'Weekly_RSI']
    combined = combined[['Date', 'Daily_RSI', 'Weekly_RSI', 'Closing_Price']]

    # Detect divergence as before
    order = 3
    lows_price = argrelextrema(combined['Closing_Price'].values, np.less, order=order)[0]
    highs_price = argrelextrema(combined['Closing_Price'].values, np.greater, order=order)[0]
    lows_rsi = argrelextrema(combined['Daily_RSI'].values, np.less, order=order)[0]
    highs_rsi = argrelextrema(combined['Daily_RSI'].values, np.greater, order=order)[0]

    divergence_signals = np.zeros(len(combined))
    for i in range(1, len(lows_price)):
        price_low_prev, price_low = lows_price[i-1], lows_price[i]
        rsi_low_prev = lows_rsi[np.argmin(np.abs(lows_rsi - price_low_prev))]
        rsi_low = lows_rsi[np.argmin(np.abs(lows_rsi - price_low))]
        if (combined['Closing_Price'][price_low] < combined['Closing_Price'][price_low_prev]) and \
           (combined['Daily_RSI'][rsi_low] > combined['Daily_RSI'][rsi_low_prev]):
            divergence_signals[price_low] = 1
    for i in range(1, len(highs_price)):
        price_high_prev, price_high = highs_price[i-1], highs_price[i]
        rsi_high_prev = highs_rsi[np.argmin(np.abs(highs_rsi - price_high_prev))]
        rsi_high = highs_rsi[np.argmin(np.abs(highs_rsi - price_high))]
        if (combined['Closing_Price'][price_high] > combined['Closing_Price'][price_high_prev]) and \
           (combined['Daily_RSI'][rsi_high] < combined['Daily_RSI'][rsi_high_prev]):
            divergence_signals[price_high] = -1

    combined['RSI_Divergence'] = divergence_signals

    swing_lows = combined.iloc[lows_price]['Closing_Price'].values
    swing_highs = combined.iloc[highs_price]['Closing_Price'].values
    strong_supports, medium_supports = classify_support_levels(swing_lows)
    strong_resists, medium_resists = classify_support_levels(swing_highs)

    combined['Buy_Signal'] = 0
    combined['Sell_Signal'] = 0
    combined['Justification'] = ""

    # Suppress buy signals if Nifty has fallen too much
    allow_buys = not nifty_fall_too_much

    # Bullish divergence buy logic
    bullish = combined[combined['RSI_Divergence'] == 1]
    if allow_buys:
        for idx in bullish.index:
            price = bullish.loc[idx, 'Closing_Price']
            rsi = bullish.loc[idx, 'Daily_RSI']
            near_strong = any(abs(price - s) / s < 0.015 for s in strong_supports)
            near_medium = any(abs(price - m) / m < 0.025 for m in medium_supports)
            criteria = []
            if rsi < 35:
                criteria.append("RSI<35")
            if near_strong:
                criteria.append("Strong Support")
            elif near_medium:
                criteria.append("Medium Support")
            criteria.append("Bullish Divergence")
            if len(criteria) >= 2:
                combined.at[idx, 'Buy_Signal'] = 1
                combined.at[idx, 'Justification'] = " | ".join(criteria)

    # Non-divergence buy: RSI below 35 at support, BUY only when RSI recovers to >= 35, no bullish divergence
    if allow_buys:
        rsi_low_below_35 = False
        for i in range(1, len(combined)):
            prev_rsi = combined.loc[i-1, 'Daily_RSI']
            curr_rsi = combined.loc[i, 'Daily_RSI']
            prev_price = combined.loc[i-1, 'Closing_Price']

            near_strong = any(abs(prev_price - s) / s < 0.015 for s in strong_supports)
            near_medium = any(abs(prev_price - m) / m < 0.025 for m in medium_supports)

            if (prev_rsi < 35) and (near_strong or near_medium) and (combined.loc[i, 'RSI_Divergence'] != 1):
                rsi_low_below_35 = True

            if rsi_low_below_35 and (curr_rsi >= 35) and (combined.loc[i, 'RSI_Divergence'] != 1) and (near_strong or near_medium):
                combined.at[i, 'Buy_Signal'] = 1
                justs = []
                justs.append('RSI recovery to ≥35 after being oversold')
                if near_strong:
                    justs.append('Strong Support')
                elif near_medium:
                    justs.append('Medium Support')
                combined.at[i, 'Justification'] = ' | '.join(justs)
                rsi_low_below_35 = False
            elif not (near_strong or near_medium):
                rsi_low_below_35 = False

    # Bearish divergence sell logic (always allowed)
    bearish = combined[combined['RSI_Divergence'] == -1]
    for idx in bearish.index:
        price = bearish.loc[idx, 'Closing_Price']
        rsi = bearish.loc[idx, 'Daily_RSI']
        near_strong = any(abs(price - s) / s < 0.015 for s in strong_resists)
        near_medium = any(abs(price - m) / m < 0.025 for m in medium_resists)
        criteria = []
        if rsi > 65:
            criteria.append("RSI>65")
        if near_strong:
            criteria.append("Strong Resistance")
        elif near_medium:
            criteria.append("Medium Resistance")
        criteria.append("Bearish Divergence")
        if len(criteria) >= 2:
            combined.at[idx, 'Sell_Signal'] = 1
            combined.at[idx, 'Justification'] = " | ".join(criteria)

    # Non-divergence sell signal: RSI > 75 at resistance (always allowed)
    for idx, row in combined.iterrows():
        price = row['Closing_Price']
        rsi = row['Daily_RSI']
        near_strong = any(abs(price - s) / s < 0.015 for s in strong_resists)
        near_medium = any(abs(price - m) / m < 0.025 for m in medium_resists)
        if (row['RSI_Divergence'] != -1) and rsi > 75 and (near_strong or near_medium):
            criteria = []
            if rsi > 75:
                criteria.append("RSI>75")
            if near_strong:
                criteria.append("Strong Resistance")
            elif near_medium:
                criteria.append("Medium Resistance")
            combined.at[idx, 'Sell_Signal'] = 1
            combined.at[idx, 'Justification'] = " | ".join(criteria)

    if nifty_fall_too_much:
        st.warning("Nifty 50 has fallen more than 10% in the last 2 months. BUY signals are suspended for all stocks.")

    # --- Dashboard Table ---
    st.subheader(f"RSI, Divergence & Signals for {selected_company}")
    st.dataframe(combined.tail(30)[["Date", "Closing_Price", "Daily_RSI", "Justification"]], use_container_width=True)

    # --- Chart ---
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=combined['Date'], y=combined['Closing_Price'],
        mode='lines', name='Close Price', line=dict(color='blue'),
        hovertemplate="Date: %{x}<br>Close: %{y}<br>RSI: %{customdata[0]}",
        customdata=combined[['Daily_RSI']]
    ))
    fig.add_trace(go.Scatter(
        x=combined['Date'], y=combined['Daily_RSI'],
        name='Daily RSI', line=dict(color='green'), yaxis='y2', hoverinfo='skip'
    ))

    buy_signals = combined[combined['Buy_Signal'] == 1]
    sell_signals = combined[combined['Sell_Signal'] == 1]
    if not buy_signals.empty:
        fig.add_trace(go.Scatter(
            x=buy_signals['Date'], y=buy_signals['Closing_Price'],
            mode='markers', marker_symbol='star', marker_color='orange',
            marker_size=18, name='Buy Signal'
        ))
    if not sell_signals.empty:
        fig.add_trace(go.Scatter(
            x=sell_signals['Date'], y=sell_signals['Closing_Price'],
            mode='markers', marker_symbol='star', marker_color='red',
            marker_size=18, name='Sell Signal'
        ))

    for s in strong_supports:
        fig.add_hline(y=s, line=dict(color='green', dash='dot'), layer='below', opacity=0.5)
    for m in medium_supports:
        fig.add_hline(y=m, line=dict(color='goldenrod', dash='dot'), layer='below', opacity=0.2)
    for s in strong_resists:
        fig.add_hline(y=s, line=dict(color='red', dash='dot'), layer='below', opacity=0.5)
    for m in medium_resists:
        fig.add_hline(y=m, line=dict(color='orangered', dash='dot'), layer='below', opacity=0.2)

    fig.add_hline(y=70, line=dict(color='red', dash='dash'), yref='y2')
    fig.add_hline(y=30, line=dict(color='red', dash='dash'), yref='y2')

    fig.update_layout(
        title=f"Closing Price & RSI for {selected_company}",
        xaxis=dict(title='Date'),
        yaxis=dict(title='Close Price', color='blue'),
        yaxis2=dict(title='RSI', overlaying='y', side='right'),
        legend=dict(x=0, y=1),
        hovermode='x unified',
        height=600
    )
    st.plotly_chart(fig, use_container_width=True)

except Exception as e:
    st.error(f"❌ Error fetching or processing data:\n{e}")
