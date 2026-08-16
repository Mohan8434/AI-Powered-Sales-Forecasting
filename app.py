from pathlib import Path
import json
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="AI Sales Forecasting", page_icon="📈", layout="wide")
st.title("AI-Powered Sales Forecasting & Business Decision Support System")
st.caption("Portfolio ML project using Python, Scikit-learn and time-based retail sales features.")

data = pd.read_csv(BASE/"data"/"retail_sales.csv", parse_dates=["date"])
pred = pd.read_csv(BASE/"outputs"/"test_predictions.csv", parse_dates=["date"])
metrics = json.loads((BASE/"outputs"/"metrics.json").read_text())
best = metrics["Best Model"]
bm = metrics[best]

c1,c2,c3,c4 = st.columns(4)
c1.metric("Best Model", best)
c2.metric("MAE", bm["MAE"])
c3.metric("RMSE", bm["RMSE"])
c4.metric("R²", bm["R2"])

st.subheader("Historical Sales")
st.line_chart(data.set_index("date")["sales"])

st.subheader("Actual vs Predicted Sales")
chart = pred.rename(columns={"sales":"Actual Sales","predicted_sales":"Predicted Sales"}).set_index("date")
st.line_chart(chart[["Actual Sales","Predicted Sales"]])

st.subheader("Business Insights")
avg = data["sales"].mean()
promo = data.loc[data["promotion"]==1,"sales"].mean()
nonpromo = data.loc[data["promotion"]==0,"sales"].mean()
weekend = data.loc[data["is_weekend"]==1,"sales"].mean()
weekday = data.loc[data["is_weekend"]==0,"sales"].mean()
st.write(f"- Average daily sales: **{avg:,.2f}**")
st.write(f"- Promotion-day average: **{promo:,.2f}** vs non-promotion: **{nonpromo:,.2f}**")
st.write(f"- Weekend average: **{weekend:,.2f}** vs weekday: **{weekday:,.2f}**")
st.info("Dataset note: This repository uses synthetic retail data for learning and portfolio demonstration.")
