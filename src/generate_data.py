from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "data" / "retail_sales.csv"

def main():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=730, freq="D")
    n = len(dates)
    df = pd.DataFrame({"date": dates})
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["promotion"] = rng.binomial(1, 0.18, n)
    df["holiday"] = 0
    holiday_dates = pd.to_datetime([
        "2024-01-26","2024-03-25","2024-08-15","2024-10-31",
        "2024-11-01","2024-12-25","2025-01-26","2025-03-14",
        "2025-08-15","2025-10-20","2025-10-21","2025-12-25"
    ])
    df.loc[df["date"].isin(holiday_dates), "holiday"] = 1
    trend = np.linspace(0, 180, n)
    weekly = 55*np.sin(2*np.pi*np.arange(n)/7)
    yearly = 85*np.sin(2*np.pi*np.arange(n)/365.25)
    sales = 850 + trend + weekly + yearly + 140*df["promotion"].to_numpy() + 220*df["holiday"].to_numpy() + 65*df["is_weekend"].to_numpy() + rng.normal(0,38,n)
    df["sales"] = np.maximum(250, sales).round(2)
    df.to_csv(OUT, index=False)
    print(f"Saved dataset to {OUT}")

if __name__ == "__main__":
    main()
