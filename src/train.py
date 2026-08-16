from pathlib import Path
import json, math, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parents[1]
DATA_PATH = BASE/"data"/"retail_sales.csv"
OUT = BASE/"outputs"
MODELS = BASE/"models"

def build_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    for lag in [1,7,14,28]:
        df[f"lag_{lag}"] = df["sales"].shift(lag)
    df["rolling_mean_7"] = df["sales"].shift(1).rolling(7).mean()
    df["rolling_mean_28"] = df["sales"].shift(1).rolling(28).mean()
    df["trend_index"] = np.arange(len(df))
    return df.dropna().reset_index(drop=True)

def score(model,X,y):
    p = model.predict(X)
    return {
        "MAE": round(mean_absolute_error(y,p),2),
        "RMSE": round(math.sqrt(mean_squared_error(y,p)),2),
        "R2": round(r2_score(y,p),4)
    }, p

def main():
    df = pd.read_csv(DATA_PATH)
    data = build_features(df)
    features = ["day_of_week","month","is_weekend","promotion","holiday","lag_1","lag_7","lag_14","lag_28","rolling_mean_7","rolling_mean_28","trend_index"]
    split = int(len(data)*0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    Xtr,ytr = train[features],train["sales"]
    Xte,yte = test[features],test["sales"]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=250,max_depth=12,min_samples_leaf=2,random_state=42,n_jobs=-1)
    }
    results, preds = {}, {}
    for name, model in models.items():
        model.fit(Xtr,ytr)
        results[name], preds[name] = score(model,Xte,yte)

    best_name = min(results,key=lambda k:results[k]["MAE"])
    best_model = models[best_name]
    best_pred = preds[best_name]
    results["Best Model"] = best_name

    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    (OUT/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    joblib.dump(best_model, MODELS/"sales_forecasting_model.pkl")
    joblib.dump(features, MODELS/"feature_columns.pkl")

    pred = test[["date","sales"]].copy()
    pred["predicted_sales"] = np.round(best_pred,2)
    pred.to_csv(OUT/"test_predictions.csv",index=False)

    plt.figure(figsize=(10,5))
    plt.plot(pred["date"],pred["sales"],label="Actual Sales")
    plt.plot(pred["date"],pred["predicted_sales"],label=f"Predicted ({best_name})")
    plt.title("Actual vs Predicted Daily Sales")
    plt.xlabel("Date"); plt.ylabel("Sales"); plt.xticks(rotation=30); plt.legend(); plt.tight_layout()
    plt.savefig(OUT/"forecast_plot.png",dpi=150)

    print(json.dumps(results,indent=2))

if __name__ == "__main__":
    main()
