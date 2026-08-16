# AI-Powered Sales Forecasting & Business Decision Support System

A GitHub-ready Machine Learning project that predicts daily retail sales using historical trends, lag features, rolling averages, promotions, weekends and holiday indicators.

> **Dataset note:** This repository uses a synthetic retail dataset created for learning and portfolio demonstration.

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Linear Regression, Random Forest, Matplotlib, Streamlit

## Objective
Predict future retail sales and convert model output into business-facing insights for inventory, promotion and planning decisions.

## What the Project Does
- Generates two years of realistic synthetic daily sales data
- Creates lag features: 1, 7, 14 and 28 days
- Creates 7-day and 28-day rolling averages
- Uses promotion, holiday, weekend and trend indicators
- Uses a chronological 80/20 train-test split
- Compares Linear Regression and Random Forest
- Evaluates MAE, RMSE and R²
- Saves predictions, model artifacts and visualizations
- Includes an interactive Streamlit dashboard

## Model Results
**Best Model: Linear Regression**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 43.33 | 54.48 | 0.6165 |
| Random Forest | 48.19 | 60.83 | 0.5221 |

## Run Locally
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
streamlit run app.py
```

## Project Structure
```text
AI_Powered_Sales_Forecasting/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   └── retail_sales.csv
├── models/
│   ├── sales_forecasting_model.pkl
│   └── feature_columns.pkl
├── outputs/
│   ├── metrics.json
│   ├── test_predictions.csv
│   ├── forecast_plot.png
│   └── feature_importance.csv
└── src/
    ├── generate_data.py
    └── train.py
```

## Resume Description
**AI-Powered Sales Forecasting & Business Decision Support System**  
*Python | Pandas | NumPy | Scikit-learn | Random Forest | Linear Regression | Streamlit*

- Built a machine-learning sales forecasting pipeline using lag features, rolling averages and business event indicators.
- Compared Linear Regression and Random Forest using MAE, RMSE and R² with a chronological test split.
- Developed an interactive Streamlit dashboard to visualize predictions and business insights.

## Author
Mohan Kumar
