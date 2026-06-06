# Walmart Store Sales Forecasting

Retail demand forecasting project using historical sales data from 45 Walmart stores across the United States. The goal is to accurately predict weekly sales demand by modeling the effects of economic conditions, promotional markdowns, and major holiday events.

---

## Problem Statement

Walmart faces inventory challenges due to unforeseen demand fluctuations — leading to stockouts and lost revenue. This project applies machine learning and statistical analysis to historical weekly sales data to improve demand forecasting accuracy, with particular focus on holiday-week effects where sales volatility is highest.

---

## Dataset

**Source:** Walmart Store Sales dataset (`Walmart_Store_sales.csv`)  
**Coverage:** February 5, 2010 — November 1, 2012 | 45 stores

| Field | Description |
|---|---|
| `Store` | Store number (1–45) |
| `Date` | Week of sales |
| `Weekly_Sales` | Sales for the given store that week |
| `Holiday_Flag` | 1 = Holiday week, 0 = Non-holiday week |
| `Temperature` | Temperature on the day of sale |
| `Fuel_Price` | Cost of fuel in the region |
| `CPI` | Prevailing Consumer Price Index |
| `Unemployment` | Prevailing unemployment rate |

**Holiday Events Modeled:**

| Holiday | Dates |
|---|---|
| Super Bowl | Feb 12 2010, Feb 11 2011, Feb 10 2012, Feb 8 2013 |
| Labour Day | Sep 10 2010, Sep 9 2011, Sep 7 2012, Sep 6 2013 |
| Thanksgiving | Nov 26 2010, Nov 25 2011, Nov 23 2012, Nov 29 2013 |
| Christmas | Dec 31 2010, Dec 30 2011, Dec 28 2012, Dec 27 2013 |

> Holiday weeks are weighted **5× higher** in model evaluation than non-holiday weeks.

---

## Analysis

### Exploratory & Statistical Analysis
- Identified the store with maximum total sales
- Measured sales volatility by store (standard deviation + coefficient of variation)
- Calculated quarterly growth rates — focused on Q3 2012
- Identified holidays with above-average sales impact vs. non-holiday baseline
- Monthly and semester-level sales trend views with business insights

### Predictive Modeling — Store 1 Demand Forecast
Built and compared multiple regression models to forecast weekly sales:

- **Linear Regression** — baseline model using restructured date variable (day index starting from Feb 5, 2010), CPI, unemployment, and fuel price as predictors
- **Additional models** evaluated and compared by accuracy (RMSE / R²)

Feature engineering steps:
- Converted dates to numeric day-index variable
- Tested hypothesis: do CPI, unemployment, and fuel price significantly impact sales?
- Selected best-performing model based on evaluation metrics

---

## Project Structure

```
walmart-sales-project/
│
├── data/
│   └── Walmart_Store_sales.csv
│
├── notebooks/
│   └── walmart_sales_analysis.ipynb
│
├── outputs/
│   └── (charts, model results)
│
└── README.md
```

---

## Technologies Used

- **Python** — pandas, NumPy, matplotlib, seaborn, scikit-learn
- **Jupyter Notebook** — analysis and modeling environment
- **scikit-learn** — Linear Regression and model evaluation

---

## Key Findings

> *(To be updated after analysis is complete)*

- Store with highest total sales: TBD
- Store with highest sales volatility: TBD
- Holidays with positive sales impact vs. non-holiday mean: TBD
- Best performing forecast model: TBD
- Impact of CPI / unemployment / fuel price on sales: TBD

---

## Author

**Mark** | MS AI Applied Data Science with Python  
[GitHub](https://github.com/mmlcj5-dev)
