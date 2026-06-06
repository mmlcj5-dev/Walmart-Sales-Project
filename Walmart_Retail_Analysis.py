# %% [markdown]
# # 1 — Title & Description (Markdown)
# # Walmart Retail Sales Analysis & Forecasting  
# ### Course-End Project — Retail Analysis with Walmart Data
# 
# This notebook performs:
# 
# - Basic statistics across 45 Walmart stores  
# - Holiday impact analysis  
# - Monthly & semester sales trends  
# - Forecasting model for Store 1 using Linear Regression  
# 
# Dataset fields:
# - Store  
# - Date  
# - Weekly_Sales  
# - Holiday_Flag  
# - Temperature  
# - Fuel_Price  
# - CPI  
# - Unemployment  
# 

# %%
#  2 — Imports & Data Load
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("Walmart_Store_sales.csv")
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df.sort_values(['Store', 'Date'], inplace=True)

df.head()


# %%
#  3 - Basic Statistics: Max Sales Store
store_sales = df.groupby('Store')['Weekly_Sales'].sum().sort_values(ascending=False)
store_sales


# %%
#  4 — Store with Max Standard Deviation & Coefficient of Variation
std_by_store = df.groupby('Store')['Weekly_Sales'].std()
mean_by_store = df.groupby('Store')['Weekly_Sales'].mean()

coef_var = (std_by_store / mean_by_store).rename('coef_var')

stats_store = pd.concat([mean_by_store, std_by_store, coef_var], axis=1)
stats_store.columns = ['mean_sales', 'std_sales', 'coef_var']

stats_store.sort_values('std_sales', ascending=False)


# %%
#  5 — Quarterly Growth Q2 → Q3 2012 
df['Year'] = df['Date'].dt.year
df['Quarter'] = df['Date'].dt.quarter

q2 = df[(df['Year'] == 2012) & (df['Quarter'] == 2)]
q3 = df[(df['Year'] == 2012) & (df['Quarter'] == 3)]

q2_sales = q2.groupby('Store')['Weekly_Sales'].sum()
q3_sales = q3.groupby('Store')['Weekly_Sales'].sum()

growth = ((q3_sales - q2_sales) / q2_sales).dropna().sort_values(ascending=False)
growth


# %%
#  6 — Holiday Impact Analysis
mean_non_holiday = df[df['Holiday_Flag'] == 0]['Weekly_Sales'].mean()

holiday_sales = df[df['Holiday_Flag'] == 1].groupby('Date')['Weekly_Sales'].sum()
higher_holiday_dates = holiday_sales[holiday_sales > mean_non_holiday]
higher_holiday_dates


# %%
#  7 — Monthly & Semester Sales
df['Month'] = df['Date'].dt.to_period('M')
df['Semester'] = np.where(df['Date'].dt.month <= 6, 'H1', 'H2')

monthly_sales = df.groupby('Month')['Weekly_Sales'].sum()
semester_sales = df.groupby(['Year', 'Semester'])['Weekly_Sales'].sum()

monthly_sales, semester_sales


# %%
#  8 — Monthly & Semester Plots

monthly_sales.plot(figsize=(12,4), title="Monthly Sales Trend")
plt.show()

semester_sales.unstack().plot(kind='bar', figsize=(10,4), title="Semester Sales by Year")
plt.show()


# %%
#  9 — Store 1: Prepare Data for Modeling

store1 = df[df['Store'] == 1].copy()
store1.sort_values('Date', inplace=True)

store1['Day_Index'] = (store1['Date'] - store1['Date'].min()).dt.days + 1

store1.head()


# %%
#  10 — Train/Test Split & Linear Regression

features = ['Day_Index', 'CPI', 'Unemployment', 'Fuel_Price', 'Holiday_Flag', 'Temperature']
X = store1[features]
y = store1['Weekly_Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

# Updated RMSE calculation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

rmse, r2


# %%
#  11 — Feature Impact (Coefficients)

coef_df = pd.DataFrame({
    'feature': features,
    'coef': lr.coef_
}).sort_values('coef', key=abs, ascending=False)

coef_df


# %%
#  12 — Compare Multiple Models

def run_model(feature_list):
    X = store1[feature_list]
    y = store1['Weekly_Sales']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    
    lr = LinearRegression().fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    
    # Updated RMSE calculation (no 'squared' argument)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    return {
        'features': feature_list,
        'rmse': rmse,
        'r2': r2_score(y_test, y_pred)
    }

models = []
models.append(run_model(['Day_Index']))
models.append(run_model(['Day_Index', 'CPI', 'Unemployment', 'Fuel_Price']))
models.append(run_model(['Day_Index', 'CPI', 'Unemployment', 'Fuel_Price', 'Holiday_Flag', 'Temperature']))

models


# %% [markdown]
# # Final Insights
# 
# - Store with maximum sales:  
# - Store with highest volatility (std dev):  
# - Holidays with higher-than-average sales:  
# - Monthly & semester trends show:  
# - Best model for Store 1 forecasting:  

# %%
stats_store.sort_values('coef_var', ascending=False).head(10)



