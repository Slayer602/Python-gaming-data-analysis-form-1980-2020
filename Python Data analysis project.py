import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression

df = pd.read_csv('vgchartz-2024.csv')

print("--- Dataset Head ---")
print(df.head())
print("\n--- Dataset Info ---")
print(df.info())
print("\n--- Summary Statistics ---")
print(df.describe())

df_clean = df.dropna(subset=['total_sales', 'release_date']).copy()
df_clean['release_date'] = pd.to_datetime(df_clean['release_date'])
df_clean['Year'] = df_clean['release_date'].dt.year
df_clean = df_clean[df_clean['Year'] <= 2024]

plt.figure(figsize=(10, 5))
yearly_sales = df_clean.groupby('Year')['total_sales'].sum()
plt.plot(yearly_sales.index, yearly_sales.values, marker='o', color='b')
plt.title('Total Video Game Sales Trend Over Years')
plt.xlabel('Year')
plt.ylabel('Total Sales (in Millions)')
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 5))
top_genres = df_clean.groupby('genre')['total_sales'].sum().sort_values(ascending=False).head(10)
sns.barplot(x=top_genres.values, y=top_genres.index, palette='viridis')
plt.title('Top 10 Genres by Total Sales')
plt.xlabel('Total Sales (Millions)')
plt.ylabel('Genre')
plt.show()

plt.figure(figsize=(10, 5))
top_platforms = df_clean.groupby('console')['total_sales'].sum().sort_values(ascending=False).head(10)
sns.barplot(x=top_platforms.values, y=top_platforms.index, palette='magma')
plt.title('Top 10 Platforms by Total Sales')
plt.xlabel('Total Sales (Millions)')
plt.ylabel('Platform')
plt.show()

plt.figure(figsize=(7, 7))
genre_share = df_clean.groupby('genre')['total_sales'].sum().sort_values(ascending=False).head(5)
plt.pie(genre_share, labels=genre_share.index, autopct='%1.1f%%', startangle=140)
plt.title('Market Share of Top 5 Genres')
plt.show()

plt.figure(figsize=(8, 6))
numeric_cols = ['total_sales', 'na_sales', 'jp_sales', 'pal_sales', 'critic_score']
sns.heatmap(df_clean[numeric_cols].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

action_sales = df_clean[df_clean['genre'] == 'Action']['total_sales']
sports_sales = df_clean[df_clean['genre'] == 'Sports']['total_sales']
t_stat, p_val = stats.ttest_ind(action_sales, sports_sales, nan_policy='omit')

print(f"\n--- Hypothesis Testing ---")
print(f"P-value: {p_val:.4f}")

if p_val < 0.05:
    print("Conclusion: Reject the Null Hypothesis. There is a significant difference in sales.")
else:
    print("Conclusion: Fail to reject Null Hypothesis. No significant difference found.")

reg_data = df_clean.groupby('Year')['total_sales'].sum().reset_index()
X = reg_data[['Year']]
y = reg_data['total_sales']

model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)

print(f"\n--- Linear Regression Results ---")
print(f"Slope (Coefficient): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")

plt.figure(figsize=(10, 5))
plt.scatter(X, y, color='blue', label='Actual Yearly Sales')
plt.plot(X, predictions, color='red', label='Regression Line')
plt.title('Simple Linear Regression: Year vs Total Sales')
plt.xlabel('Year')
plt.ylabel('Total Sales (Millions)')
plt.legend()
plt.show()
