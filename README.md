# superstore
A local superstore sales project
# \#### Superstore sales Project in python 

\#### import libraries ist 



import pandas as pd

import numpy as np

import matplotlib.pyplot as plt

import seaborn as sns

import plotly.express as px



\#### load the file, make sure your csv file is in same folder

\#### General code

df = pd.read\_csv("C:/Users/AL-MAKKAH/Desktop/superstore data.csv", encoding='ISO-8859-1')  # If utf-8 gives an error

df.head()



\#### My code, make sure you save your data into csv UTF 



>>> df=pd.read_csv("C:/Users/AL-MAKKAH/Desktop/superstore data.csv", encoding='ISO-8859-1')

>>> df.head()

&nbsp;  ï»¿row\_id        order\_id  order\_date   ship\_date  ...     sales quantity discount    profit

0          1  CA-2016-152156   11/8/2016  11/11/2016  ...  261.9600        2     0.00   41.9136

1          2  CA-2016-152156   11/8/2016  11/11/2016  ...  731.9400        3     0.00  219.5820

2          3  CA-2016-138688   6/12/2016   6/16/2016  ...   14.6200        2     0.00    6.8714

3          4  US-2015-108966  10/11/2015  10/18/2015  ...  957.5775        5     0.45 -383.0310

4          5  US-2015-108966  10/11/2015  10/18/2015  ...   22.3680        2     0.20    2.5164





\######### for data information 

df.info()

EDA analysis

# First few rows
print(df.head())

# Basic shape
print("Rows:", df.shape[0], "| Columns:", df.shape[1])

# Data types & non-null info
print(df.info())

# Basic statistics
print(df.describe())

Select the required columns
selected_columns = ['sales', 'discount', 'profit']

# Get stats for numeric columns only (Sales, Discount, Profit)
numeric_cols = df[['sales', 'discount', 'profit']]
stats = numeric_cols.describe().T
stats['median'] = numeric_cols.median()
print(stats[['mean', 'median', 'min', 'max', 'std']])

# missing values

print(df.isnull().sum())

# Optional: Visualize missing values

sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values Heatmap")
plt.show()

5. Duplicate Rows

print("Duplicates:", df.duplicated().sum())

# Remove duplicates if needed

df.drop_duplicates(inplace=True)


6. (Import) Unique Values per Column

for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")

✅ Why Finding Unique Values Is Important
1. Understand Data Type and Feature Nature
It tells you if a column is categorical, numerical, or possibly an ID.

Few unique values → likely categorical (e.g., ship_mode)

Many unique values → likely continuous (e.g., sales, profit)

One unique value → useless (e.g., country in your case)

2. Identify Redundant or Useless Columns
Columns with only one unique value carry no information and can be dropped.

e.g., country with 1 unique value doesn’t help distinguish records.

3. Detect Identifier Columns
Columns with nearly as many unique values as rows are likely IDs (e.g., order_id, product_id, row_id).

Not useful for modeling directly.

Can be used for grouping or joining.

4. Plan for Encoding
Helps you decide whether to apply label encoding or one-hot encoding:

Few unique categories → One-hot encoding (e.g., region, segment)

Many → Consider grouping or using embeddings

5. Detect High Cardinality Columns
Columns like product_name with hundreds/thousands of unique values can:

Slow down models

Overfit

Require grouping (e.g., by category)

6. Plan Visualizations
You wouldn’t use a bar plot for 1000+ unique values, but it makes sense for columns with <20.

📊 Example Impact:
Column	Unique Values	Action
segment	3	One-hot encode, good for modeling
profit	7287	Numerical, use for regression
country	1	Drop — not useful
product_name	1850	Too many — consider grouping or dropping

💡 Summary
Finding unique values helps you clean, understand, and prepare your dataset effectively. It’s a quick way to:

Spot irrelevant or problematic columns

Choose the right encoding or modeling strategy

Avoid overfitting or processing inefficiency

7. Univariate Analysis

Categorical

sns.countplot(data=df, x='category')
plt.title("Category Count")
plt.xticks(rotation=10)
plt.show()

Numerical

sns.histplot(df['sales'], bins=30, kde=True)
plt.title("Sales Distribution")
plt.show()

8. Bivariate Analysis

Sales vs Profit 

sns.scatterplot(data=df, x='sales', y='profit', hue='category')
plt.title("Sales vs Profit by Category")
plt.show()
 
Explanations:
How to Interpret It as a Business Analyst
1. Positive Correlation Zone (Upper Right Quadrant)
High sales and high profit points.

These are your star products or categories.

Typically, Technology often falls here — high demand, high margin.

✅ Action: Invest more, expand offerings, promote.

2. High Sales but Low or Negative Profit (Lower Right Quadrant)
These products are selling well but not profitable.

Common in Furniture (due to heavy shipping cost or discounting).

⚠️ Action:

Review pricing, shipping costs, and discounts.

Are we over-discounting?

Negotiate with suppliers or consider discontinuing low-margin items.

3. Low Sales but High Profit (Upper Left Quadrant)
These are high-margin but low-volume products.

Could be premium or niche items.

🧠 Action:

Increase awareness or target marketing to boost sales.

Explore why they’re not selling more.

4. Low Sales and Low Profit (Bottom Left Quadrant)
These are your underperformers — rarely sold and low profit.

❌ Action:

Consider phasing out these items.

Free up inventory and marketing focus.

🧠 Example Summary for Report or Interview
"The scatter plot comparing sales to profit across categories shows that Technology products tend to be both high in sales and profitability, making them key revenue drivers. In contrast, some Furniture items show strong sales but negative profit, likely due to discounting or high logistics costs. These insights suggest we should reassess pricing strategies and potentially rebalance our product portfolio."



#### Boxplot by Category

sns.boxplot(data=df, x='category', y='profit')
plt.title("Profit Distribution by Category")
plt.show()

######### 9. Correlation Matrix

#all numerical columns

corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# Select only the relevant columns
corr_cols = ['sales', 'profit', 'discount']
corr = df[corr_cols].corr()

# Plot the heatmap

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix: Sales, Profit, Discount")
plt.show()

10. Group Summary (Pivot Table Style)

category_summary = df.groupby('category').agg({
    'sales': 'sum',
    'profit': 'sum',
    'quantity': 'sum'
}).reset_index()

print(category_summary)

11. Time Series Trend (if date column exists)

df['order_date'] = pd.to_datetime(df['order_date'])
df['month'] = df['order_date'].dt.to_period('M')

monthly_sales = df.groupby('month')['sales'].sum()

monthly_sales.plot(kind='line', figsize=(10, 4), marker='o', title='Monthly Sales Trend')
plt.ylabel("Sales")
plt.xlabel("Month")
plt.show()


PROJECT:

 1. Distribution of Sales, Discount, and Profit
(Helps identify skewness, outliers, and overall spread)

import matplotlib.pyplot as plt
import seaborn as sns

# Set plot style
sns.set(style="darkgrid")

# Plot distributions
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(df['sales'], kde=True, ax=axs[0], color='orange')
axs[0].set_title('Sales Distribution')


sns.histplot(df['discount'], kde=True, ax=axs[1], color='salmon')
axs[1].set_title('Discount Distribution')

sns.histplot(df['profit'], kde=True, ax=axs[2], color='lightgreen')
axs[2].set_title('Profit Distribution')

plt.tight_layout()
plt.show()
✅ 2. Boxplots for Outliers in Sales, Discount, Profit
python
Copy
Edit
plt.figure(figsize=(12, 5))
sns.boxplot(data=df[['sales', 'discount', 'profit']])
plt.title("Boxplot of Sales, Discount, and Profit")
plt.show()
✅ 3. Average Sales and Profit per Country (Bar Plot)
python
Copy
Edit
# Group by country
country_avg = df.groupby('Country')[['Sales', 'Profit']].mean().sort_values('Sales', ascending=False)

# Plot
country_avg.plot(kind='bar', figsize=(12,6), color=['orange', 'green'])
plt.title("Average Sales and Profit per Country")
plt.ylabel("Amount")
plt.xlabel("Country")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
✅ 4. Heatmap of Correlation Between Sales, Discount, and Profit
python
Copy
Edit
plt.figure(figsize=(6,4))
sns.heatmap(df[['Sales', 'Discount', 'Profit']].corr(), annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()




\########3 for changing date in to date time format, covert date column 



df\['order\_date'] = pd.to\_datetime(df\['order\_date'])

df\['ship\_date'] = pd.to\_datetime(df\['ship\_date'])



\######### create new columns



df\['Year'] = df\['order\_date'].dt.year

df\['Month'] = df\['order\_date'].dt.month



\######### its important to covert the date into datetime format and not into string 

1\. how to check the date is in real datetime format 

df\['Order Date'].dtype



If it returns object or string → it’s not a real date



If it returns datetime64\[ns] → it’s a real date/time object



\##### Now my data is ready , clear for analysis 

\### 



General Overview





\# Basic stats

print("Total Sales:", df\['sales'].sum())

print("Total Profit:", df\['profit'].sum())

print("Average Discount:", df\['discount'].mean())





results



print("Total Sales:", df\['sales'].sum())

Total Sales: 2297200.8603000003

@@@@ Total Sales: The dataset records a cumulative sales amount of $2,297,200.86, which is two million, two hundred ninety-seven thousand, two hundred dollars and eighty-six cents.



in other words 

&nbsp;    "Approximately 2.3 million dollars in total sales."



✅ "Over 2.29 million dollars in total sales."



✅ "Nearly 2.3 million dollars in total sales."



>>> print("Total Profit:", df\['profit'].sum())

Total Profit: 286397.0217



$286,397.02 →

Two hundred eighty-six thousand, three hundred ninety-seven dollars and two cents



✅ "Over a quarter million dollars in profit"

(since $286,397 is more than $250,000)



✅ "Approximately 286 thousand dollars in profit"



✅ "Just under 300 thousand dollars in profit"







>>> print("Average Discount:", df\['discount'].mean())



Average Discount: 0.15620272163297977



So, the average discount offered in your dataset is approximately:



📉 15.6%

%%%%%%%%%%%%%% Analytical Insights %%%%%%%%





Total Sales: $2,297,200.86



Total Profit: $286,397.02



Average Discount: Suppose it's df\['discount'].mean() = 0.15 (i.e., 15%)



The Superstore dataset reveals a total sales volume of approximately $2.3 million and a cumulative profit of $286K, resulting in an average profit margin of around 12.5%. The average discount applied across transactions is 15%, indicating that while discount strategies are being used to drive sales, they may be moderately impacting profitability. Further analysis is recommended to determine the optimal discount rate that balances both volume growth and margin preservation.





The total profit made is about $286,000, which means the company keeps around 12.5% of the total sales as profit. In other words, for every $100 the company earns from sales, it makes about $12.50 in profit after all costs.



The total profit made is approximately $286,000, indicating that the company retains about 12.5% of its total sales as profit. This means that for every $100 earned in sales, the business makes roughly $12.50 in profit after expenses.



#### @%%%%%%%%%%%55Profit Margin Calculation:

profit\_margin = df\['profit'].sum() / df\['sales'].sum()

0.1246 or 12.46%



ou're calculating the overall profit margin for your dataset.



Breakdown:

df\['profit'].sum() → Total profit from all sales



df\['sales'].sum() → Total sales revenue



Dividing the two gives you the profit margin:



Profit Margin

=

Total Profit

Total Sales

Profit Margin= 

Total Sales/Total Profit

The company earns a 12.46% profit on every unit of sales (on average)



​ Why It’s Useful:

Shows how efficient the business is at making money



A higher profit margin = better profitability



Helps compare profitability across time, categories, regions, etc.

%%%%%%%%%%%%%%%%555 final thoughts %%%%%%%%%%555



The Superstore data shows total sales of $2,297,200.86 and a total profit of $286,397.02, with an average discount of 15% applied across transactions. This means the company earns approximately 12.46% profit on each dollar of sales, after considering costs and discounts. While discounts may be helping to increase sales volume, they also impact profit margins. Therefore, it’s important for the business to analyze which products or segments respond best to discounts and where profitability can be improved without hurting sales.

&nbsp;



OR



The Superstore made around $2.3 million in sales and earned about $286,000 in profit. On average, the store gave a 15% discount on its products. This means for every $100 in sales, the store kept around $12 to $13 as profit after all expenses. While discounts helped attract more customers, they also reduced how much profit the store made. Finding the right balance between offering discounts and keeping profits high is important for better business growth.







#### \# Correlation heatmap



plt.figure(figsize=(6, 4))

sns.heatmap(df\[\['sales', 'quantity', 'discount', 'profit']].corr(), annot=True, cmap="Blues")

plt.title("Correlation Heatmap")

plt.show()

&nbsp;Correlation Heatmap Insights

Sales and Profit (Correlation: 0.48)



There is a moderate positive correlation between sales and profit.



This indicates that, generally, higher sales lead to higher profits — but not always. This could be due to factors like heavy discounts or high-cost items with low profit margins.



Sales and Quantity (Correlation: 0.20)



A weak positive correlation suggests that higher quantity sold may contribute slightly to increased sales.



However, the weak relationship implies that large quantities don’t always result in significantly higher revenue. Some products may be low-priced or heavily discounted.



Discount and Profit (Correlation: -0.22)



There is a weak negative correlation between discount and profit.



This shows that as discounts increase, profit tends to decrease — which is expected since giving discounts reduces the profit margin.



Discount and Sales (Correlation: -0.028)



The near-zero correlation between discount and sales indicates that giving discounts doesn’t strongly impact total sales.



This could suggest that discounts are not effectively driving revenue, and might need re-evaluation in terms of pricing strategy.



Quantity and Profit (Correlation: 0.066)



A very weak positive correlation means quantity sold does not have a significant impact on profit.



High sales volume does not guarantee higher profits, possibly due to low-margin or discounted products.



Discount and Quantity (Correlation: 0.0086)



The negligible correlation suggests that offering discounts does not meaningfully influence the number of items sold.



📌 Conclusion

Focus on optimizing high-profit products, not just increasing quantity sold.



Discount strategies should be carefully reviewed — they seem to reduce profits without significantly boosting either sales or quantity.



Sales and profit are moderately aligned, so efforts to boost sales in profitable categories could yield better financial outcomes.



#### \################# Sales and Profit Overtime 





\# Monthly trend

monthly = df.groupby(pd.Grouper(key='order\_date', freq='M'))\[\['sales', 'profit']].sum()

monthly.plot(figsize=(12, 5), title="Monthly Sales and Profit Trend")

plt.ylabel("Amount")

plt.grid(True)

plt.show()



line graphs 



📅 X-Axis:

Time — specifically order dates grouped by month from 2014 to 2017



💰 Y-Axis:

Amount (in currency): it represents both Sales and Profit



📊 Lines:

Blue Line (Sales): Total monthly sales amount



Orange Line (Profit): Total monthly profit



🔍 Insights from the Graph

Sales have seasonal spikes:



2\. There are repeated peaks in sales every few months, especially towards the end of each year.



This could indicate seasonal demand (e.g., holidays, year-end promotions).



3\. Profit remains much lower than sales:



The profit line is consistently far below the sales line, which is expected, but it also means profit margins might be thin.



Profit also fluctuates, sometimes dropping close to zero or going negative.



Both sales and profit are increasing over time:



Especially in 2017, there’s a noticeable upward trend in both sales and profit.



This could show business growth over the years.



Some months have high sales but low profit:



This might mean those sales were discount-heavy, or involved low-margin products.



These months should be analyzed for profitability, not just sales volume.



✅ Summary

Observation	Insight

Sales peaks at year-end	Likely due to seasonal promotions or holiday shopping.

Profit is low compared to sales	Margins might be tight; high volume doesn’t mean high profit.

Growing trend over time	Business performance improved year by year.

Some months with low profit despite high sales	Indicates need to review discounting or product pricing strategy.



#### \################## Regional Analysis @@@@@@@@@@@@



region = df.groupby('region')\[\['sales', 'profit']].sum().sort\_values(by='sales', ascending=False)

region.plot(kind='bar', figsize=(8, 5), title="Sales and Profit by Region")

plt.ylabel("Amount")

plt.xticks(rotation=0)

plt.show()



$$$$$$$ Results 

📊 Sales and Profit by Region Analysis

📈 Chart Overview:

This grouped bar chart compares total sales and total profit across four regions: West, East, Central, and South. Sales are represented by blue bars, and profit by orange bars.



🧠 Key Insights:

🏆 West Region Leads in Sales and Profit



The West region has the highest sales (~$725,000) and also the highest profit (~$110,000).



It is the strongest-performing region overall.



📍 East Region Performs Well



The East comes second in both sales and profit, with slightly lower performance than the West.



This region still shows healthy profitability.



📉 Central Region: High Sales, Low Profit



The Central region has relatively high sales (~$500,000) but very low profit (~$40,000).



This indicates low margins or higher costs — possibly due to discounts or inefficient operations.



🔍 Needs attention for profit optimization.



⬇️ South Region: Lowest in Sales, Low Profit



The South region has the lowest sales (~$390,000) and modest profit (~$50,000).



Although its profit looks similar to Central, it performs better in profit-to-sales ratio than Central.



📌 Recommendations:

✅ Focus on scaling operations in West and East, where both revenue and profit are strong.



⚠️ Investigate Central region’s low profitability:



Review discounting strategies, product mix, and operational costs.



💡 Explore growth opportunities in the South:



Sales are low, but profitability is comparatively reasonable.



Marketing or expanding product lines may help increase revenue here.



#### 

#### 

#### &nbsp;Category and Sub-Category Insights





cat = df.groupby('category')\[\['sales', 'profit']].sum()

cat.plot(kind='bar', figsize=(8, 5), title="Sales \& Profit by Category")

subcat = df.groupby('sub-category')\[\['sales', 'profit']].sum().sort\_values(by='sales', ascending=True)

subcat.plot(kind='barh', figsize=(10, 8), title="Sales \& Profit by Sub-Category")

plt.show()





### 

### &nbsp;Discount vs. Profit



plt.figure(figsize=(8, 6))

sns.scatterplot(data=df, x='discount', y='profit', hue='category')

plt.title("Discount vs Profit")

plt.grid(True)

plt.show()





### Top Products



top\_products = df.groupby('product\_name')\['sales'].sum().sort\_values(ascending=False).head(10)

top\_products.plot(kind='barh', figsize=(10, 6), title="Top 10 Products by Sales")

plt.xlabel("sales")

plt.show()











