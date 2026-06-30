# Superstore Sales Analytics

## Description
This project performs comprehensive data analysis and visualization on a Superstore sales dataset. It explores various aspects of the business, including sales performance by region, profit margins across different product categories, customer purchasing behaviors, and time-series trends. 

## Features
- **Basic Sales Metrics:** Calculation of total sales, average sales per order, and profit by city, region, and category.
- **Customer Insights:** Identification of top customers and unique customer counts per region.
- **Loss Analysis:** Detailed breakdown of unprofitable orders and total loss percentage.
- **Advanced Visualizations (Python Script):**
  - Monthly Sales Trends (Line charts)
  - Sales vs. Profit Analysis (Bar charts)
- **Customer Segmentation:** RFM (Recency, Frequency, Monetary) analysis to score and segment customer buying patterns.

## Files in this Repository
- `full-analytics-for-sales-data.ipynb`: The original Jupyter Notebook containing step-by-step data exploration using Pandas.
- `full_sales_analytics.py`: A consolidated Python script that runs the full suite of analytics, generates visual charts (`.png`), and outputs the RFM customer segmentation results (`.csv`).

## How to Run
Ensure you have the required Python libraries installed:
```bash
pip install pandas numpy matplotlib seaborn
```

To run the Python script locally:
```bash
python full_sales_analytics.py
```
*(Note: Ensure your `Sample - Superstore.csv` dataset is placed in the correct directory or update the file path in the script.)*
