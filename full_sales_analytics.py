import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

def main():
    # 1. Load Data
    print("Loading data...")
    file_path = '/kaggle/input/datasets/vivek468/superstore-dataset-final/Sample - Superstore.csv'
    # If the file isn't at the kaggle path locally, please update the file_path below to your local CSV path
    try:
        df = pd.read_csv(file_path, encoding='latin1')
    except FileNotFoundError:
        print(f"File not found at {file_path}. Please update the path to the dataset.")
        return

    # Convert Date columns
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])

    # 2. Basic Analytics (from your original notebook)
    print("\n--- Basic Analytics ---")
    print("Total Sales by Region:\n", df.groupby('Region')['Sales'].sum())
    print("\nTotal Sales by Category and Sub-Category:\n", df.groupby(['Category', 'Sub-Category'])['Sales'].sum())
    
    top_city_sales = df.groupby('City')['Sales'].sum().nlargest(1)
    print("\nTop City by Sales:\n", top_city_sales)
    print("\nAverage Sales per Order:\n", df.groupby('Order ID')['Sales'].sum().mean())
    print("\nTop 10 Customers by Sales:\n", df.groupby('Customer Name')['Sales'].sum().nlargest(10))
    print("\nTop 5 Products by Sales:\n", df.groupby('Product Name')['Sales'].sum().nlargest(5))

    print("\nTop 5 Cities by Profit:\n", df.groupby('City')['Profit'].sum().nlargest(5))
    print("\nProfit by Region:\n", df.groupby('Region')['Profit'].sum())
    print("\nTop Profitable Category:\n", df.groupby('Category')['Profit'].sum().nlargest(1))
    print("\nTop 5 Profitable Products:\n", df.groupby('Product Name')['Profit'].sum().nlargest(5))

    print("\nTotal Quantity by Category:\n", df.groupby('Category')['Quantity'].sum())
    print("\nTop Quantity Product:\n", df.groupby('Product Name')['Quantity'].sum().nlargest(1))

    print("\nAverage Discount by Category:\n", df.groupby('Category')['Discount'].mean())
    print("\nHighest Average Discount Region:\n", df.groupby('Region')['Discount'].mean().nlargest(1))

    print("\nUnique Orders by Region:\n", df.groupby('Region')['Order ID'].nunique())
    print("\nUnique Customers by Region:\n", df.groupby('Region')['Customer ID'].nunique())

    loss_orders = df[df['Profit'] < 0]
    total_loss_unique_orders = loss_orders['Order ID'].nunique()
    total_unique_orders = df['Order ID'].nunique()
    print(f"\nTotal Loss Orders: {total_loss_unique_orders}")
    print(f"Total Unique Orders: {total_unique_orders}")
    print(f"Loss Percentage: {(total_loss_unique_orders / total_unique_orders) * 100:.2f}%")

    # 3. New Advanced Features (Time Series, RFM, and Visualizations)
    print("\n--- New Features & Visualizations ---")
    
    # 3.1 Monthly Sales Trend
    df['YearMonth'] = df['Order Date'].dt.to_period('M')
    monthly_sales = df.groupby('YearMonth')['Sales'].sum()
    
    plt.figure(figsize=(12, 6))
    monthly_sales.plot(kind='line', marker='o')
    plt.title('Monthly Sales Trend')
    plt.xlabel('Date')
    plt.ylabel('Total Sales')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('monthly_sales_trend.png')
    print("Saved 'monthly_sales_trend.png'")
    
    # 3.2 Sales vs Profit by Category
    category_summary = df.groupby('Category')[['Sales', 'Profit']].sum()
    category_summary.plot(kind='bar', figsize=(10, 6))
    plt.title('Sales and Profit by Category')
    plt.ylabel('Amount')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig('sales_profit_category.png')
    print("Saved 'sales_profit_category.png'")

    # 3.3 RFM Analysis (Recency, Frequency, Monetary)
    print("\n--- RFM Analysis for Customer Segmentation ---")
    latest_date = df['Order Date'].max() + pd.Timedelta(days=1)
    rfm = df.groupby('Customer ID').agg({
        'Order Date': lambda x: (latest_date - x.max()).days, # Recency
        'Order ID': 'nunique', # Frequency
        'Sales': 'sum' # Monetary
    }).rename(columns={
        'Order Date': 'Recency',
        'Order ID': 'Frequency',
        'Sales': 'Monetary'
    })
    print(rfm.head())
    rfm.to_csv('rfm_analysis.csv')
    print("Saved 'rfm_analysis.csv'")

    # 3.4 Sales by Day of Week
    print("\n--- Sales by Day of Week ---")
    df['DayOfWeek'] = df['Order Date'].dt.day_name()
    # Ordered days
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    sales_by_day = df.groupby('DayOfWeek')['Sales'].sum().reindex(days)
    
    plt.figure(figsize=(10, 5))
    sales_by_day.plot(kind='bar', color='skyblue')
    plt.title('Total Sales by Day of Week')
    plt.ylabel('Total Sales')
    plt.xlabel('Day of Week')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('sales_by_day_of_week.png')
    print("Saved 'sales_by_day_of_week.png'")

    # 3.5 Sales vs Discount Scatter Plot
    print("\n--- Sales vs Discount Scatter Plot ---")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Discount', y='Sales', data=df, alpha=0.5, color='purple')
    plt.title('Sales vs Discount Relationship')
    plt.xlabel('Discount Level')
    plt.ylabel('Sales')
    plt.tight_layout()
    plt.savefig('sales_vs_discount.png')
    print("Saved 'sales_vs_discount.png'")

    # 3.6 Top 10 States by Sales
    print("\n--- Top 10 States by Sales ---")
    top_10_states = df.groupby('State')['Sales'].sum().nlargest(10)
    
    plt.figure(figsize=(12, 6))
    top_10_states.plot(kind='bar', color='coral')
    plt.title('Top 10 States by Sales')
    plt.ylabel('Total Sales')
    plt.xlabel('State')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('top_10_states.png')
    print("Saved 'top_10_states.png'")

    # 3.7 Correlation Heatmap
    print("\n--- Correlation Heatmap ---")
    plt.figure(figsize=(8, 6))
    numerical_cols = ['Sales', 'Quantity', 'Discount', 'Profit']
    corr_matrix = df[numerical_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png')
    print("Saved 'correlation_heatmap.png'")

    # 3.8 Profit Margin by Sub-Category
    print("\n--- Profit Margin Analysis ---")
    subcat_summary = df.groupby('Sub-Category')[['Sales', 'Profit']].sum()
    subcat_summary['Profit Margin (%)'] = (subcat_summary['Profit'] / subcat_summary['Sales']) * 100
    subcat_summary = subcat_summary.sort_values(by='Profit Margin (%)', ascending=False)
    
    plt.figure(figsize=(12, 6))
    subcat_summary['Profit Margin (%)'].plot(kind='bar', color='teal')
    plt.title('Profit Margin (%) by Sub-Category')
    plt.ylabel('Profit Margin (%)')
    plt.xlabel('Sub-Category')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('profit_margin_subcat.png')
    print("Saved 'profit_margin_subcat.png'")

    # 3.9 Sales Forecasting (Simple Moving Average)
    print("\n--- Sales Forecasting (3-Month Moving Average) ---")
    # Group by month and calculate the moving average
    monthly_sales_df = df.groupby('YearMonth')['Sales'].sum().reset_index()
    monthly_sales_df['YearMonth'] = monthly_sales_df['YearMonth'].dt.to_timestamp()
    monthly_sales_df['3-Month SMA'] = monthly_sales_df['Sales'].rolling(window=3).mean()
    
    plt.figure(figsize=(12, 6))
    plt.plot(monthly_sales_df['YearMonth'], monthly_sales_df['Sales'], label='Actual Sales', marker='o')
    plt.plot(monthly_sales_df['YearMonth'], monthly_sales_df['3-Month SMA'], label='3-Month Moving Average', linestyle='--', color='red')
    plt.title('Sales Trend & 3-Month Moving Average Forecast')
    plt.xlabel('Date')
    plt.ylabel('Total Sales')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('sales_forecast_sma.png')
    print("Saved 'sales_forecast_sma.png'")
    
    # 3.10 Pareto Analysis (80/20 Rule for Products)
    print("\n--- Pareto Analysis (Products) ---")
    product_sales = df.groupby('Product Name')['Sales'].sum().sort_values(ascending=False).reset_index()
    product_sales['Cumulative Percentage'] = 100 * (product_sales['Sales'].cumsum() / product_sales['Sales'].sum())
    top_80_percent_products = product_sales[product_sales['Cumulative Percentage'] <= 80]
    print(f"Out of {len(product_sales)} products, {len(top_80_percent_products)} ({(len(top_80_percent_products)/len(product_sales))*100:.1f}%) account for 80% of total sales.")

    # 3.11 Interactive Sunburst Chart (Plotly)
    print("\n--- Generating Interactive Sunburst Chart ---")
    try:
        # Create an interactive sunburst chart: Region -> Category -> Sub-Category
        fig = px.sunburst(df, path=['Region', 'Category', 'Sub-Category'], values='Sales',
                          title='Interactive Sales Breakdown by Region and Category',
                          color='Profit', color_continuous_scale='RdBu')
        fig.write_html("interactive_sales_sunburst.html")
        print("Saved interactive visualization as 'interactive_sales_sunburst.html'")
    except Exception as e:
        print(f"Could not generate Plotly chart. Ensure plotly is installed. Error: {e}")

    # 3.12 Customer Churn / At-Risk Analysis
    print("\n--- Customer At-Risk Analysis ---")
    # Assuming customers who haven't purchased in the last 365 days of the dataset's max date are "At Risk"
    max_date = df['Order Date'].max()
    cutoff_date = max_date - pd.Timedelta(days=365)
    last_purchase = df.groupby(['Customer ID', 'Customer Name'])['Order Date'].max().reset_index()
    last_purchase['Status'] = np.where(last_purchase['Order Date'] < cutoff_date, 'At Risk/Churned', 'Active')
    churn_counts = last_purchase['Status'].value_counts()
    print("Customer Status Breakdown (Last 365 days):")
    print(churn_counts)
    
    plt.figure(figsize=(6,6))
    plt.pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%', colors=['lightgreen', 'salmon'], startangle=90)
    plt.title('Customer Retention vs At Risk (Last 365 days)')
    plt.tight_layout()
    plt.savefig('customer_retention_pie.png')
    print("Saved 'customer_retention_pie.png'")

if __name__ == "__main__":
    main()
