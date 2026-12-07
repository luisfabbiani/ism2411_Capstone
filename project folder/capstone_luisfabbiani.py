"""
ISM2411 Capstone — 2025 Retail Sales Analysis
Author: Luis Fabbiani
Date: December 6, 2026

Business Questions:
1. Which product category generated the most sales revenue in 2025?
2. How did monthly sales revenue change, and which month had the most revenue?
3. Which customer segment accounted for the largest share of sales revenue?

AI Disclosure: I used ChatGPT to debug my code and walk me through what was wrong with it.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd
import seaborn as sns


# 1. LOAD DATA

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
chart_folder = project_folder / "charts"
chart_folder.mkdir(exist_ok=True)

df = pd.read_csv(data_folder / "capstone_retail.csv")

print("Raw shape:", df.shape)
print(df.head())
df.info()
print("\nMissing values:")
print(df.isna().sum())


# 2. CLEAN DATA

# Standardize column names so they are easier to reference.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove identical source rows following the template's duplicate rule.
# The dataset has no order ID to distinguish identical transactions.
df = df.drop_duplicates().copy()

# The file contains multiple date formats. Remove missing or invalid
# dates because those sales cannot be assigned to a month.
df["order_date"] = pd.to_datetime(
    df["order_date"], format="mixed", errors="coerce"
)
df = df.dropna(subset=["order_date"]).copy()

# Remove dollar signs and commas so prices can be used in calculations.
price_text = df["unit_price"].astype("string").str.replace(
    r"[$,]", "", regex=True
)
df["unit_price"] = pd.to_numeric(price_text, errors="coerce")

# Exclude negative prices because this analysis focuses on forward sales.
# The filter also excludes missing or unreadable prices.
df = df.loc[df["unit_price"] >= 0].copy()

# Remove the 9999 placeholder before calculating the median quantity.
df = df.loc[df["quantity_sold"] != 9999].copy()

# Use the median to estimate missing quantities without letting
# unusually large orders pull the estimate upward.
median_quantity = df["quantity_sold"].median()
df["quantity_sold"] = df["quantity_sold"].fillna(median_quantity)

# Standardize capitalization and correct typos so matching categories
# appear together in the revenue summary.
df["product_category"] = (
    df["product_category"]
    .str.strip()
    .str.title()
    .replace({"Electronix": "Electronics", "Furnitu Re": "Furniture"})
)

# Keep these sales in the revenue totals even when their region is missing.
df["region"] = df["region"].fillna("Unknown")

print("\nClean shape:", df.shape)


# 3. CREATE DERIVED COLUMNS

df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter


# 4. DESCRIPTIVE SUMMARY

print("\nDescriptive statistics:")
print(df.describe())

print("\nRevenue by region:")
region_revenue = df.groupby("region")["revenue"].sum()
print(region_revenue.sort_values(ascending=False).round(2))

sns.set_theme(style="whitegrid")


# 5. WHICH PRODUCT CATEGORY GENERATED THE MOST SALES REVENUE IN 2025?

category_revenue = (
    df.groupby("product_category")["revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nRevenue by product category:")
print(category_revenue.round(2))
print(
    f"{category_revenue.idxmax()} led with "
    f"${category_revenue.max():,.2f} in revenue."
)

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(
    x=category_revenue.values,
    y=category_revenue.index,
    color="#167D8D",
    ax=ax,
)
ax.set(
    title="2025 Sales Revenue by Product Category",
    xlabel="Sales revenue (USD)",
    ylabel="Product category",
)
ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
fig.tight_layout()
fig.savefig(chart_folder / "category_revenue.png", dpi=160)
plt.show()
plt.close(fig)

# Finding: Electronics generated the most sales revenue at $830,518.13.


# 6. HOW DID MONTHLY REVENUE CHANGE, AND WHICH MONTH WAS HIGHEST?

monthly_revenue = (
    df.groupby(df["order_date"].dt.to_period("M"))["revenue"]
    .sum()
    .sort_index()
)

print("\nRevenue by month:")
print(monthly_revenue.round(2))

peak_month = monthly_revenue.idxmax().strftime("%B %Y")
low_month = monthly_revenue.idxmin().strftime("%B %Y")
print(f"{peak_month} was highest at ${monthly_revenue.max():,.2f}.")
print(f"{low_month} was lowest at ${monthly_revenue.min():,.2f}.")

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(
    monthly_revenue.index.strftime("%b"),
    monthly_revenue.values,
    color="#167D8D",
)

ax.set(
    title="Monthly Retail Sales Revenue in 2025",
    xlabel="Order month",
    ylabel="Sales revenue (USD)",
)
ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
fig.tight_layout()
fig.savefig(chart_folder / "monthly_revenue.png", dpi=160)
plt.show()
plt.close(fig)

# Finding: Revenue rose overall from a January low of $123,576.64
# to a December peak of $216,243.15.


# 7. WHICH CUSTOMER SEGMENT HAD THE LARGEST SHARE OF SALES REVENUE?

segment_revenue = (
    df.groupby("customer_segment")["revenue"]
    .sum()
    .sort_values(ascending=False)
)
segment_share = segment_revenue / segment_revenue.sum() * 100

print("\nRevenue and percentage share by customer segment:")
print(
    pd.DataFrame(
        {"Revenue (USD)": segment_revenue, "Revenue share (%)": segment_share}
    ).round(2)
)
print(
    f"{segment_share.idxmax()} accounted for "
    f"{segment_share.max():.1f}% of revenue."
)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(
    x=segment_share.index,
    y=segment_share.values,
    color="#167D8D",
    ax=ax,
)
ax.set(
    title="2025 Sales Revenue Share by Customer Segment",
    xlabel="Customer segment",
    ylabel="Share of sales revenue",
)
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=4)
ax.set_ylim(0, segment_share.max() * 1.15)
fig.tight_layout()
fig.savefig(chart_folder / "segment_revenue_share.png", dpi=160)
plt.show()
plt.close(fig)

# Finding: Corporate customers accounted for the largest share at 48.2%.


# 8. SAVE CLEAN DATA

df.to_csv(data_folder / "clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv.")
 