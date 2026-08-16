# E-Commerce Sales & Customer Analytics
# Python analysis: data cleaning, EDA, customer analytics,
# RFM segmentation, cohort retention, Pareto analysis,
# geographic analysis, correlation, outliers, and exports.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("ecommerce_sales_100k.csv")
OUTPUT_DIR = Path("python_analysis_output")
OUTPUT_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

def savefig(name):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / name, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

# 1) Load and inspect
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.head())
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicates:", df.duplicated().sum())

# 2) Clean
df = df.drop_duplicates().copy()
df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
for c in ["Quantity","Unit_Price","Discount","Sales","Profit"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["Order_Date","Sales","Profit","Customer_ID"])
df = df[(df["Quantity"] > 0) & (df["Sales"] >= 0)]
df["Discount"] = df["Discount"].clip(0, 1)

# 3) Feature engineering
df["Year"] = df["Order_Date"].dt.year
df["Month"] = df["Order_Date"].dt.month
df["Quarter"] = "Q" + df["Order_Date"].dt.quarter.astype(str)
df["Year_Month"] = df["Order_Date"].dt.to_period("M").astype(str)
df["Profit_Margin"] = np.where(df["Sales"] != 0, df["Profit"]/df["Sales"], 0)
df["Discount_%"] = df["Discount"] * 100

# 4) KPIs + descriptive statistics
total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
orders = df["Order_ID"].nunique()
customers = df["Customer_ID"].nunique()
print(f"\nRevenue: ₹{total_sales:,.2f}")
print(f"Profit: ₹{total_profit:,.2f}")
print(f"Orders: {orders:,}")
print(f"Customers: {customers:,}")
print(f"AOV: ₹{total_sales/orders:,.2f}")
print("\nDescriptive statistics:\n", df[["Quantity","Unit_Price","Discount","Sales","Profit"]].describe())

# 5) Monthly trend + growth
monthly = df.groupby("Year_Month").agg(
    Sales=("Sales","sum"), Profit=("Profit","sum"),
    Orders=("Order_ID","nunique"), Customers=("Customer_ID","nunique")
).reset_index()
monthly["Sales_Growth_%"] = monthly["Sales"].pct_change()*100
print("\nMonthly analysis:\n", monthly.round(2))
plt.figure(figsize=(14,6))
plt.plot(monthly["Year_Month"], monthly["Sales"], marker="o")
plt.xticks(rotation=60); plt.title("Monthly Revenue Trend"); plt.ylabel("Revenue")
savefig("01_monthly_revenue.png")

# 6) Category analysis
category = df.groupby("Category").agg(
    Revenue=("Sales","sum"), Profit=("Profit","sum"),
    Orders=("Order_ID","nunique"), Quantity=("Quantity","sum")
).reset_index()
category["Profit_Margin_%"] = category["Profit"]/category["Revenue"]*100
category = category.sort_values("Revenue", ascending=False)
print("\nCategory analysis:\n", category.round(2))
plt.figure(figsize=(10,6))
sns.barplot(data=category, x="Revenue", y="Category")
plt.title("Revenue by Category")
savefig("02_category_revenue.png")

# 7) Product analysis
product = df.groupby(["Product_ID","Product_Name"]).agg(
    Revenue=("Sales","sum"), Profit=("Profit","sum"),
    Quantity=("Quantity","sum"), Orders=("Order_ID","nunique")
).reset_index()
product["Profit_Margin_%"] = product["Profit"]/product["Revenue"]*100
print("\nTop 10 products:\n", product.nlargest(10,"Revenue").round(2).to_string(index=False))
print("\nBottom 10 products by profit:\n", product.nsmallest(10,"Profit").round(2).to_string(index=False))

# 8) Discount vs profit
discount = df.groupby("Discount").agg(
    Revenue=("Sales","sum"), Profit=("Profit","sum"), Orders=("Order_ID","nunique")
).reset_index()
discount["Profit_Margin_%"] = discount["Profit"]/discount["Revenue"]*100
print("\nDiscount analysis:\n", discount.round(2))
plt.figure(figsize=(10,6))
plt.scatter(df["Discount_%"], df["Profit"], alpha=.2)
plt.xlabel("Discount (%)"); plt.ylabel("Profit"); plt.title("Discount vs Profit")
savefig("03_discount_vs_profit.png")

# 9) Customer analytics
customer = df.groupby(["Customer_ID","Customer_Name","Segment"]).agg(
    Revenue=("Sales","sum"), Profit=("Profit","sum"),
    Orders=("Order_ID","nunique"), Quantity=("Quantity","sum")
).reset_index()
customer["AOV"] = customer["Revenue"]/customer["Orders"]
print("\nTop 20 customers:\n", customer.nlargest(20,"Revenue").round(2).to_string(index=False))

# 10) RFM segmentation
reference = df["Order_Date"].max() + pd.Timedelta(days=1)
rfm = df.groupby("Customer_ID").agg(
    Recency=("Order_Date", lambda x: (reference-x.max()).days),
    Frequency=("Order_ID","nunique"),
    Monetary=("Sales","sum")
).reset_index()
rfm["R_Score"] = pd.qcut(rfm["Recency"],5,labels=[5,4,3,2,1]).astype(int)
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"),5,labels=[1,2,3,4,5]).astype(int)
rfm["M_Score"] = pd.qcut(rfm["Monetary"],5,labels=[1,2,3,4,5]).astype(int)
rfm["RFM_Score"] = rfm[["R_Score","F_Score","M_Score"]].sum(axis=1)

def segment(s):
    if s >= 13: return "Champions"
    if s >= 10: return "Loyal Customers"
    if s >= 7: return "Potential Loyalists"
    if s >= 5: return "At Risk"
    return "Low Value"

rfm["Customer_Segment"] = rfm["RFM_Score"].apply(segment)
segments = rfm.groupby("Customer_Segment").agg(
    Customers=("Customer_ID","count"),
    Avg_Recency=("Recency","mean"),
    Avg_Frequency=("Frequency","mean"),
    Avg_Monetary=("Monetary","mean")
).sort_values("Avg_Monetary",ascending=False)
print("\nRFM segments:\n", segments.round(2))
plt.figure(figsize=(10,6))
segments["Customers"].plot(kind="bar")
plt.title("Customer Segmentation"); plt.ylabel("Customers"); plt.xticks(rotation=45)
savefig("04_customer_segments.png")

# 11) Cohort and retention
df["First_Order_Date"] = df.groupby("Customer_ID")["Order_Date"].transform("min")
df["Cohort_Month"] = df["First_Order_Date"].dt.to_period("M")
df["Order_Month"] = df["Order_Date"].dt.to_period("M")
cohort = df.groupby(["Cohort_Month","Order_Month"])["Customer_ID"].nunique().reset_index()
cohort_pivot = cohort.pivot(index="Cohort_Month",columns="Order_Month",values="Customer_ID")
retention = cohort_pivot.divide(cohort_pivot.iloc[:,0],axis=0)*100
plt.figure(figsize=(16,9))
sns.heatmap(retention, annot=False, fmt=".0f")
plt.title("Customer Retention Cohort Analysis (%)")
savefig("05_cohort_retention.png")

# 12) Pareto / 80-20
pareto = df.groupby("Customer_ID")["Sales"].sum().sort_values(ascending=False).reset_index()
pareto["Cumulative_Revenue_%"] = pareto["Sales"].cumsum()/pareto["Sales"].sum()*100
n80 = (pareto["Cumulative_Revenue_%"] <= 80).sum()
share80 = n80/len(pareto)*100
print(f"\n{n80:,} customers ({share80:.2f}%) generate approximately 80% of revenue.")
plt.figure(figsize=(12,6))
plt.plot(np.arange(1,len(pareto)+1),pareto["Cumulative_Revenue_%"])
plt.axhline(80,linestyle="--"); plt.title("Customer Revenue Pareto Analysis")
plt.xlabel("Customers ranked by revenue"); plt.ylabel("Cumulative Revenue (%)")
savefig("06_pareto_analysis.png")

# 13) Geographic analysis
region = df.groupby("Region").agg(
    Revenue=("Sales","sum"), Profit=("Profit","sum"),
    Customers=("Customer_ID","nunique"), Orders=("Order_ID","nunique")
).reset_index()
region["Profit_Margin_%"] = region["Profit"]/region["Revenue"]*100
print("\nRegion analysis:\n", region.round(2))
plt.figure(figsize=(10,6))
sns.barplot(data=region,x="Revenue",y="Region")
plt.title("Revenue by Region")
savefig("07_region_revenue.png")

# 14) Correlation
corr = df[["Discount","Quantity","Unit_Price","Sales","Profit"]].corr()
print("\nCorrelation:\n", corr.round(3))
plt.figure(figsize=(8,6))
sns.heatmap(corr,annot=True,fmt=".2f")
plt.title("Correlation Matrix")
savefig("08_correlation_matrix.png")

# 15) Outliers
outliers=[]
for col in ["Sales","Profit","Quantity"]:
    q1,q3=df[col].quantile([.25,.75]); iqr=q3-q1
    lo,hi=q1-1.5*iqr,q3+1.5*iqr
    count=((df[col]<lo)|(df[col]>hi)).sum()
    outliers.append([col,lo,hi,count,count/len(df)*100])
outliers=pd.DataFrame(outliers,columns=["Metric","Lower","Upper","Outliers","Outlier_%"])
print("\nOutlier analysis:\n", outliers.round(2))

# 16) Export analysis results
# Create a simple data-quality summary for export
quality_report = pd.DataFrame({
    "Metric": [
        "Rows after cleaning",
        "Columns",
        "Missing values",
        "Duplicate rows",
        "Unique customers",
        "Unique orders"
    ],
    "Value": [
        len(df),
        df.shape[1],
        int(df.isna().sum().sum()),
        int(df.duplicated().sum()),
        df["Customer_ID"].nunique(),
        df["Order_ID"].nunique()
    ]
})

with pd.ExcelWriter(OUTPUT_DIR / "python_analysis_results.xlsx",engine="openpyxl") as writer:
    quality_report.to_excel(writer,sheet_name="Data_Quality")
    monthly.to_excel(writer,sheet_name="Monthly_Sales",index=False)
    category.to_excel(writer,sheet_name="Category_Analysis",index=False)
    product.to_excel(writer,sheet_name="Product_Analysis",index=False)
    customer.to_excel(writer,sheet_name="Customer_Analysis",index=False)
    rfm.to_excel(writer,sheet_name="RFM_Analysis",index=False)
    segments.to_excel(writer,sheet_name="Segments")
    cohort_pivot.to_excel(writer,sheet_name="Cohort_Customers")
    retention.to_excel(writer,sheet_name="Retention_%")
    pareto.to_excel(writer,sheet_name="Pareto",index=False)
    region.to_excel(writer,sheet_name="Region_Analysis",index=False)
    corr.to_excel(writer,sheet_name="Correlation")
    outliers.to_excel(writer,sheet_name="Outliers",index=False)

print("\nAnalysis complete.")
print(f"Results saved in: {OUTPUT_DIR.resolve()}")
