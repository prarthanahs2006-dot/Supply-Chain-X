"""
analysis_automation.py
======================
Supply Chain Data Analysis - Complete EDA & Statistical Analysis
Covers: Sales, Revenue, Product, Inventory, Supplier, Logistics, Delivery
Run:  python analysis_automation.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe on all OS)
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────
DATA_FILE    = "supply_chain_data.csv"
CLEANED_FILE = "cleaned_supply_chain.csv"
CHARTS_DIR   = os.path.join("outputs", "charts")
REPORTS_DIR  = os.path.join("outputs", "reports")

for d in [CHARTS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 120, "figure.figsize": (10, 5)})

CHART_INDEX = [0]   # mutable counter so every section can call save_fig()

def save_fig(name):
    path = os.path.join(CHARTS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
    print("  [CHART] -> " + path)


# ─────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────
def load_data(filepath):
    df = pd.read_csv(filepath)
    # Standardise column names: lowercase, spaces -> underscores, strip special chars
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
    )
    print("[INFO] Loaded '{}': {} rows x {} columns".format(filepath, df.shape[0], df.shape[1]))
    return df


# ─────────────────────────────────────────────────────
# 2. DATA QUALITY INSPECTION
# ─────────────────────────────────────────────────────
def inspect_data(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 1: DATA QUALITY INSPECTION")
    print(sep)

    print("\n[1.1] Shape: {} rows x {} columns".format(df.shape[0], df.shape[1]))

    print("\n[1.2] Column Data Types:")
    print(df.dtypes.to_string())

    print("\n[1.3] Missing Values per Column:")
    mv = df.isnull().sum()
    mv_pct = (mv / len(df) * 100).round(2)
    mv_df = pd.DataFrame({"Missing Count": mv, "Missing %": mv_pct})
    print(mv_df[mv_df["Missing Count"] > 0].to_string() if mv.sum() > 0
          else "  No missing values found.")

    print("\n[1.4] Duplicate Rows: {}".format(df.duplicated().sum()))

    print("\n[1.5] Descriptive Statistics (Numeric Columns):")
    print(df.describe().round(2).to_string())

    print("\n[1.6] Categorical Column Value Counts:")
    for col in df.select_dtypes(include="object").columns:
        if col == "sku":
            continue
        print("  {} -> {}".format(col, dict(df[col].value_counts().head(6))))

    # Save missing value chart if any
    if mv.sum() > 0:
        fig, ax = plt.subplots(figsize=(10, 4))
        mv[mv > 0].plot(kind="bar", ax=ax, color="#c44e52")
        ax.set_title("Missing Values by Column")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
        save_fig("00_missing_values.png")


# ─────────────────────────────────────────────────────
# 3. DATA CLEANING
# ─────────────────────────────────────────────────────
def clean_data(df):
    df = df.copy()
    df = df.drop_duplicates()

    # Numeric: fill NaN with column median
    for col in df.select_dtypes(include=np.number).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    # Categorical: fill NaN with column mode
    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    # Clip impossible negatives in rate/cost columns
    for col in ["defect_rates", "shipping_costs", "manufacturing_costs", "costs"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    print("[INFO] After cleaning: {} rows x {} columns".format(df.shape[0], df.shape[1]))
    return df


# ─────────────────────────────────────────────────────
# 4. OUTLIER ANALYSIS
# ─────────────────────────────────────────────────────
def outlier_analysis(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 2: OUTLIER ANALYSIS (IQR Method)")
    print(sep)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if "availability" in num_cols:
        num_cols.remove("availability")   # percentage, not a free-range column

    outlier_summary = []
    for col in num_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
        outlier_summary.append({"Column": col, "Q1": round(q1, 2), "Q3": round(q3, 2),
                                 "IQR": round(iqr, 2), "Lower Fence": round(lower, 2),
                                 "Upper Fence": round(upper, 2), "Outliers": n_out})
        print("  {:35s} outliers={:3d}  fence=[{:.2f}, {:.2f}]".format(col, n_out, lower, upper))

    # Save outlier summary to CSV
    out_df = pd.DataFrame(outlier_summary)
    out_path = os.path.join(REPORTS_DIR, "outlier_summary.csv")
    out_df.to_csv(out_path, index=False)
    print("  [REPORT] -> " + out_path)

    # Boxplot for key numeric columns
    key_cols = [c for c in ["revenue_generated", "costs", "manufacturing_costs",
                             "defect_rates", "shipping_costs"] if c in df.columns]
    fig, axes = plt.subplots(1, len(key_cols), figsize=(14, 5))
    for i, col in enumerate(key_cols):
        axes[i].boxplot(df[col].dropna(), patch_artist=True,
                        boxprops=dict(facecolor="#AEC6CF"))
        axes[i].set_title(col.replace("_", " ").title(), fontsize=9)
        axes[i].set_xticklabels([])
    plt.suptitle("Boxplots - Key Numeric Columns", fontsize=12)
    save_fig("01_outlier_boxplots.png")


# ─────────────────────────────────────────────────────
# 5. SALES ANALYSIS
# ─────────────────────────────────────────────────────
def sales_analysis(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 3: SALES ANALYSIS")
    print(sep)

    sold = "number_of_products_sold"
    prod = "product_type"
    price = "price"
    demo = "customer_demographics"

    # 5a. Total & average sales by product type
    sales_grp = df.groupby(prod)[sold].agg(["sum", "mean", "count"])
    sales_grp.columns = ["Total Units Sold", "Avg Units Sold", "SKU Count"]
    print("\n[Sales by Product Type]")
    print(sales_grp.round(2).to_string())
    sales_grp.to_csv(os.path.join(REPORTS_DIR, "sales_by_product_type.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sales_grp["Total Units Sold"].sort_values(ascending=False).plot(
        kind="bar", ax=axes[0], color=sns.color_palette("deep", 3))
    axes[0].set_title("Total Units Sold by Product Type")
    axes[0].set_xlabel("Product Type")
    axes[0].set_ylabel("Total Units Sold")
    axes[0].tick_params(axis="x", rotation=0)

    sales_grp["Avg Units Sold"].sort_values(ascending=False).plot(
        kind="bar", ax=axes[1], color=sns.color_palette("pastel", 3))
    axes[1].set_title("Average Units Sold by Product Type")
    axes[1].set_xlabel("Product Type")
    axes[1].set_ylabel("Avg Units Sold")
    axes[1].tick_params(axis="x", rotation=0)
    save_fig("02_sales_by_product_type.png")

    # 5b. Sales vs Price scatter
    fig, ax = plt.subplots()
    colors = {"haircare": "#4C72B0", "skincare": "#DD8452", "cosmetics": "#55A868"}
    for ptype, grp in df.groupby(prod):
        ax.scatter(grp[price], grp[sold], label=ptype, alpha=0.7, s=65,
                   color=colors.get(ptype, "gray"), edgecolors="white", linewidths=0.4)
    ax.set_title("Sales Volume vs. Price by Product Type")
    ax.set_xlabel("Price")
    ax.set_ylabel("Units Sold")
    ax.legend()
    save_fig("03_sales_vs_price_scatter.png")

    # 5c. Sales by customer demographics
    if demo in df.columns:
        demo_grp = df.groupby(demo)[sold].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 5))
        demo_grp.plot(kind="bar", ax=ax, color=sns.color_palette("Set2", len(demo_grp)))
        ax.set_title("Total Sales Volume by Customer Demographics")
        ax.set_xlabel("Customer Segment")
        ax.set_ylabel("Total Units Sold")
        ax.tick_params(axis="x", rotation=30)
        save_fig("04_sales_by_demographics.png")
        print("\n[Sales by Customer Demographics]")
        print(demo_grp.to_string())


# ─────────────────────────────────────────────────────
# 6. REVENUE ANALYSIS
# ─────────────────────────────────────────────────────
def revenue_analysis(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 4: REVENUE ANALYSIS")
    print(sep)

    rev = "revenue_generated"
    prod = "product_type"
    loc = "location"
    price = "price"
    sold = "number_of_products_sold"

    # 6a. Revenue by product type
    rev_grp = df.groupby(prod)[rev].agg(["sum", "mean", "max", "min"])
    rev_grp.columns = ["Total Revenue", "Avg Revenue", "Max Revenue", "Min Revenue"]
    print("\n[Revenue by Product Type]")
    print(rev_grp.round(2).to_string())
    rev_grp.to_csv(os.path.join(REPORTS_DIR, "revenue_by_product_type.csv"))

    fig, ax = plt.subplots()
    rev_grp["Total Revenue"].sort_values(ascending=False).plot(
        kind="bar", ax=ax, color=sns.color_palette("muted", 3))
    ax.set_title("Total Revenue by Product Type")
    ax.set_xlabel("Product Type")
    ax.set_ylabel("Total Revenue")
    ax.tick_params(axis="x", rotation=0)
    save_fig("05_revenue_by_product_type.png")

    # 6b. Revenue by location
    rev_loc = df.groupby(loc)[rev].sum().sort_values(ascending=False)
    fig, ax = plt.subplots()
    rev_loc.plot(kind="bar", ax=ax, color=sns.color_palette("deep", len(rev_loc)))
    ax.set_title("Total Revenue by Location")
    ax.set_xlabel("Location")
    ax.set_ylabel("Total Revenue")
    ax.tick_params(axis="x", rotation=30)
    save_fig("06_revenue_by_location.png")
    print("\n[Revenue by Location]")
    print(rev_loc.round(2).to_string())

    # 6c. Revenue distribution histogram
    fig, ax = plt.subplots()
    ax.hist(df[rev], bins=20, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.axvline(df[rev].mean(), color="#c44e52", linestyle="--", label="Mean")
    ax.axvline(df[rev].median(), color="#55A868", linestyle="--", label="Median")
    ax.set_title("Revenue Distribution")
    ax.set_xlabel("Revenue Generated")
    ax.set_ylabel("Frequency")
    ax.legend()
    save_fig("07_revenue_distribution.png")

    # 6d. Revenue vs number sold (scatter)
    fig, ax = plt.subplots()
    ax.scatter(df[sold], df[rev], alpha=0.6, color="#8172B2", s=60, edgecolors="white")
    ax.set_title("Revenue vs. Units Sold")
    ax.set_xlabel("Units Sold")
    ax.set_ylabel("Revenue Generated")
    save_fig("08_revenue_vs_units_sold.png")

    # 6e. Revenue per SKU by product type (grouped box)
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x=prod, y=rev, palette="pastel", ax=ax)
    ax.set_title("Revenue Distribution by Product Type (Box Plot)")
    ax.set_xlabel("Product Type")
    ax.set_ylabel("Revenue Generated")
    save_fig("09_revenue_boxplot_by_product.png")


# ─────────────────────────────────────────────────────
# 7. PRODUCT ANALYSIS
# ─────────────────────────────────────────────────────
def product_analysis(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 5: PRODUCT ANALYSIS")
    print(sep)

    prod = "product_type"
    price = "price"
    defect = "defect_rates"
    inspect = "inspection_results"

    # 7a. SKU count per product type
    sku_count = df[prod].value_counts()
    print("\n[SKU Count by Product Type]")
    print(sku_count.to_string())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(sku_count, labels=sku_count.index, autopct="%1.1f%%",
           colors=sns.color_palette("pastel", len(sku_count)), startangle=140)
    ax.set_title("SKU Distribution by Product Type")
    save_fig("10_sku_distribution_pie.png")

    # 7b. Price distribution by product type
    fig, ax = plt.subplots()
    sns.violinplot(data=df, x=prod, y=price, palette="muted", ax=ax, inner="box")
    ax.set_title("Price Distribution by Product Type (Violin Plot)")
    ax.set_xlabel("Product Type")
    ax.set_ylabel("Price")
    save_fig("11_price_distribution_by_product.png")

    # 7c. Defect rates by product type
    defect_grp = df.groupby(prod)[defect].agg(["mean", "max"]).round(4)
    defect_grp.columns = ["Avg Defect Rate", "Max Defect Rate"]
    print("\n[Defect Rates by Product Type]")
    print(defect_grp.to_string())

    fig, ax = plt.subplots()
    defect_grp["Avg Defect Rate"].sort_values(ascending=False).plot(
        kind="bar", ax=ax, color="#c44e52", edgecolor="white")
    ax.set_title("Average Defect Rate by Product Type")
    ax.set_xlabel("Product Type")
    ax.set_ylabel("Avg Defect Rate (%)")
    ax.tick_params(axis="x", rotation=0)
    save_fig("12_defect_rate_by_product.png")

    # 7d. Inspection results breakdown
    if inspect in df.columns:
        insp_counts = df[inspect].value_counts()
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        insp_counts.plot(kind="bar", ax=axes[0],
                         color=["#55A868", "#c44e52", "#DD8452"][:len(insp_counts)])
        axes[0].set_title("Inspection Result Counts")
        axes[0].set_xlabel("Inspection Result")
        axes[0].set_ylabel("Count")
        axes[0].tick_params(axis="x", rotation=0)
        axes[1].pie(insp_counts, labels=insp_counts.index, autopct="%1.1f%%",
                    colors=["#55A868", "#c44e52", "#DD8452"][:len(insp_counts)],
                    startangle=140)
        axes[1].set_title("Inspection Results Distribution")
        save_fig("13_inspection_results.png")

        # Inspection by product type
        insp_cross = pd.crosstab(df[prod], df[inspect])
        insp_cross_pct = insp_cross.div(insp_cross.sum(axis=1), axis=0) * 100
        print("\n[Inspection Pass/Fail/Pending by Product Type (%)]")
        print(insp_cross_pct.round(2).to_string())
        fig, ax = plt.subplots(figsize=(9, 5))
        insp_cross_pct.plot(kind="bar", stacked=True, ax=ax,
                            color=["#c44e52", "#DD8452", "#55A868"])
        ax.set_title("Inspection Results (%) by Product Type")
        ax.set_xlabel("Product Type")
        ax.set_ylabel("Percentage")
        ax.legend(title="Result", bbox_to_anchor=(1.01, 1))
        ax.tick_params(axis="x", rotation=0)
        save_fig("14_inspection_by_product_stacked.png")


# ─────────────────────────────────────────────────────
# 8. INVENTORY ANALYSIS
# ─────────────────────────────────────────────────────
def inventory_analysis(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 6: INVENTORY ANALYSIS")
    print(sep)

    stock = "stock_levels"
    avail = "availability"
    prod  = "product_type"
    order = "order_quantities"
    prod_vol = "production_volumes"

    # 8a. Stock vs Availability
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x=avail, y=stock, hue=prod,
                    palette="deep", s=70, alpha=0.8, ax=ax)
    ax.set_title("Stock Levels vs. Availability by Product Type")
    ax.set_xlabel("Availability (%)")
    ax.set_ylabel("Stock Level (units)")
    ax.legend(title="Product Type", bbox_to_anchor=(1.01, 1))
    save_fig("15_stock_vs_availability.png")

    # 8b. Stock levels distribution
    fig, ax = plt.subplots()
    ax.hist(df[stock], bins=20, color="#55A868", edgecolor="white", alpha=0.85)
    ax.axvline(df[stock].mean(), color="#c44e52", linestyle="--", label="Mean")
    ax.set_title("Stock Level Distribution")
    ax.set_xlabel("Stock Level")
    ax.set_ylabel("Frequency")
    ax.legend()
    save_fig("16_stock_level_distribution.png")

    # 8c. Order quantities vs production volumes
    if prod_vol in df.columns:
        fig, ax = plt.subplots()
        ax.scatter(df[order], df[prod_vol], alpha=0.6, color="#4C72B0", s=60,
                   edgecolors="white")
        ax.set_title("Order Quantities vs. Production Volumes")
        ax.set_xlabel("Order Quantity")
        ax.set_ylabel("Production Volume")
        save_fig("17_order_vs_production.png")

    # 8d. Average stock by product type
    stock_grp = df.groupby(prod)[stock].agg(["mean", "min", "max"]).round(2)
    stock_grp.columns = ["Avg Stock", "Min Stock", "Max Stock"]
    print("\n[Stock Levels by Product Type]")
    print(stock_grp.to_string())
    stock_grp.to_csv(os.path.join(REPORTS_DIR, "inventory_by_product_type.csv"))

    # 8e. Low-stock SKUs (stock < 10)
    low_stock = df[df[stock] < 10][["sku", "product_type", stock, avail]].sort_values(stock)
    print("\n[Low Stock SKUs (stock_levels < 10)]")
    print(low_stock.to_string(index=False) if len(low_stock) > 0 else "  None found.")
    if len(low_stock) > 0:
        low_stock.to_csv(os.path.join(REPORTS_DIR, "low_stock_skus.csv"), index=False)
        print("  [REPORT] -> " + os.path.join(REPORTS_DIR, "low_stock_skus.csv"))


# ─────────────────────────────────────────────────────
# 9. SUPPLIER ANALYSIS
# ─────────────────────────────────────────────────────
def supplier_analysis(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 7: SUPPLIER ANALYSIS")
    print(sep)

    supplier = "supplier_name"
    defect   = "defect_rates"
    lead     = "lead_time"
    mfg_cost = "manufacturing_costs"
    prod_vol = "production_volumes"
    rev      = "revenue_generated"

    sup_grp = df.groupby(supplier).agg(
        SKU_Count      = (defect, "count"),
        Avg_Defect     = (defect, "mean"),
        Max_Defect     = (defect, "max"),
        Avg_Lead_Time  = (lead, "mean"),
        Avg_Mfg_Cost   = (mfg_cost, "mean"),
        Avg_Prod_Vol   = (prod_vol, "mean"),
        Total_Revenue  = (rev, "sum"),
    ).round(3)

    print("\n[Supplier Performance Summary]")
    print(sup_grp.to_string())
    sup_grp.to_csv(os.path.join(REPORTS_DIR, "supplier_performance.csv"))
    print("  [REPORT] -> " + os.path.join(REPORTS_DIR, "supplier_performance.csv"))

    # 9a. Defect rate by supplier
    fig, ax = plt.subplots()
    sup_grp["Avg_Defect"].sort_values(ascending=False).plot(
        kind="bar", ax=ax, color="#c44e52", edgecolor="white")
    ax.set_title("Average Defect Rate by Supplier")
    ax.set_xlabel("Supplier")
    ax.set_ylabel("Avg Defect Rate (%)")
    ax.tick_params(axis="x", rotation=30)
    save_fig("18_defect_rate_by_supplier.png")

    # 9b. Manufacturing cost vs defect rate scatter
    sup_detail = df.groupby(supplier).agg(
        Avg_Mfg_Cost=(mfg_cost, "mean"),
        Avg_Defect=(defect, "mean")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sup_detail["Avg_Mfg_Cost"], sup_detail["Avg_Defect"],
               s=100, color="#8172B2", edgecolors="white", linewidths=0.5)
    for _, row in sup_detail.iterrows():
        ax.annotate(row[supplier], (row["Avg_Mfg_Cost"], row["Avg_Defect"]),
                    textcoords="offset points", xytext=(5, 3), fontsize=9)
    ax.set_title("Manufacturing Cost vs. Defect Rate (per Supplier)")
    ax.set_xlabel("Avg Manufacturing Cost")
    ax.set_ylabel("Avg Defect Rate (%)")
    save_fig("19_mfg_cost_vs_defect_supplier.png")

    # 9c. Lead time by supplier (box)
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x=supplier, y=lead, palette="Set2", ax=ax)
    ax.set_title("Lead Time Distribution by Supplier")
    ax.set_xlabel("Supplier")
    ax.set_ylabel("Lead Time (days)")
    ax.tick_params(axis="x", rotation=30)
    save_fig("20_lead_time_by_supplier.png")

    # 9d. Revenue contributed by supplier
    fig, ax = plt.subplots()
    sup_grp["Total_Revenue"].sort_values(ascending=False).plot(
        kind="bar", ax=ax, color=sns.color_palette("deep", len(sup_grp)))
    ax.set_title("Total Revenue by Supplier")
    ax.set_xlabel("Supplier")
    ax.set_ylabel("Total Revenue")
    ax.tick_params(axis="x", rotation=30)
    save_fig("21_revenue_by_supplier.png")


# ─────────────────────────────────────────────────────
# 10. LOGISTICS & DELIVERY ANALYSIS
# ─────────────────────────────────────────────────────
def logistics_analysis(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 8: LOGISTICS & DELIVERY ANALYSIS")
    print(sep)

    carrier  = "shipping_carriers"
    ship_t   = "shipping_times"
    ship_c   = "shipping_costs"
    trans    = "transportation_modes"
    route    = "routes"
    cost     = "costs"
    loc      = "location"

    # 10a. Shipping cost by carrier
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x=carrier, y=ship_c, palette="Set2", ax=ax)
    ax.set_title("Shipping Cost by Carrier")
    ax.set_xlabel("Carrier")
    ax.set_ylabel("Shipping Cost")
    save_fig("22_shipping_cost_by_carrier.png")

    carrier_grp = df.groupby(carrier)[ship_c].agg(["mean", "count"]).round(3)
    carrier_grp.columns = ["Avg Shipping Cost", "Shipment Count"]
    print("\n[Shipping Summary by Carrier]")
    print(carrier_grp.to_string())

    # 10b. Logistics cost by transportation mode
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x=trans, y=cost, palette="pastel", ax=ax)
    ax.set_title("Total Logistics Cost by Transportation Mode")
    ax.set_xlabel("Transportation Mode")
    ax.set_ylabel("Logistics Cost")
    save_fig("23_logistics_cost_by_transport.png")

    trans_grp = df.groupby(trans)[cost].agg(["mean", "sum", "count"]).round(2)
    trans_grp.columns = ["Avg Cost", "Total Cost", "Count"]
    print("\n[Logistics Summary by Transport Mode]")
    print(trans_grp.to_string())
    trans_grp.to_csv(os.path.join(REPORTS_DIR, "logistics_by_transport_mode.csv"))

    # 10c. Shipping times distribution
    fig, ax = plt.subplots()
    ax.hist(df[ship_t], bins=10, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.axvline(df[ship_t].mean(), color="#c44e52", linestyle="--", label="Mean")
    ax.set_title("Shipping Times Distribution")
    ax.set_xlabel("Shipping Time (days)")
    ax.set_ylabel("Frequency")
    ax.legend()
    save_fig("24_shipping_time_distribution.png")

    # 10d. Routes analysis
    route_grp = df.groupby(route).agg(
        Count=(cost, "count"),
        Avg_Cost=(cost, "mean"),
        Avg_Shipping_Time=(ship_t, "mean")
    ).round(3)
    print("\n[Route Performance Summary]")
    print(route_grp.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    route_grp["Avg_Cost"].plot(kind="bar", ax=axes[0], color=sns.color_palette("muted", 3))
    axes[0].set_title("Average Logistics Cost by Route")
    axes[0].set_ylabel("Avg Cost")
    axes[0].tick_params(axis="x", rotation=0)
    route_grp["Avg_Shipping_Time"].plot(kind="bar", ax=axes[1], color=sns.color_palette("deep", 3))
    axes[1].set_title("Average Shipping Time by Route")
    axes[1].set_ylabel("Avg Shipping Time (days)")
    axes[1].tick_params(axis="x", rotation=0)
    save_fig("25_route_analysis.png")

    # 10e. Lead time distribution
    lead = "lead_times"
    fig, ax = plt.subplots()
    ax.hist(df[lead], bins=15, color="#DD8452", edgecolor="white", alpha=0.85)
    ax.axvline(df[lead].mean(), color="#c44e52", linestyle="--", label="Mean")
    ax.set_title("Order Lead Time Distribution")
    ax.set_xlabel("Lead Time (days)")
    ax.set_ylabel("Frequency")
    ax.legend()
    save_fig("26_lead_time_distribution.png")

    # 10f. Transport mode share pie
    trans_counts = df[trans].value_counts()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(trans_counts, labels=trans_counts.index, autopct="%1.1f%%",
           colors=sns.color_palette("Set2", len(trans_counts)), startangle=140)
    ax.set_title("Transportation Mode Share")
    save_fig("27_transport_mode_share_pie.png")


# ─────────────────────────────────────────────────────
# 11. CORRELATION ANALYSIS
# ─────────────────────────────────────────────────────
def correlation_analysis(df):
    sep = "=" * 65
    print("\n" + sep)
    print("  SECTION 9: CORRELATION ANALYSIS")
    print(sep)

    num_df = df.select_dtypes(include=np.number)
    corr = num_df.corr()

    # Save correlation matrix
    corr.round(4).to_csv(os.path.join(REPORTS_DIR, "correlation_matrix.csv"))

    # Heatmap
    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, linewidths=0.5,
                ax=ax, annot_kws={"size": 7})
    ax.set_title("Full Correlation Matrix — All Numeric Features")
    save_fig("28_full_correlation_heatmap.png")

    # Top correlations with revenue
    if "revenue_generated" in corr:
        rev_corr = (corr["revenue_generated"]
                    .drop("revenue_generated")
                    .sort_values(key=abs, ascending=False))
        print("\n[Top Correlations with Revenue Generated]")
        print(rev_corr.round(4).to_string())

        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["#c44e52" if v < 0 else "#4C72B0" for v in rev_corr.values]
        rev_corr.plot(kind="barh", ax=ax, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("Feature Correlation with Revenue Generated")
        ax.set_xlabel("Pearson Correlation Coefficient")
        save_fig("29_revenue_correlation_bars.png")


# ─────────────────────────────────────────────────────
# 12. CONSOLIDATED STATISTICS TABLE
# ─────────────────────────────────────────────────────
def save_summary_stats(df):
    path = os.path.join(REPORTS_DIR, "descriptive_statistics.csv")
    df.describe(include="all").to_csv(path)
    print("  [REPORT] -> " + path)


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  SUPPLY CHAIN DATA ANALYSIS — AUTOMATION PIPELINE")
    print("  Dataset: " + DATA_FILE)
    print("=" * 65)

    df_raw = load_data(DATA_FILE)
    inspect_data(df_raw)
    df = clean_data(df_raw)

    # Save cleaned dataset (never overwrites original)
    df.to_csv(CLEANED_FILE, index=False)
    print("[INFO] Cleaned dataset saved -> " + CLEANED_FILE)

    outlier_analysis(df)
    sales_analysis(df)
    revenue_analysis(df)
    product_analysis(df)
    inventory_analysis(df)
    supplier_analysis(df)
    logistics_analysis(df)
    correlation_analysis(df)
    save_summary_stats(df)

    print("\n" + "=" * 65)
    print("  EDA PIPELINE COMPLETE")
    print("  Charts  -> " + CHARTS_DIR)
    print("  Reports -> " + REPORTS_DIR)
    print("  Cleaned -> " + CLEANED_FILE)
    print("=" * 65)


if __name__ == "__main__":
    main()
