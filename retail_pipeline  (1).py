import hashlib
import logging
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

INPUT_PATH  = Path("/mnt/user-data/uploads/USECASE_-_Data_Engineering.xlsx")
OUTPUT_PATH = Path("/mnt/user-data/outputs/ABC_Retail_Cleaned_KPIs.xlsx")

# 1. DATA INGESTION

log.info("STEP 1 – DATA INGESTION")
product_dim = pd.read_excel(INPUT_PATH, sheet_name="product_details")
retail1     = pd.read_excel(INPUT_PATH, sheet_name="retail_data1")
retail2     = pd.read_excel(INPUT_PATH, sheet_name="retail_data2")
log.info("product_details: %d rows | retail_data1: %d rows | retail_data2: %d rows",
         len(product_dim), len(retail1), len(retail2))

# 2. DATA QUALITY SNAPSHOT

log.info("STEP 2 – DATA QUALITY SNAPSHOT")
for name, df in [("retail_data1", retail1), ("retail_data2", retail2)]:
    nulls = df.isnull().sum()[df.isnull().sum() > 0]
    log.info("[%s] nulls: %s", name, nulls.to_dict())
    log.info("[%s] qty<=0: %d | dup tx_ids: %d",
             name, (df["quantity"] <= 0).sum(), df.duplicated("transaction_id").sum())

# 3. COMBINE & DEDUPLICATE

log.info("STEP 3 – COMBINE & DEDUPLICATE")
retail1["source"] = "retail_data1"
retail2["source"] = "retail_data2"
raw = pd.concat([retail1, retail2], ignore_index=True)
log.info("Combined: %d rows", len(raw))

# Keep 'successful' over 'failed' for same transaction_id
raw["_sk"] = raw["payment_status"].apply(lambda s: 0 if str(s).strip().lower() == "successful" else 1)
df = (raw.sort_values(["transaction_id", "_sk"])
        .drop_duplicates("transaction_id", keep="first")
        .drop(columns="_sk")
        .copy())
log.info("After dedup: %d rows (removed %d)", len(df), len(raw) - len(df))

# 4. DATE STANDARDISATION

log.info("STEP 4 – DATE STANDARDISATION")

def parse_date(val):
    if pd.isna(val):
        return pd.NaT
    # Already a datetime (from openpyxl)
    if isinstance(val, pd.Timestamp) or hasattr(val, 'year'):
        return pd.Timestamp(val)
    # String dates like '02-19-2026'
    val_str = str(val).strip()
    for fmt in ("%m-%d-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return pd.to_datetime(val_str, format=fmt)
        except ValueError:
            continue
    return pd.NaT

df["transaction_date"] = df["transaction_date"].apply(parse_date)
log.info("Null dates after parsing: %d", df["transaction_date"].isna().sum())


# 5. CATEGORY STANDARDISATION

log.info("STEP 5 – CATEGORY STANDARDISATION")
CATEGORY_MAP = {
    "electronics": "Electronics", "elec": "Electronics",
    "clothing": "Clothing", "cloth": "Clothing",
    "furniture": "Furniture", "furn": "Furniture",
    "home appliances": "Home Appliances", "home": "Home Appliances",
}
df["category"] = df["category"].str.strip().str.lower().map(CATEGORY_MAP).fillna("Unknown")


# 6. PRODUCT NAME STANDARDISATION

PRODUCT_NAME_MAP = {
    "laptop": "Laptop", "phone": "Phone", "shirt": "Shirt", "shoes": "Shoes",
    "tv": "TV", "sofa": "Sofa", "dining table": "Dining Table",
    "mixer grinder": "Mixer Grinder", "refrigerator": "Refrigerator",
    "microwave": "Microwave",
}
df["product_name"] = df["product_name"].str.strip().str.lower().map(PRODUCT_NAME_MAP).fillna(df["product_name"].str.strip().str.title())

# Standardise purchase_location
df["purchase_location"] = df["purchase_location"].str.strip().str.lower()

# ---------------------------------------------------------------------------
# 7. PRICE IMPUTATION FROM DIMENSION TABLE
# ---------------------------------------------------------------------------
log.info("STEP 7 – PRICE IMPUTATION")
price_map = product_dim.set_index("product_id")["price"].to_dict()
missing_before = df["price"].isna().sum()
df["price"] = df.apply(
    lambda r: price_map.get(r["product_id"], r["price"]) if pd.isna(r["price"]) else r["price"],
    axis=1,
)
log.info("Prices imputed: %d | Still missing: %d", missing_before - df["price"].isna().sum(), df["price"].isna().sum())


# 8. REMOVE INVALID RECORDS

log.info("STEP 8 – REMOVE INVALID RECORDS")
before = len(df)
df = df[df["quantity"] > 0].copy()
log.info("Removed %d rows with qty<=0", before - len(df)); before = len(df)
df = df[df["payment_status"].str.strip().str.lower() == "successful"].copy()
log.info("Removed %d non-successful", before - len(df)); before = len(df)
df = df[df["price"].notna()].copy()
log.info("Removed %d missing-price rows", before - len(df))
log.info("CLEAN RECORDS: %d", len(df))

# 9. PII MASKING (SHA-256)

log.info("STEP 9 – PII MASKING")
sha = lambda v: hashlib.sha256(str(v).strip().encode()).hexdigest() if pd.notna(v) else "MASKED_NULL"
df["email_masked"] = df["email"].apply(sha)
df["phone_masked"]  = df["phone"].apply(sha)
df.drop(columns=["email", "phone"], inplace=True)

# 10. DIMENSION ENRICHMENT

dim = product_dim.rename(columns={"product_name": "dim_product_name",
                                   "category": "dim_category",
                                   "price": "standard_price"})
df = df.merge(dim[["product_id", "dim_product_name", "dim_category", "standard_price"]],
              on="product_id", how="left")
df["category"]     = df["dim_category"].fillna(df["category"])
df["product_name"] = df["dim_product_name"].fillna(df["product_name"])
df.drop(columns=["dim_category", "dim_product_name"], inplace=True)

# 11. REVENUE & DERIVED COLUMNS

df["revenue"]  = (df["price"] * df["quantity"] * (1 - df["discount"])).round(2)
df["year"]     = df["transaction_date"].dt.year
df["month"]    = df["transaction_date"].dt.month
df["quarter"]  = df["transaction_date"].dt.quarter
df["discount_tier"] = pd.cut(df["discount"], bins=[-0.001, 0.1, 0.2, 0.3, 0.401],
                              labels=["0-10%", "11-20%", "21-30%", "31-40%"])

# 12. KPI AGGREGATION

log.info("STEP 12 – KPI AGGREGATION")
total_revenue   = df["revenue"].sum()
total_orders    = df["transaction_id"].nunique()
total_customers = df["customer_id"].nunique()
avg_order_value = total_revenue / total_orders

log.info("Total Revenue    : ₹%s", f"{total_revenue:,.0f}")
log.info("Total Orders     : %s",  f"{total_orders:,}")
log.info("Unique Customers : %s",  f"{total_customers:,}")
log.info("Avg Order Value  : ₹%s", f"{avg_order_value:,.2f}")

kpi_summary = pd.DataFrame({
    "KPI"  : ["Total Revenue (INR)", "Total Orders", "Unique Customers", "Avg Order Value (INR)"],
    "Value": [f"₹{total_revenue:,.0f}", f"{total_orders:,}", f"{total_customers:,}", f"₹{avg_order_value:,.2f}"],
})

def agg_revenue(df, group_col, alias=None):
    g = df.groupby(group_col)["revenue"].agg(total_revenue_inr="sum", order_count="count")
    g["revenue_share_pct"] = (g["total_revenue_inr"] / total_revenue * 100).round(2)
    g = g.sort_values("total_revenue_inr", ascending=False).reset_index()
    if alias:
        g.rename(columns={group_col: alias}, inplace=True)
    return g

rev_by_category = agg_revenue(df, "category")
rev_by_city     = agg_revenue(df, "city")
rev_by_product  = agg_revenue(df, "product_name", "product")
rev_by_channel  = agg_revenue(df, "purchase_location", "channel")
rev_by_payment  = agg_revenue(df, "payment_method")

monthly_trend = (
    df.groupby(["year", "month"])["revenue"].sum().reset_index()
    .sort_values(["year", "month"])
    .assign(year_month=lambda x: x["year"].astype(str) + "-" + x["month"].astype(str).str.zfill(2))
    .rename(columns={"revenue": "monthly_revenue"})
)

top_customers = (
    df.groupby(["customer_id", "customer_name"])["revenue"].sum()
    .sort_values(ascending=False).head(10).reset_index()
    .rename(columns={"revenue": "total_revenue_inr"})
)

log.info("Revenue by Category:\n%s", rev_by_category.to_string(index=False))
log.info("Revenue by City:\n%s",     rev_by_city.to_string(index=False))

# 13. EXPORT

log.info("STEP 13 – EXPORT to %s", OUTPUT_PATH)
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

output_cols = [
    "transaction_id", "customer_id", "customer_name",
    "product_id", "product_name", "category",
    "purchase_location", "city", "transaction_date",
    "year", "month", "quarter",
    "quantity", "price", "standard_price", "discount", "discount_tier",
    "payment_method", "payment_status", "revenue",
    "source", "email_masked", "phone_masked",
]
df_final = df[output_cols].copy()

with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
    df_final.to_excel(writer, sheet_name="Cleaned_Dataset",         index=False)
    kpi_summary.to_excel(writer, sheet_name="KPI_Summary",          index=False)
    rev_by_category.to_excel(writer, sheet_name="Revenue_Category", index=False)
    rev_by_city.to_excel(writer, sheet_name="Revenue_City",         index=False)
    rev_by_product.to_excel(writer, sheet_name="Revenue_Product",   index=False)
    rev_by_channel.to_excel(writer, sheet_name="Revenue_Channel",   index=False)
    rev_by_payment.to_excel(writer, sheet_name="Revenue_Payment",   index=False)
    monthly_trend.to_excel(writer, sheet_name="Monthly_Trend",      index=False)
    top_customers.to_excel(writer, sheet_name="Top10_Customers",    index=False)

log.info("PIPELINE COMPLETE ✓  Final dataset: %d rows", len(df_final))
