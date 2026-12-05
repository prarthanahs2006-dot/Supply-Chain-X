# Supply Chain Data Analysis

A complete Python-based data analysis project for supply chain management,
covering exploratory data analysis (EDA), statistical insights, and machine
learning models for revenue prediction, defect classification, and shipping cost estimation.

---

## Project Structure

```
supply chain/
├── supply_chain_data.csv        # Raw dataset
├── plan.md                      # Project plan & phases
├── README.md                    # This file
├── analysis_automation.py       # EDA, cleaning, statistical analysis
├── analysis_model.py            # ML models & evaluation
├── cleaned_supply_chain.csv     # Cleaned dataset (auto-generated)
└── outputs/
    ├── charts/                  # EDA visualisation PNGs
    └── models/                  # Model performance plots
```

---

## Dataset

**File:** `supply_chain_data.csv`  
**Records:** 100 SKUs  
**Product categories:** Haircare, Skincare, Cosmetics  

| Column | Type | Description |
|---|---|---|
| Product type | Categorical | Category of product |
| SKU | String | Unique product identifier |
| Price | Float | Unit selling price |
| Availability | Integer | Stock availability (%) |
| Number of products sold | Integer | Sales volume |
| Revenue generated | Float | Total revenue |
| Customer demographics | Categorical | Target demographic |
| Stock levels | Integer | Current stock units |
| Lead times | Integer | Order lead time (days) |
| Order quantities | Integer | Units ordered |
| Shipping times | Integer | Shipping duration (days) |
| Shipping carriers | Categorical | Carrier A / B / C |
| Shipping costs | Float | Carrier shipping cost |
| Supplier name | Categorical | Supplier identifier |
| Location | Categorical | City (Mumbai/Delhi/Kolkata/etc.) |
| Lead time | Integer | Procurement lead time (days) |
| Production volumes | Integer | Units produced |
| Manufacturing lead time | Integer | Manufacturing duration (days) |
| Manufacturing costs | Float | Cost to manufacture |
| Inspection results | Categorical | Pass / Fail / Pending |
| Defect rates | Float | % defective units |
| Transportation modes | Categorical | Road / Air / Rail / Sea |
| Routes | Categorical | Route A / B / C |
| Costs | Float | Total logistics cost |

---

## Setup

### Requirements

- Python 3.8 or higher
- pip

### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Usage

### Step 1 — Run EDA & Data Cleaning

```bash
python analysis_automation.py
```

**What it does:**
- Loads and cleans `supply_chain_data.csv`
- Prints dataset info, missing values, descriptive statistics
- Generates 10+ EDA charts saved to `outputs/charts/`
- Exports `cleaned_supply_chain.csv`
- Prints correlation matrix and outlier summary

**Output files:**
```
outputs/charts/01_revenue_by_product_type.png
outputs/charts/02_sales_vs_price.png
outputs/charts/03_defect_rates_by_supplier.png
outputs/charts/04_shipping_cost_by_carrier.png
outputs/charts/05_lead_time_distribution.png
outputs/charts/06_inspection_results_pie.png
outputs/charts/07_stock_vs_availability.png
outputs/charts/08_revenue_by_location.png
outputs/charts/09_transportation_mode_costs.png
outputs/charts/10_correlation_heatmap.png
```

### Step 2 — Run ML Models

```bash
python analysis_model.py
```

**What it does:**
- Trains 3 predictive models on the cleaned dataset
- Prints evaluation metrics (MAE, RMSE, R², Accuracy)
- Generates feature importance and confusion matrix plots
- Saves all plots to `outputs/models/`

**Output files:**
```
outputs/models/revenue_model_comparison.png
outputs/models/revenue_feature_importance.png
outputs/models/inspection_confusion_matrix.png
outputs/models/inspection_feature_importance.png
outputs/models/shipping_cost_feature_importance.png
```

---

## Models Summary

### Model 1 — Revenue Prediction (Regression)
- **Target:** Revenue generated  
- **Algorithm:** Linear Regression + Random Forest Regressor  
- **Features:** Price, availability, order quantities, lead times, manufacturing costs  

### Model 2 — Inspection Result Classification
- **Target:** Inspection results (Pass / Fail / Pending)  
- **Algorithm:** Logistic Regression + Random Forest Classifier  
- **Features:** Manufacturing costs, defect rates, lead time, production volumes  

### Model 3 — Shipping / Logistics Cost Prediction (Regression)
- **Target:** Total logistics cost (Costs column)  
- **Algorithm:** Random Forest Regressor  
- **Features:** Shipping costs, transportation modes, routes, shipping times  

---

## Key Insights (from EDA)

- **Skincare** dominates the product mix with the highest number of SKUs
- **Supplier variability** in defect rates is significant — some suppliers consistently produce higher defect rates
- **Air transport** tends to have higher shipping costs compared to Road/Rail
- **Lead times** vary widely, suggesting opportunities for supply chain optimisation
- **Revenue** does not strictly follow price — volume and availability play key roles

---

## Notes

- Run `analysis_automation.py` **before** `analysis_model.py` — the latter depends on `cleaned_supply_chain.csv`
- Output folders (`outputs/charts/` and `outputs/models/`) are created automatically
- All random operations use `random_state=42` for reproducibility

---

## Author

Supply Chain Analytics Project  
Data Analysis using Python | scikit-learn | pandas | seaborn
