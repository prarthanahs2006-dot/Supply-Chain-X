# Supply Chain Data Analysis — Project Plan

## Project Overview
Perform end-to-end data analysis on a supply chain dataset covering product SKUs
across haircare, skincare, and cosmetics categories. The goal is to uncover
operational inefficiencies, revenue drivers, defect patterns, and logistics
bottlenecks using Python-based automation and machine learning models.

---

## Dataset Summary

| Column | Description |
|---|---|
| Product type | Category (haircare / skincare / cosmetics) |
| SKU | Stock-keeping unit identifier |
| Price | Unit price of the product |
| Availability | Stock availability percentage |
| Number of products sold | Sales volume |
| Revenue generated | Total revenue in monetary units |
| Customer demographics | Target segment (Male / Female / Non-binary / Unknown) |
| Stock levels | Current stock count |
| Lead times | Order-to-delivery time (days) |
| Order quantities | Quantity ordered |
| Shipping times | Time taken for shipping (days) |
| Shipping carriers | Carrier used (A / B / C) |
| Shipping costs | Cost of shipping |
| Supplier name | Supplier ID |
| Location | City of operation |
| Lead time | Manufacturing / procurement lead time |
| Production volumes | Units produced |
| Manufacturing lead time | Days for manufacturing |
| Manufacturing costs | Cost to manufacture |
| Inspection results | Quality check outcome (Pass / Fail / Pending) |
| Defect rates | Percentage of defective units |
| Transportation modes | Mode used (Road / Air / Rail / Sea) |
| Routes | Delivery route (A / B / C) |
| Costs | Total logistics cost |

---

## Project Phases

### Phase 1 — Data Ingestion & Cleaning (`analysis_automation.py`)
- Load CSV dataset
- Inspect shape, dtypes, missing values, duplicates
- Standardise column names (lowercase, underscores)
- Encode categorical columns for modelling
- Generate descriptive statistics
- Export cleaned dataset as `cleaned_supply_chain.csv`

### Phase 2 — Exploratory Data Analysis (EDA) (`analysis_automation.py`)
- Revenue distribution by product type
- Sales volume vs. price scatter
- Defect rates by supplier and product type
- Shipping costs by carrier and transportation mode
- Lead time distribution
- Inspection result breakdown (Pass / Fail / Pending)
- Stock levels vs. availability correlation
- Location-wise revenue heatmap (bar chart)
- Save all charts as PNG files inside `outputs/charts/`

### Phase 3 — Statistical Analysis (`analysis_automation.py`)
- Correlation matrix of all numeric features
- Key correlation findings: revenue vs. price, defect rate vs. costs
- Outlier detection (IQR method) on revenue, costs, defect rates
- Group-by aggregations: revenue, defect rate, lead time by product/supplier/location

### Phase 4 — Predictive Modelling (`analysis_model.py`)
- **Model 1 — Revenue Prediction (Regression)**
  - Target: `Revenue generated`
  - Features: price, availability, order quantities, lead times, manufacturing costs
  - Models: Linear Regression, Random Forest Regressor
  - Metrics: MAE, RMSE, R²
- **Model 2 — Defect Rate Classification**
  - Target: `Inspection results` (Pass / Fail / Pending)
  - Features: manufacturing costs, defect rates, lead time, production volumes
  - Models: Logistic Regression, Random Forest Classifier
  - Metrics: Accuracy, Classification Report, Confusion Matrix
- **Model 3 — Shipping Cost Prediction (Regression)**
  - Target: `Costs` (logistics cost)
  - Features: shipping costs, transportation modes, routes, shipping times
  - Models: Random Forest Regressor
  - Metrics: MAE, RMSE, R²
- Feature importance plots for all models
- Save model outputs to `outputs/models/`

### Phase 5 — Reporting
- All charts and model metrics saved to `outputs/`
- Summary statistics printed to console
- `analysis_automation.py` → full EDA report
- `analysis_model.py` → model training, evaluation, feature importance

---

## Tools & Libraries
- **Python 3.8+**
- `pandas` — data manipulation
- `numpy` — numerical operations
- `matplotlib` / `seaborn` — visualisation
- `scikit-learn` — machine learning models
- `warnings` — suppress non-critical warnings

---

## Deliverables
| File | Purpose |
|---|---|
| `plan.md` | This project plan |
| `README.md` | Setup and usage guide |
| `analysis_automation.py` | EDA + cleaning + statistical analysis |
| `analysis_model.py` | ML models + evaluation |
| `cleaned_supply_chain.csv` | Cleaned dataset (generated) |
| `outputs/charts/*.png` | All EDA visualisations (generated) |
| `outputs/models/*.png` | Model performance plots (generated) |

---

## Success Criteria
1. Zero missing-value errors in cleaned data pipeline
2. EDA covers all major columns with actionable charts
3. Revenue regression achieves R² ≥ 0.60
4. Inspection classification achieves accuracy ≥ 0.60
5. All outputs reproducible with a single script run
