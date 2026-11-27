# Raw Retail Sales Data Audit Report

- **Source Dataset**: `C:\Users\SANTHOSH PANDI M\.gemini\antigravity\scratch\data-cleaning-viz\data\raw\raw_retail_sales.csv`
- **Shape**: **1,500 rows × 10 columns**
- **Exact Duplicate Rows**: **90** (6.00%)
- **Duplicate `transaction_id` Entries**: **90** (6.00%)
- **Invalid Non-Positive `quantity` (`<= 0`)**: **35** rows

## 1. Schema, Data Types & Missingness

| Column | Pandas Dtype | Non-Null Count | Null Count | Null % |
| :--- | :--- | ---: | ---: | ---: |
| `transaction_id` | `str` | 1,500 | 0 | 0.00% |
| `order_date` | `str` | 1,489 | 11 | 0.73% |
| `customer_id` | `str` | 1,377 | 123 | 8.20% |
| `category` | `str` | 1,500 | 0 | 0.00% |
| `sub_category` | `str` | 1,500 | 0 | 0.00% |
| `region` | `str` | 1,500 | 0 | 0.00% |
| `payment_method` | `str` | 1,500 | 0 | 0.00% |
| `quantity` | `int64` | 1,500 | 0 | 0.00% |
| `unit_price` | `float64` | 1,382 | 118 | 7.87% |
| `discount_pct` | `float64` | 1,376 | 124 | 8.27% |

> **Note**: Under default `pd.read_csv()` parsing, `"N/A"` strings in `order_date` are read as `NaN`; inspecting raw text reveals **57** total unparseable dates (897 `YYYY-MM-DD`-shaped, 562 `DD/MM/YYYY`-shaped, and 41 non-date strings).

## 2. Categorical Consistency Audit

| Column | Raw Unique Values | Canonical Unique Values | Sample Dirty Variants |
| :--- | ---: | ---: | :--- |
| `category` | 36 | 6 | `' BEAUTY & PERSONAL CARE '`, `' BOOKS & STATIONERY '`, `' CLOTHING '`, `' ELECTRONICS '`, `' HOME & KITCHEN '`, `' SPORTS & OUTDOORS '` |
| `sub_category` | 27 | 27 | _None_ |
| `region` | 30 | 5 | `' CENTRAL '`, `' EAST '`, `' NORTH '`, `' SOUTH '`, `' WEST '`, `'CENTRAL'` |
| `payment_method` | 6 | 6 | `'Cash on Delivery'`, `'UPI'` |

## 3. Numeric Distributions & 1.5× IQR Outlier Bounds

| Column | Count | Min | Q1 | Median | Q3 | Max | IQR | Lower Bound (`Q1 - 1.5*IQR`) | Upper Bound (`Q3 + 1.5*IQR`) | Lower Outliers | Upper Outliers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `quantity` | 1,500 | -5.00 | 1.00 | 2.00 | 4.00 | 1,200.00 | 3.00 | -3.50 | 8.50 | 12 | 48 |
| `unit_price` | 1,382 | 8.64 | 49.44 | 99.82 | 194.79 | 99,802.05 | 145.35 | -168.58 | 412.81 | 0 | 138 |
| `discount_pct` | 1,376 | 0.00 | 0.00 | 10.00 | 15.00 | 30.00 | 15.00 | -22.50 | 37.50 | 0 | 0 |
