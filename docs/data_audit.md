# Data Audit

## Raw Data
- File: `data/raw/orders.csv`
- Shape: 4080 rows, 21 columns
- Duplicated rows: 80
- Unique orders after dedup: 4000
- Unique customers: 1048
- Target: `refund_requested` = 1 for 427 orders (10.675%)

## Missing Values (Raw)
| Column | Missing |
| --- | --- |
| restaurant_rating | 169 |
| customer_age | 195 |
| All other columns | 0 |

## Dtypes
- `order_date` is text in DD-MM-YYYY form in raw file, converted to datetime in cleaning.
- Numeric columns: order_hour, items_count, order_value_inr, delivery_distance_km, promised_eta_min, actual_delivery_min, restaurant_rating, customer_age, customer_tenure_days, orders_last_90d, avg_order_value_inr, refund_requested
- Categorical columns: order_id, customer_id, city, city_tier, cuisine_category, membership_level, payment_mode, weather

## Cleaning Decisions (`clean_orders`)
- Duplicates: exact duplicate rows removed, first occurrence kept. 4080 -> 4000 rows.
- `order_date`: converted with explicit format `%d-%m-%Y` to real datetime.
- Missing `restaurant_rating`: filled with median. Median is robust to outliers and preserves the typical rating.
- Missing `customer_age`: filled with median. Median is robust to skew and avoids imputing an impossible mean age.
- `is_high_value_order`: IQR outliers of `order_value_inr` flagged, not deleted. IQR flags about 410 orders, far more than the 8 injected extremes. Deleting them would remove valid high-value orders and bias the refund analysis, so they are flagged for modelling instead.
- Result: 4000 rows, 0 missing values, unique `order_id`.

## Feature Engineering (`build_features`)
- Date features: `order_month`, `order_dayofweek`, `is_weekend` (Saturday/Sunday).
- Derived: `delay_min = actual_delivery_min - promised_eta_min`, `delay_ratio = delay_min / promised_eta_min`, `value_per_item = order_value_inr / items_count`.
- `distance_band` bins: [0, 2, 4, 6, 9, 20] with labels 0-2km, 2-4km, 4-6km, 6-9km, 9+km. Every row lands in a band, no missing values.
- `membership_level_code`: Basic=0, Silver=1, Gold=2. Alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which breaks the true order Basic < Silver < Gold, so an explicit ordered mapping is used.
- One-hot: `city_tier`, `cuisine_category`, `payment_mode`, `weather`.
- Retained: `customer_id`, `order_id`, `refund_requested`.
- No scaling in `build_features`. Scaling is done inside modelling on the training part only, which keeps the test set honest.
- Known simplification: cleaning and segmentation statistics in Parts A and B are computed on all rows by design.

## Versions Used
- Python, pandas, numpy versions are listed in `requirements.txt` and `README.md`.