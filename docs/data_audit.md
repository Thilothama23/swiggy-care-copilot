# Data Audit Report (Part A)

## Raw Shape & Duplicates
- Raw shape: `(4080, 21)`
- Exact duplicate rows removed: `80`
- Unique orders after cleaning: `4000`

## Per-Column Missing Values (Raw)
| Column | Missing Count |
| :--- | :---: |
| `restaurant_rating` | 169 |
| `customer_age` | 195 |

## Refund Rate Snapshot (from `src/data.py` run)
- Weather: `Clear` 9.79%, `Rain` 14.47%
- Payment mode: `UPI` 10.01%, `Wallet` 11.60% (check `Cash on Delivery` and `Card` rows from your full output)

## Cleaning Choices & Justifications
- **Deduplication:** Exact duplicate rows are dropped keeping the first occurrence so each `order_id` appears once.
- **Date parsing:** `order_date` is parsed with explicit format `%d-%m-%Y`.
- **Missing value imputation:** `restaurant_rating` and `customer_age` are imputed with the median because it is robust to skewed distributions and outliers.
- **High-value order flag:** `is_high_value_order` flags outliers by the `1.5 x IQR` rule instead of deleting rows, because high-value orders are real transactions carrying refund-risk signal and must remain in care operations.
- **Ordinal encoding note:** Alphabetical encoding (`Basic`, `Gold`, `Silver`) would be wrong because it does not preserve the monotonic order `Basic < Silver < Gold`.
- **Scaling note:** Feature scaling is deferred to Part B inside the training split to keep the test set honest; cleaning and segmentation statistics computed on all rows are a known simplification.