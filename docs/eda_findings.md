# EDA Findings (Part A)

## (a) Five-Number Summary & Skewness
- Skewness values from the run: `order_value_inr` is `12.342`, `delivery_distance_km` is `1.059`, `restaurant_rating` is `-0.139` (paste the exact `min`, `Q1`, `median`, `Q3`, `max` for all four columns from your run here).
- Most skewed column: `order_value_inr` is the most skewed because of the right-tail injected high-value orders (`4,500`–`9,000` INR) and customer order-value spread.

## (b) Outliers (1.5 x IQR Rule)
| Column | Outlier Count |
| :--- | :---: |
| `order_value_inr` | 421 |
| `delivery_distance_km` | 106 |
| `actual_delivery_min` | 108 |
| `restaurant_rating` | 13 |

## (c) Correlation with `refund_requested` (Sorted by |r|)
| Feature | Correlation |
| :--- | :---: |
| `actual_delivery_min` | 0.3343 |
| `restaurant_rating` | -0.1204 |
| `order_hour` | 0.0769 |
| `items_count` | 0.0512 |
| `orders_last_90d` | -0.0337 |
| `avg_order_value_inr` | 0.0334 |
| `delivery_distance_km` | 0.0197 |
| `promised_eta_min` | 0.0170 |
| `customer_tenure_days` | -0.0154 |
| `customer_age` | -0.0062 |
| `order_value_inr` | 0.0004 |

## (d) Refund Rate (%) by Group
- By `city_tier`: paste exact percentages from your run.
- By `payment_mode`: `UPI` 10.01%, `Wallet` 11.60% (paste remaining rows from your run).
- By `weather`: `Clear` 9.79%, `Rain` 14.47%.