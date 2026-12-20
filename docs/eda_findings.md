# EDA Findings

## (a) Five-Number Summary

| Column | Min | Q1 | Median | Q3 | Max |
| --- | --- | --- | --- | --- | --- |
| order_value_inr | 95 | 244.75 | 312.0 | 430.0 | 8874 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 |
| actual_delivery_min | 13 | 39.0 | 49.0 | 59.0 | 290 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 |

Most skewed: `order_value_inr`. Its maximum (8874) is far above its median (312) because of a long right tail from a few very high values, including the 8 injected outliers.

## (b) Outliers by 1.5 x IQR Rule

Lower fence = Q1 - 1.5 * IQR, Upper fence = Q3 + 1.5 * IQR.

| Column | Outliers |
| --- | --- |
| order_value_inr | 421 |
| delivery_distance_km | 106 |
| actual_delivery_min | 108 |
| restaurant_rating | 13 |

## (c) Correlation with refund_requested (sorted by absolute value)

| Column | Correlation |
| --- | --- |
| refund_requested | 1.000000 |
| actual_delivery_min | 0.334324 |
| restaurant_rating | -0.120365 |
| order_hour | 0.076916 |
| items_count | 0.051157 |
| orders_last_90d | -0.033670 |
| avg_order_value_inr | 0.033371 |
| delivery_distance_km | 0.019707 |
| promised_eta_min | 0.017014 |
| customer_tenure_days | -0.015389 |
| customer_age | -0.006183 |
| order_value_inr | 0.000405 |

## (d) Refund Rate (%)

### By city_tier
| city_tier | Refund Rate % |
| --- | --- |
| Metro | 10.06 |
| Tier-2 | 13.13 |

### By payment_mode
| payment_mode | Refund Rate % |
| --- | --- |
| Card | 10.95 |
| Cash on Delivery | 12.07 |
| UPI | 10.02 |
| Wallet | 11.48 |

### By weather
| weather | Refund Rate % |
| --- | --- |
| Clear | 9.79 |
| Rain | 14.47 |