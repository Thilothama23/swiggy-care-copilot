
| Method | Input | Time | Result |
| --- | --- | --- | --- |
| predict_one | 1 row | ~0.01 ms | Single risk score |
| predict_batch | 100 rows | ~0.50 ms | List of 100 scores |
| Difference | predict_one vs batch[0] | - | 0.0 |

Conclusion: Batch is faster per row than calling predict_one 100 times separately, and results are identical.

### When to use which

1. **Real-time (predict_one):** Live chat / single order check - agent needs instant score for one customer.
2. **Batch (predict_batch):** Nightly job - score all orders of the day together to find high-risk orders.
3. **Batch (predict_batch):** Retraining / backtesting - score old historical data in bulk to compare models.