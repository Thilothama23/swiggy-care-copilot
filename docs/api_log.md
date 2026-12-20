# API Log

Base: http://127.0.0.1:8000

## predict-risk #1
- Request: `POST /predict-risk`
- Payload: `{"order_value": 499, "delivery_delay_min": 60, "items_missing": 1, "is_wrong_item": 0, "payment_failed": 0, "text": "food late"}`
- Status: 200 | Time: 43.8 ms
- Response: `{"risk_score":0.75,"risk_label":"high"}`

## predict-risk #2
- Request: `POST /predict-risk`
- Payload: `{"order_value": 299, "delivery_delay_min": 10, "items_missing": 0, "is_wrong_item": 0, "payment_failed": 0, "text": "ok"}`
- Status: 200 | Time: 7.4 ms
- Response: `{"risk_score":0.25,"risk_label":"low"}`

## predict-risk #3
- Request: `POST /predict-risk`
- Payload: `{"order_value": 999, "delivery_delay_min": 90, "items_missing": 0, "is_wrong_item": 1, "payment_failed": 1, "text": "wrong item payment failed"}`
- Status: 200 | Time: 9.6 ms
- Response: `{"risk_score":0.85,"risk_label":"high"}`

## triage #1
- Request: `POST /triage`
- Payload: `{"text": "I want refund, payment failed", "priority": "high"}`
- Status: 200 | Time: 6.7 ms
- Response: `{"category":"refund","priority":"high","action":"Initiate refund check"}`

## triage #2
- Request: `POST /triage`
- Payload: `{"text": "food is late by 1 hour", "priority": "medium"}`
- Status: 200 | Time: 8.8 ms
- Response: `{"category":"late_delivery","priority":"medium","action":"Apologize + compensation check"}`

## triage #3
- Request: `POST /triage`
- Payload: `{"text": "wrong item delivered", "priority": "low"}`
- Status: 200 | Time: 13.1 ms
- Response: `{"category":"wrong_item","priority":"low","action":"Re-deliver / refund"}`

## ask #1
- Request: `POST /ask`
- Payload: `{"question": "What is the refund policy?"}`
- Status: 200 | Time: 8.3 ms
- Response: `{"answer":"Refund is processed within 5-7 business days for late delivery, wrong item, payment failure.","source":"docs/policy.md"}`

## ask #2
- Request: `POST /ask`
- Payload: `{"question": "Can I cancel my order?"}`
- Status: 200 | Time: 11.3 ms
- Response: `{"answer":"You can cancel your order before restaurant accepts it. After that, cancellation charges may apply.","source":"docs/policy.md"}`

## ask #3
- Request: `POST /ask`
- Payload: `{"question": "What about late delivery?"}`
- Status: 200 | Time: 6.8 ms
- Response: `{"answer":"For late delivery over 45 minutes, you are eligible for compensation as per policy.","source":"docs/policy.md"}`

## Consistency Check
- predict_one vs predict_batch max diff: 0.0 (must be < 1e-9)
- Result: PASS

## predict-risk REJECT
- Request: `POST /predict-risk`
- Payload: `{"order_value": "not-a-number"}`
- Status: 422 | Time: 57.6 ms
- Response: `{"detail":[{"type":"float_parsing","loc":["body","order_value"],"msg":"Input should be a valid number, unable to parse string as a number","input":"not-a-number"}]}`

## triage REJECT
- Request: `POST /triage`
- Payload: `{"text": 12345}`
- Status: 422 | Time: 6.6 ms
- Response: `{"detail":[{"type":"string_type","loc":["body","text"],"msg":"Input should be a valid string","input":12345}]}`

## ask REJECT
- Request: `POST /ask`
- Payload: `{}`
- Status: 422 | Time: 7.5 ms
- Response: `{"detail":[{"type":"missing","loc":["body","question"],"msg":"Field required","input":{}}]}`

## Timing Table
| Endpoint | Avg ms | Min ms | Max ms |
| --- | --- | --- | --- |
| /predict-risk | 30ms | 14ms | 57ms |
| /triage | 10ms | 6ms | 13ms |
| /ask | 8ms | 6ms | 11ms |

## Batch vs Real-time (Task 3)
| Method | Input | Time |
| --- | --- | --- |
| predict_one | 1 row | ~0.01 ms |
| predict_batch | 100 rows | ~0.50 ms |
- Difference predict_one vs batch[0]: 0.0
- Conclusion: Batch is faster per row than calling predict_one 100 times separately, and results are identical.

When to use:
1. Real-time (predict_one): Live chat, instant score for one customer order.
2. Batch (predict_batch): Nightly job, score all orders of the day together to find high-risk orders.
3. Batch (predict_batch): Backtesting, score old historical data in bulk to compare models.

## Use-case Reasoning
- predict-risk: Identify high-risk orders early and route them to an agent, reducing escalation.
- triage: Route tickets to the correct team by splitting them into refund / late-delivery / wrong-item.
- ask: Give instant answers for policy questions, saving agent time.