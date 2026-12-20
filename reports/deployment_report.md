# Deployment Simulation Report

## Summary
- Total orders simulated: 1000
- Model: models/model_v2.pkl
- Threshold: 0.5

## Results
- Average refund probability: 0.3042
- FLAG rate (>=0.5): 0.90%
- High-risk rate (>=0.7): 0.00%
- Auto-approve rate (<0.5): 99.10%

## Policy Applied
- Probability >= 0.7: Auto-reject / manual review
- Probability 0.5 - 0.7: Manual review
- Probability < 0.5: Auto-approve refund

## Recommendation
- If FLAG rate > 30%, review threshold - too many manual reviews.
- If FLAG rate < 5%, check if model is under-flagging.
- Monitor FLAG rate weekly after deployment.
- Keep human-in-the-loop for all FLAG cases.

## Risk Note
See docs/model_risk.md for leakage, drift and fairness risks.
