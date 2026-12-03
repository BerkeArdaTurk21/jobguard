# PR-AUC with 95% bootstrap intervals

2000 resamples by group (seed 42). Descriptive only: saved scores are reused and nothing is chosen, so the test set is still used once.

| Scorer | Validation PR-AUC [95% CI] | Test PR-AUC [95% CI] |
|---|---|---|
| tfidf_logreg | 0.6757 [0.4746, 0.8662] | 0.5947 [0.4417, 0.7166] |
| distilbert | 0.7128 [0.5175, 0.8978] | 0.6036 [0.4674, 0.7292] |
| average | 0.7436 [0.5674, 0.9094] | 0.6301 [0.4756, 0.7569] |

Paired difference (same resamples for both scorers):

| Difference | Validation 95% CI | Test 95% CI |
|---|---|---|
| average - tfidf_logreg | [-0.001, 0.1718] (97% > 0) | [-0.0194, 0.1128] (91% > 0) |
| average - distilbert | [-0.018, 0.082] (89% > 0) | [-0.0631, 0.0915] (75% > 0) |
