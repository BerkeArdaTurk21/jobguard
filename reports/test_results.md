# Test-set results (evaluated once)

2345 postings, 104 fake. Models, scorer and thresholds were all chosen on validation before this run.

| Scorer | PR-AUC | ROC-AUC | Precision @0.5 | Recall @0.5 | F1 @0.5 |
|---|---|---|---|---|---|
| tfidf_logreg | 0.5947 | 0.9333 | 0.6489 | 0.5865 | 0.6162 |
| distilbert | 0.6036 | 0.9464 | 0.7458 | 0.4231 | 0.5399 |
| average | 0.6301 | 0.9412 | 0.7419 | 0.4423 | 0.5542 |

App scorer (average) with the validation thresholds (low 0.125, high 0.443):

| Zone | Postings | Share | Fakes | Share of all fakes |
|---|---|---|---|---|
| low_risk | 1960 | 83.6% | 16 | 15.4% |
| not_sure | 317 | 13.5% | 37 | 35.6% |
| high_risk | 68 | 2.9% | 51 | 49.0% |

- Precision in the high-risk zone: 0.75 (target on validation: 0.80).
- Share of fakes above the low-risk threshold: 84.6% (target on validation: 85%).
