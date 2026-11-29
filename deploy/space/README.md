---
title: JobGuard
emoji: 🛡️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Fake job posting detector (DistilBERT + TF-IDF)
models:
  - 1Mood/jobguard-models
---

# JobGuard

Paste a job posting and get a fraud risk estimate: high risk, not sure, or low risk, with the
sentences that raised the risk highlighted.

- Models: DistilBERT fine-tuned on job postings, averaged with a TF-IDF + logistic regression
  baseline ([model card](https://huggingface.co/1Mood/jobguard-models)).
- Data: Employment Scam Aegean Dataset (EMSCAD), University of the Aegean, CC0.
- Code: [github.com/BerkeArdaTurk21/jobguard](https://github.com/BerkeArdaTurk21/jobguard)
- Nothing you paste is stored. The score is an estimate, not a verdict.

A Deep Learning course project at Vizja University.
