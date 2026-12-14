---
title: MailGuard
emoji: 🛡️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Phishing, Nigerian fraud and CEO fraud email detection
---

# MailGuard — AI-Powered Email Security

Paste an email (English or Turkish) to get an overall threat score, the attack type (Phishing, Nigerian Fraud, CEO Fraud) and explained warning flags.

- English emails: DistilBERT + TF-IDF/LinearSVC ensemble, CEO Fraud Random Forest, Enron-graph Isolation Forest.
- Turkish emails: rule-based analysis.
- Runs on a free CPU: the first request after start-up is slower while the models load.

Source code, results and known limitations: https://github.com/Ebrudx/mailguard
