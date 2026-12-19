# Transaction monitoring, AML reporting and model risk
Sources: India Prevention of Money-laundering (Maintenance of Records) Rules and FIU-IND guidance; US Bank Secrecy Act SAR rules (FinCEN); US Federal Reserve / OCC Supervisory Guidance on Model Risk Management (SR 11-7).

## Suspicious transaction reports in India
Reporting entities in India such as banks must file a Suspicious Transaction Report (STR) with the Financial Intelligence Unit - India (FIU-IND) within 7 working days of concluding that a transaction or attempted transaction is suspicious. Cash transactions above set limits are reported separately in Cash Transaction Reports.

## Suspicious activity reports in the US
US banks file a Suspicious Activity Report (SAR) with FinCEN, generally within 30 calendar days of first detecting facts that may justify a filing; if no suspect is identified, this can extend to 60 days. The customer must not be told that a SAR was filed.

## Alerts from fraud-scoring models
Scores from an anomaly or fraud model are alerts, not decisions. A high-risk alert should be reviewed by an investigator, who records the evidence considered and the decision taken, so that every outcome can be audited later. Holding high-risk alerts for human review before blocking or reporting is standard practice.

## Model risk management (SR 11-7)
Banks must manage the risk of models that are wrong or misused. SR 11-7 asks for sound development and documentation, independent validation with effective challenge, ongoing monitoring of performance and drift, and governance that sets limits on how a model may be used. Machine-learning and LLM components fall under the same expectations: their outputs need validation, monitoring and human oversight.
