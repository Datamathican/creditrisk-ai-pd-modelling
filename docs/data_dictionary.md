# Data dictionary

| Field | Definition | Role |
|---|---|---|
| applicant_id | Unique synthetic application identifier | Excluded |
| month | Observation cohort, integer 0–47 | Split only |
| utilisation | Fictional used credit / available credit, [0,1] | Feature |
| debt_income | Fictional debt-to-income ratio, [0,1] | Feature |
| prior_missed | Number of simulated historical missed payments | Feature |
| credit_age_months | Simulated credit history duration | Feature |
| income_gbp | Simulated annual income, GBP | Feature |
| default_12m | Simulated subsequent 12-month binary event | Target |

Income and utilisation contain random missing values. No data is obtained from any employer, actual bank or individual. The generator is the source of truth. `test_predictions.csv` contains only synthetic identifiers, cohorts, labels and scores.
