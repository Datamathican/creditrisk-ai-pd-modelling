# Architecture

```mermaid
flowchart LR
 A[Synthetic applicant generator] --> B[Temporal cohorts and maturity gaps]
 B --> C[Training only feature transforms]
 C --> D[WOE logistic and tree challengers]
 D --> E[Development selection]
 E --> F[Independent sigmoid calibration]
 F --> G[Held-out evaluation]
 G --> H[JSON metrics and CSV reports]
 G --> I[ROC and calibration plots]
 D --> J[XGBoost SHAP explanation]
 B --> K[PSI and CSI]
```

Run locally with `python run.py`. GitHub Actions runs tests and the entire pipeline on Linux, archives outputs, and requires no cloud account or secrets. No live service or deployment is included. SQLite-compatible SQL in `sql/` illustrates cohort and score-band checks after importing the generated prediction CSV.
