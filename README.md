# CreditRisk AI
### Probability of Default Modelling · Explainable AI · Model Validation

[![CI](https://github.com/Datamathican/creditrisk-ai-pd-modelling/actions/workflows/ci.yml/badge.svg)](https://github.com/Datamathican/creditrisk-ai-pd-modelling/actions/workflows/ci.yml)

**An educational credit-risk modelling and validation pipeline, from synthetic applicant cohorts to interpretable scorecards and challenger models.**

> Uses entirely synthetic data. Not a real bank model, a production service, a regulatory PD estimate or a credit decision system. Developed with AI assistance; review and reproduce the implementation before representing it in interviews.

[Interview guide](INTERVIEW_GUIDE.md) · [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) · [Data dictionary](docs/data_dictionary.md) · [Sample metrics](reports/metrics.json)

## Business problem
How can a model development team estimate illustrative 12-month default risk, compare transparent and nonlinear models, validate them across time, and assess probability calibration and population drift?

| Capability | Implementation |
|---|---|
| Credit scorecard | Training-only WOE/IV, logistic regression, additive points |
| ML challengers | Random forest, XGBoost, LightGBM |
| Temporal validation | Independent applicant cohorts, 12-month label maturity gaps |
| Selection & calibration | Development AUC selection; disjoint calibration subset; sigmoid calibration |
| Evaluation | ROC AUC, Gini, KS, average precision, Brier, precision, recall |
| Explainability | WOE scorecard and tree SHAP for XGBoost challenger |
| Stability | Score PSI and feature CSI using fixed reference bins |
| Engineering | Seeded generation, config, SQL checks, pytest, GitHub Actions |

## Architecture

```mermaid
flowchart LR
 A[Synthetic applicant data] --> B[Temporal cohort split]
 B --> C[WOE scorecard + challengers]
 C --> D[Development model selection]
 D --> E[Sigmoid calibration]
 E --> F[Held-out evaluation]
 F --> G[Metrics and validation reports]
 C --> H[SHAP and scorecard]
 B --> I[PSI and CSI]
```

## Reproduced sample results

The committed sample is from the default 12,000-applicant simulation, seed 42, run locally on Python 3.13.5. Maturity-gap cohorts are intentionally excluded; training has 3,019 rows, development 1,548, and held-out test 1,450. The model is selected by the first development sub-cohort, not the test set.

| Model | Selection ROC AUC | Test ROC AUC |
|---|---:|---:|
| WOE logistic (selected) | 0.6846 | 0.7148 |
| Random forest | 0.6689 | 0.7171 |
| XGBoost | 0.6788 | 0.7115 |
| LightGBM | 0.6508 | 0.6817 |

The forest happens to have slightly higher test AUC. We retain the scorecard because selection was made before examining test labels. Test metrics are diagnostic only.

| Calibrated champion — held-out metric | Value |
|---|---:|
| ROC AUC | 0.7148 |
| Gini | 0.4295 |
| KS | 0.3383 |
| Average precision | 0.3912 |
| Event prevalence | 19.72% |
| Brier score (raw → calibrated) | 0.1536 → 0.1429 |
| Precision / recall at illustrative 15% threshold | 29.71% / 71.68% |
| Raw champion PSI (train vs test) | 0.1365 |

![Actual held-out ROC and calibration plots](reports/validation.png)

![Actual XGBoost challenger SHAP importance](reports/shap_importance.png)

The simulator determines the relationships and drift. These figures are not evidence of real-world lending suitability. See the [methodology](docs/methodology.md) for limits of the stability and validation design. The SHAP chart explains the XGBoost challenger, not the selected logistic model.

## Run locally

Python 3.11–3.13 (local verification used 3.13.5). No external dataset, secret, paid API or cloud account is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python run.py --output outputs
```

Windows PowerShell: use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` instead of the first two commands. LightGBM on macOS may require the OpenMP runtime (`brew install libomp`).

Outputs include `metrics.json`, `woe_bins.csv`, `scorecard_points.csv`, `test_predictions.csv`, ROC/calibration plots, and SHAP importance CSV/PNG. `reports/` contains the actual sample outputs; `outputs/` is ignored. Platform-level numerical differences are possible.

## Repository structure

```text
src/creditrisk/       simulation, WOE, metrics and modelling pipeline
configs/              experiment configuration
sql/                  example cohort and score-band validation queries
notebooks/            guided sample-result exploration
reports/              actual sample metrics, plots, scorecard and predictions
assets/               chart index
tests/               unit and integration tests
docs/                architecture, methodology, data dictionary, limitations
INTERVIEW_GUIDE.md   interview questions and practical exercises
.github/workflows/   CI, tests, sample-run artifact upload
```

## Testing & CI

Seven automated tests passed locally on Python 3.13.5, including an end-to-end pipeline run, WOE handling, maturity gaps, known-answer metrics and stability. CI is configured to run the test suite and full pipeline on GitHub-hosted Linux using Python 3.11 and 3.13. GitHub-hosted results are not yet verified; the badge will reflect actual runs after publication. No live deployment is included.

## Further work

Monotonic supervised binning, bootstrap uncertainty intervals, hyperparameter tuning on independent development data, experiment tracking with MLflow, realistic fairness assessment on lawful data, independent model validation and model monitoring. These are proposed extensions, not implemented capabilities.

## License
MIT. All example data is generated and fictional. No employer data or proprietary rules are included.
