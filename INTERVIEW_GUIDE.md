# Interview guide — CreditRisk AI

## 60-second introduction (adapt after reproducing the code)
I developed an educational, AI-assisted credit risk modelling exercise using synthetic applicant cohorts. The project compares a WOE logistic scorecard against random forest, XGBoost and LightGBM. It separates training, model selection, calibration and held-out evaluation, with 12-month maturity gaps between stages. I evaluate ranking, calibration, alert precision/recall and population stability, and report explainability and limitations. The aim is to demonstrate model development and validation methodology, not real lending performance.

## Questions and answers

1. **What is PD?** Probability of default over a specified horizon, conditional on information at observation time. Here the horizon is 12 months; the label is simulated, not a regulatory default definition.
2. **Why logistic regression?** It models log-odds linearly, is interpretable, computationally efficient and a strong baseline. WOE transformations allow binned nonlinear effects. Trees can capture interactions but increase governance complexity.
3. **What are WOE and IV?** WOE is ln(good share/bad share) within a bin. IV sums the product of share differences and WOE. Both are fit on training only; smoothing avoids infinite logs. High IV can reflect leakage rather than a useful legitimate feature.
4. **How is a scorecard constructed?** Convert log bad odds into points: score = offset − factor × log bad odds, factor = PDO/ln(2). With 20 PDO and 600 at 50:1 good odds, each WOE feature contributes additive points; intercept supplies base points.
5. **What is Gini?** 2 × ROC AUC − 1 for binary ranking; AUC 0.5 corresponds to Gini 0. It says nothing about calibration.
6. **What is KS?** Maximum distance between empirical score CDFs of events and non-events. It summarises separation, not the correct business threshold.
7. **Why average precision?** It summarises precision-recall performance and is informative with imbalanced classes; compare to event prevalence. Accuracy may hide failure on rare events.
8. **How do you avoid leakage?** Exclude the target, IDs and time from feature inputs, fit transforms only on training, avoid random split, keep the test cohort separate, and allow label maturity. Audit each feature for point-in-time availability.
9. **Why hold out calibration data?** Using training or test labels to calibrate can bias evaluation. Fit sigmoid calibration on a separate development subset, evaluate on untouched test data.
10. **What is Brier score?** Mean squared difference between probability and binary outcome. Lower is better for a fixed evaluation sample; report prevalence and calibration plots too.
11. **How does XGBoost differ from random forest?** Forest averages independently fitted randomised trees; boosting sequentially improves residual gradients. Both model nonlinearities; boosting can be sensitive to tuning.
12. **What does SHAP show?** Feature contributions relative to a background expectation. Here tree SHAP explains the XGBoost raw margin, not the calibrated champion. It does not establish causality.
13. **PSI vs CSI?** PSI measures distribution movement of scores; CSI measures feature movement using the same formula. Reference bins must stay fixed. Both depend on binning, smoothing and sample sizes.
14. **What if calibration worsens?** Report the result, investigate drift and uncertainty, evaluate independent recalibration and business impact; do not hide it or tune against test labels.
15. **How would you choose a threshold?** Define costs, intervention capacity and error tolerance, optimise on development data, validate on held-out data. The fixed 15% in this exercise is illustrative only.
16. **Is this an IRB or IFRS 9 model?** No. Regulatory models require policy-aligned defaults, appropriate data, governance, validation and applicable framework-specific adjustments. This is an educational prototype.
17. **What would independent validation include?** Data lineage, target definition, conceptual soundness, implementation replication, calibration, stability, sensitivity, subgroup performance, limitations and governance approvals.
18. **How would you monitor production?** Track data quality, score distribution, feature drift, realised outcomes after maturity, calibration and operational metrics, with alerts and controlled rollback. None is deployed here.
19. **Why not claim fairness?** There are no real applicants or protected attributes. A meaningful audit needs lawful relevant data, clearly chosen group metrics and consideration of selection effects.
20. **How do you demonstrate reproducibility?** Fixed seed, dependency versions, configuration, automated tests, CI artifacts and committed example results. Rerun and compare results, acknowledging platform variation.

## Hands-on tasks before an interview
- Run the pipeline and explain why the selected model won on development rather than test data.
- Modify the simulator drift or missingness and compare the results, using a new experiment rather than retuning the original held-out test.
- Recalculate WOE and IV for one bin manually; reproduce the scorecard points for an applicant.
- Explain the test ROC, Brier score and SHAP plot, including which model SHAP explains.
- Run tests and inspect the CI artifact; explain any failed checks rather than claiming success.
- Explain how this differs from your actual work, and disclose AI assistance honestly.
