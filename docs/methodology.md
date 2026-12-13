# Methodology and validation

## Objective and target
Estimate an illustrative 12-month default probability for fictional independent applicants. Target is a Bernoulli draw from a simulator, not an observed bank default under an approved regulatory definition. The five inputs are available at observation time; identifiers, cohort and label are excluded from features.

## Temporal design
Observation months 0–11 train models; months 24–29 are retrospective development (24–26 model selection, 27–29 sigmoid calibration); months 42–47 are held-out test. Twelve-month gaps prevent training or development labels from requiring outcomes after the next stage starts. Selection and calibration subsets are disjoint; the development stage is retrospective rather than a simulated monthly retraining system. Champion selection uses only development ROC AUC. All model test results are diagnostic, not a basis to reselect the champion.

## Scorecard
Fit quantile bin boundaries and good/bad proportions on training only. Missing values get a dedicated bin; outer boundaries extend to infinity. Add 0.5 to each class count to avoid infinite weights. WOE = ln(good share / bad share), IV = sum((good share − bad share) × WOE). Logistic regression uses WOE values. The scorecard is scaled to 600 points at good:bad odds 50:1 and 20 points per doubling of good:bad odds. Base points include intercept, feature points are −factor × coefficient × WOE. Quantile bins are not constrained to be monotonic; IV is descriptive and not a selection rule. Reported scorecard is uncalibrated.

## Challengers
Random forest with mean imputation; XGBoost and LightGBM handle missing inputs natively. Fixed hyperparameters are illustrative; no exhaustive optimisation. All fit exclusively on training data. Selection metric is ROC AUC, with a fixed illustrative alert threshold 0.15 for precision and recall. No credit approval policy is proposed.

## Calibration and metrics
Fit logistic regression on raw champion log-odds in the calibration subset. Compare raw and calibrated Brier scores, plot quantile reliability curves. ROC AUC measures ranking; Gini = 2 AUC − 1; KS is the two-sample CDF separation between event and non-event scores. Average precision is compared to prevalence. Calibration can worsen on a drifting population; report both, never promise improvement.

## Explainability and stability
Tree SHAP explains the XGBoost challenger on up to 150 held-out records (raw margin scale), not necessarily the champion. WOE tables and additive scorecard points explain the logistic model. Neither implies causality. PSI compares train and test raw champion scores using fixed training quantiles; CSI applies same method to each feature, with explicit missing bin and smoothing. Stability thresholds are context-dependent, not regulatory rules. In-sample train scores can bias PSI; a production monitoring reference should use a mature out-of-sample baseline.

## Limitations
Synthetic data, small holdout, simplistic target and drift, no real-world validation, no protected attributes or fairness audit, no rejection inference, no regulatory approval, no uncertainty intervals, no production monitoring or deployment. The pipeline is not IRB/IFRS 9 compliant or suitable for lending decisions. Future work: monotonic bins, confidence intervals, fairness testing on appropriate lawful data, independent validation and experiment tracking.
