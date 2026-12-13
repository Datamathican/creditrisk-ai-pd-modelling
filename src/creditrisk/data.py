import numpy as np
import pandas as pd

FEATURES = ["utilisation", "debt_income", "prior_missed", "credit_age_months", "income_gbp"]


def simulate(n=12000, seed=42):
    """Independent fictional applicants; label represents a subsequent 12-month event.

    Cohorts represent observation month. Label maturity is enforced by split gaps.
    """
    rng = np.random.default_rng(seed)
    month = rng.integers(0, 48, n)
    util = np.clip(rng.beta(2, 3, n) + 0.003 * month, 0, 1)
    dti = rng.beta(2, 5, n)
    missed = rng.poisson(0.45, n)
    age = rng.integers(3, 180, n)
    income = rng.lognormal(10.5, 0.55, n)
    logit = -4.3 + 3.2*util + 2.4*dti + 0.65*missed - 0.006*age - 0.000004*income + 0.015*month
    prob = 1/(1+np.exp(-logit))
    df = pd.DataFrame(dict(applicant_id=np.arange(n), month=month, utilisation=util,
                           debt_income=dti, prior_missed=missed, credit_age_months=age,
                           income_gbp=income, default_12m=rng.binomial(1, prob)))
    for col in ["income_gbp", "utilisation"]:
        df.loc[rng.random(n)<0.035, col] = np.nan
    return df.sort_values(["month", "applicant_id"]).reset_index(drop=True)


def split(df, train_months=12, calibration_months=6):
    # 12-month gap ensures preceding cohort outcomes have matured.
    cal_start = train_months + 12
    test_start = cal_start + calibration_months + 12
    return (df[df.month < train_months].copy(),
            df[df.month.between(cal_start, cal_start+calibration_months-1)].copy(),
            df[df.month >= test_start].copy())
