-- SQLite example: import outputs/test_predictions.csv as test_predictions first.
SELECT month, COUNT(*) AS applicants, AVG(default_12m) AS event_rate,
       AVG(calibrated_pd) AS mean_pd
FROM test_predictions GROUP BY month ORDER BY month;

WITH bands AS (
  SELECT *, CASE WHEN calibrated_pd < 0.1 THEN 'low'
                 WHEN calibrated_pd < 0.25 THEN 'medium' ELSE 'high' END AS risk_band
  FROM test_predictions
)
SELECT risk_band, COUNT(*) AS applicants, AVG(default_12m) AS event_rate,
       AVG(calibrated_pd) AS predicted_rate
FROM bands GROUP BY risk_band;

SELECT applicant_id, COUNT(*) AS duplicate_count
FROM test_predictions GROUP BY applicant_id HAVING COUNT(*) > 1;
