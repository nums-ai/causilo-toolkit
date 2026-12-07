"""Small saved-score example; no model download or quality claim."""
import numpy as np
import pandas as pd

from . import ProbabilityCalibrator


def main():
    rng = np.random.default_rng(19)
    truth = rng.uniform(.05, .95, 128)
    scores = truth**2 / (truth**2 + (1-truth)**2)
    p = pd.DataFrame({"negative": 1-scores, "positive": scores}, index=range(1000, 1128))
    y = pd.Series(np.where(rng.random(128) < truth, "positive", "negative"), index=p.index)
    fitted = ProbabilityCalibrator().fit(p, y, model_fit_ids=range(500))
    query = pd.DataFrame({"negative": [.8, .2], "positive": [.2, .8]}, index=[2000, 2001])
    print(fitted.transform(query).round(6).to_string())
    print(f"calibration_labels={fitted.n_calibration_labels_}; fallback={fitted.fallback_reason_}")


if __name__ == "__main__":
    main()
