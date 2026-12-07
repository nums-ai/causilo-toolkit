"""Run a small, exact original-column regression explanation offline."""

import pandas as pd

from . import ExactShapley


def predict(rows: pd.DataFrame) -> pd.Series:
    return 2 * rows["x"] + 3 * (rows["category"] == "high").astype(float)


def main() -> None:
    background = pd.DataFrame({"x": [0., 1., 2., 3.],
                               "category": pd.Categorical(["low", "high", "low", "high"])})
    query = background.iloc[[3]]
    result = ExactShapley(predict, background).explain(query)
    print(result.values)
    print(f"baseline={result.baseline:.6f} prediction={result.prediction:.6f} residual={result.residual:.3g}")


if __name__ == "__main__":
    main()
