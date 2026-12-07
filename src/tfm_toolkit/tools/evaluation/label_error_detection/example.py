"""Small planted fixture; no model-quality or real-error claim."""
import numpy as np
import pandas as pd

from . import OOFProbabilities, rank_label_errors, review_budget


def main():
    y = pd.Series(["a", "b", "a", "b"])
    # Fixture probabilities stand in for a saved OOF cache.
    oof = OOFProbabilities(("r0", "r1", "r2", "r3"), ("a", "b"),
                           np.array([[.95, .05], [.1, .9], [.05, .95], [.05, .95]]),
                           (0, 1, 0, 1))
    queue = rank_label_errors(y, oof, row_ids=oof.row_ids)
    print(queue.head(review_budget(len(y))).to_string(index=False))


if __name__ == "__main__":
    main()
