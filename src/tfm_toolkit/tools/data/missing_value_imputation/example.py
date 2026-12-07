"""Impute a mixed table with training-only context."""
import argparse
import pandas as pd
from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from . import MissingValueImputer


class DemoBackend:
    """Median/mode sanity baseline; no model quality claim."""
    def __init__(self, task):
        self.task = task

    def prepare(self, X, y):
        value = y.median() if self.task == 'regression' else y.mode().iloc[0]
        return lambda query: pd.Series(value, index=query.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['demo', 'causilo'], default='demo')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    def factory(task):
        backend = DemoBackend(task) if args.backend == 'demo' else Causilo(task, device=args.device)
        return Predictor(backend=backend)
    train = pd.DataFrame({'amount': [1., 2., 3., 4.], 'group': ['a', 'b', 'a', 'b']})
    query = pd.DataFrame({'amount': [None, 3.], 'group': ['a', None]})
    print(MissingValueImputer(factory).fit(train).transform(query).to_string(index=False))


if __name__ == '__main__':
    main()
