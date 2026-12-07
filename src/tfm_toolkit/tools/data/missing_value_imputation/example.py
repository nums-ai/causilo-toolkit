"""Impute a mixed table with training-only context."""
import argparse
import pandas as pd
from . import MissingValueImputer
from .runtime import BACKENDS, make_predictor




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=BACKENDS, default='demo')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    def factory(task):
        return make_predictor(args.backend, task, device=args.device)
    train = pd.DataFrame({'amount': [1., 2., 3., 4.], 'group': ['a', 'b', 'a', 'b']})
    query = pd.DataFrame({'amount': [None, 3.], 'group': ['a', None]})
    print(MissingValueImputer(factory).fit(train).transform(query).to_string(index=False))


if __name__ == '__main__':
    main()
