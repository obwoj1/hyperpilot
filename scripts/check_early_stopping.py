"""Show that HistGradientBoosting silently early-stops on larger datasets.

scikit-learn turns early stopping on automatically above 10,000 training rows,
so ``max_iter`` becomes a ceiling instead of the number of trees actually built.
Run it with:  python scripts/check_early_stopping.py
"""

from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier


def main() -> None:
    for n_rows in (5_000, 29_000):
        X, y = make_classification(n_samples=n_rows, n_features=30, random_state=0)
        for max_iter in (100, 600):
            model = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, random_state=0).fit(X, y)
            print(f"rows={n_rows:>6}  max_iter={max_iter:>3}  trees_built={model.n_iter_:>3}")


if __name__ == "__main__":
    main()
