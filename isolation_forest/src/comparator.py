import os
import sys
import time
import numpy as np
from capymoa.anomaly import StreamingIsolationForest
from capymoa.core import Instance
from capymoa.stream import NumpyStream
from data import load_dataset
from iforest import save_run


def make_schema(X):
    # CapyMOA needs a description of the features
    # the labels [0, 1] are placeholders, not the real labels
    return NumpyStream(X[:2], np.array([0, 1])).get_schema()


def run_comparator(X, seed):
    schema = make_schema(X)
    model = StreamingIsolationForest(schema=schema, window_size=256, n_trees=32, seed=seed)

    # warm-up: learn the first 2048 points, one by one
    for x in X[:2048]:
        model.train(Instance.from_array(schema, x))

    scores = []
    for i in range(2048, len(X), 100):
        batch = X[i:i+100]
        # first we score the whole batch (a high score means anomaly)
        for x in batch:
            scores.append(model.score_instance(Instance.from_array(schema, x)))
        # then we update the model with the same points
        for x in batch:
            model.train(Instance.from_array(schema, x))
    return np.array(scores)


if __name__ == "__main__":
    os.makedirs("results/scores", exist_ok=True)

    if "all" in sys.argv:
        datasets = ["shuttle", "insects", "mammography", "annthyroid", "satellite", "forestcover"]
        seeds = range(5)
    else:
        # quick test: one dataset, one seed
        datasets, seeds = ["shuttle"], [0]

    for dataset in datasets:
        for seed in seeds:
            X, y = load_dataset(dataset, seed)
            start = time.perf_counter()
            scores = run_comparator(X, seed)
            total = time.perf_counter() - start
            save_run("comparator", dataset, seed, y, scores, total)
            print(dataset, "seed", seed, "done in", round(total), "s", flush=True)
