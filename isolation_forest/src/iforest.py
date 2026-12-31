import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from data import files, load_dataset

def train(X, seed):
    return IsolationForest(n_estimators=32, max_samples=256, random_state=seed).fit(X)

def run_static(X, seed):
    # train once on the first 2048 points
    model = train(X[:2048], seed)
    scores = []
    for i in range(2048, len(X), 100):
        # minus sign: we want a high score for an anomaly
        scores.extend(-model.score_samples(X[i:i+100]))
    return np.array(scores)


def run_retrained(X, seed):
    rng = np.random.default_rng(seed)
    model = train(X[:2048], int(rng.integers(2**31)))
    last = 2048  # position of the last training
    scores = []
    for i in range(2048, len(X), 100):
        # first we score the batch, then we update the model
        scores.extend(-model.score_samples(X[i:i+100]))
        end = min(i + 100, len(X))
        if end - last >= 2048:
            model = train(X[end-2048:end], int(rng.integers(2**31)))
            last = end
    return np.array(scores)


def save_run(method, dataset, seed, y, scores, total):
    path = f"results/scores/{method}__{dataset}__{seed}"
    df = pd.DataFrame({"index": np.arange(2048, len(y)), "label": y[2048:], "score": scores})
    df.to_csv(path + ".csv", index=False)
    with open(path + ".json", "w") as f:
        json.dump({"method": method, "dataset": dataset, "seed": seed, "total": total}, f)

if __name__ == "__main__":
    os.makedirs("results/scores", exist_ok=True)
    for dataset in files:
        for seed in range(5):
            X, y = load_dataset(dataset, seed)
            start = time.perf_counter()
            scores = run_static(X, seed)
            save_run("iforest_static", dataset, seed, y, scores, time.perf_counter() - start)
            start = time.perf_counter()
            scores = run_retrained(X, seed)
            save_run("iforest_periodic", dataset, seed, y, scores, time.perf_counter() - start)
            print(dataset, "seed", seed, "done")
