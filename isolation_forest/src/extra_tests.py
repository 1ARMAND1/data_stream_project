import numpy as np
import pandas as pd
from river.drift import ADWIN
from sklearn.metrics import average_precision_score, roc_auc_score
from data import load_dataset
from evaluate import segment_auc
from iforest import train

def run_clean_window(X, y, seed):
    # same as run_retrained, but we use the labels to remove the anomalies before training
    rng = np.random.default_rng(seed)
    first = X[:2048][y[:2048] == 0]
    model = train(first, int(rng.integers(2**31)))
    last = 2048
    scores = []
    n = 0  # number of retrainings
    for i in range(2048, len(X), 100):
        scores.extend(-model.score_samples(X[i:i+100]))
        end = min(i + 100, len(X))
        if end - last >= 2048:
            window = X[end-2048:end][y[end-2048:end] == 0]
            model = train(window, int(rng.integers(2**31)))
            last = end
            n += 1
    return np.array(scores), n


def run_adwin(X, seed):
    # retrain only when ADWIN finds a change in the scores
    rng = np.random.default_rng(seed)
    model = train(X[:2048], int(rng.integers(2**31)))
    adwin= ADWIN()
    change=None  # position of the change
    scores=[]
    n = 0
    for i in range(2048, len(X), 100):
        batch_scores = -model.score_samples(X[i:i+100])
        scores.extend(batch_scores)
        end = min(i + 100, len(X))
        if change is None:
            for s in batch_scores:
                adwin.update(s)
                if adwin.drift_detected:
                    change = end
        # after a change, wait for 2048 new points before training
        elif end - change >= 2048:
            model = train(X[end-2048:end], int(rng.integers(2**31)))
            adwin = ADWIN()
            change = None
            n += 1
    return np.array(scores), n


if __name__ == "__main__":
    X, y = load_dataset("insects", 0)
    labels = y[2048:]
    rows = []
    for seed in range(5):
        scores, n = run_clean_window(X, y, seed)
        rows.append(["clean_window", seed, n, roc_auc_score(labels, scores),
                     average_precision_score(labels, scores)] + segment_auc(labels, scores))
        scores, n = run_adwin(X, seed)
        rows.append(["adwin", seed, n, roc_auc_score(labels, scores),
                     average_precision_score(labels, scores)] + segment_auc(labels, scores))
        print("seed", seed, "done")
    results = pd.DataFrame(rows, columns=["test", "seed", "retrainings", "roc_auc", "ap",
                                          "seg1", "seg2", "seg3", "seg4", "seg5", "seg6"])
    results.to_csv("results/extra_tests.csv", index=False)
    print(results.drop(columns="seed").groupby("test").median().round(3).to_string())
