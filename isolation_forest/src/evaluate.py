import glob
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

drifts = [51255, 74381, 100944, 142291, 152207]

def segment_auc(y, scores):
    limits=[2048] + drifts + [2048 + len(y)]   # AUC between two drifts, y and scores start at point 2048
    aucs=[]
    for k in range(6):
        start, end =limits[k] - 2048, limits[k+1] - 2048
        aucs.append(roc_auc_score(y[start:end], scores[start:end]))
    return aucs


def rolling_auc(y, scores):
    # AUC on the last 5000 points, every 1000 points
    aucs=[]
    for end in range(5000, len(y) + 1, 1000):
        aucs.append(roc_auc_score(y[end-5000:end], scores[end-5000:end]))
    return aucs


def plot_insects(curves):
    names = {"iforest_static": "Static IForest", "iforest_periodic": "Retrained IForest", "online_iforest": "Online-iForest",
             "comparator": "Streaming IForest"}
    plt.figure(figsize=(8, 3.8))
    for method in curves:
        q1, median, q3 = np.quantile(curves[method], [0.25, 0.5, 0.75], axis=0)
        x = 2048 + 5000 + 1000 * np.arange(len(median))
        plt.plot(x, median, label=names.get(method, method))
        plt.fill_between(x, q1, q3, alpha=0.2)
    for d in drifts:
        plt.axvline(d, color="gray", linestyle=":")
    plt.axhline(0.5, color="lightgray")
    plt.xlabel("Position in the stream (dotted lines = drifts)")
    plt.ylabel("ROC-AUC (last 5,000 points)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/insects_auc.png", dpi=200)

if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    runs, segments, curves = [], [], {}
    # one json file and one csv file for each run
    for path in sorted(glob.glob("results/scores/*.json")):
        with open(path) as f:
            run = json.load(f)
        df = pd.read_csv(path.replace(".json", ".csv"))
        y, scores = df["label"].to_numpy(),df["score"].to_numpy()
        method = run["method"]
        runs.append({"dataset":run["dataset"], "method": method, "seed": run["seed"],
                     "roc_auc":roc_auc_score(y, scores),
                     "ap":average_precision_score(y, scores), "time": run["total"]})
        if run["dataset"] == "insects":
            segments.append([method] + segment_auc(y, scores))
            curves.setdefault(method, []).append(rolling_auc(y, scores))

    runs = pd.DataFrame(runs)
    runs.to_csv("results/all_runs.csv", index=False)

    # median and quartiles over the 5 seeds
    summary=runs.groupby(["dataset", "method"])[["roc_auc", "ap", "time"]].quantile([0.25, 0.5, 0.75])
    summary.to_csv("results/summary.csv")
    print(summary.round(3).to_string())

    segments = pd.DataFrame(segments, columns=["method", "seg1", "seg2", "seg3", "seg4", "seg5", "seg6"])
    segments = segments.groupby("method").median()
    segments.to_csv("results/insects_segments.csv")
    print(segments.round(3).to_string())
    plot_insects(curves)
