import os
import urllib.request
import numpy as np
import pandas as pd

# datasets from the Online-iForest repository
url="https://media.githubusercontent.com/media/ineveLoppiliF/Online-Isolation-Forest/main/datasets/"
files = {
    "shuttle": "stationary/ifor/Shuttle.csv",
    "forestcover": "stationary/ifor/ForestCover.csv",
    "mammography": "stationary/ifor/Mammography.csv",
    "annthyroid": "stationary/ifor/Annthyroid.csv",
    "satellite": "stationary/ifor/Satellite.csv",
    "insects": "non-stationary/kqt/insects_ae-aegypti-female_cx-quinq-male_ae-albopictus-male.csv",
}

def load_dataset(name, seed):
    df=pd.read_csv(f"data/{name}.csv")
    X=df.iloc[:, 1:-1].to_numpy()  # remove the id and the label
    y=df.iloc[:, -1].to_numpy().astype(int)

    # insects has drifts, so we keep its order
    if name != "insects":
        order = np.random.default_rng(seed).permutation(len(X))
        X, y = X[order], y[order]
    return X, y

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for name in files:
        if not os.path.exists(f"data/{name}.csv"):
            urllib.request.urlretrieve(url + files[name], f"data/{name}.csv")
        X, y = load_dataset(name, 0)
        print(name, X.shape, round(100 * y.mean(), 2), "% anomalies")
