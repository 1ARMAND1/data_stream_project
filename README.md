# Isolation Forests on Data Streams

Final project, Data Stream Processing, January 2027.
Jérôme Lin, Armand Ouchidari, Kaïs Djeddou

An Isolation Forest is built once. If the data change over time (concept drift), it can become outdated. We compare four ways of handling this, starting from the paper [Online Isolation Forest](https://github.com/ineveLoppiliF/Online-Isolation-Forest) (Leveni et al., ICML 2024).

| Method | When does it learn? | What does it remember? | Code |
|---|---|---|---|
| Static IForest | Only at the start | The first 2,048 points | `isolation_forest/src/iforest.py` |
| Retrained IForest | About every 2,048 points | The last 2,048 points | `isolation_forest/src/iforest.py` |
| Online-iForest (ICML 2024) | At each batch of 100 points | The last 2,048 points | `data_stream_online_forest_.ipynb` |
| Streaming IForest (PAKDD 2025) | At random, less and less often | A random sample of all the past | `isolation_forest/src/comparator.py` |

## Results

Median ROC-AUC / average precision (AP) over 5 seeds. The best AUC of each row is in bold.

| Dataset | Static | Retrained | Online-iForest | Streaming |
|---|---|---|---|---|
| Shuttle | **0.997** / 0.978 | 0.996 / 0.961 | 0.991 / 0.932 | 0.996 / 0.966 |
| ForestCover | **0.891** / 0.054 | 0.858 / 0.047 | 0.812 / 0.050 | 0.836 / 0.039 |
| Mammography | **0.866** / 0.182 | 0.844 / 0.192 | 0.817 / 0.172 | 0.859 / 0.196 |
| Annthyroid | 0.805 / 0.325 | 0.812 / 0.285 | 0.675 / 0.159 | **0.820** / 0.331 |
| Satellite | **0.723** / 0.660 | 0.712 / 0.659 | 0.635 / 0.609 | 0.704 / 0.639 |
| INSECTS (5 drifts) | 0.738 / 0.112 | 0.710 / 0.097 | 0.732 / 0.131 | **0.752** / 0.114 |

Median ROC-AUC on each part of INSECTS, between two drifts:

| Segment | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Static | 0.760 | 0.393 | **0.831** | 0.446 | **0.874** | 0.755 |
| Retrained | 0.792 | 0.605 | 0.729 | 0.658 | 0.663 | 0.735 |
| Online-iForest | **0.851** | **0.623** | 0.754 | **0.736** | 0.690 | **0.809** |
| Streaming | 0.766 | 0.513 | 0.823 | 0.588 | 0.847 | 0.742 |

![ROC-AUC over time on INSECTS](figures/insects_auc.png)

- **Without drift**, the static version has the best AUC on four of the five datasets. Updating the model does not help much here.
- **With drifts**, the static version falls below 0.5 (worse than random) on segments 2 and 4. Online-iForest has the best AUC on four of the six segments.
- **On the whole INSECTS stream**, the AUCs are close and we only have five seeds, so we cannot name a best method.

## Installation

You need **two Python environments**, because `isolation_forest/requirements.txt` pins pandas 3 and CapyMOA needs pandas 2. Run all the commands from the root of the repository. The two environments were checked with Python 3.13.

**1. Main environment**, for the data, Isolation Forest and the evaluation:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r isolation_forest/requirements.txt
```

**2. CapyMOA environment**, only for Streaming IForest. It also needs Java (see [CapyMOA](https://github.com/adaptive-machine-learning/CapyMOA)):

```bash
python -m venv .venv-capymoa
source .venv-capymoa/bin/activate  # Windows: .venv-capymoa\Scripts\activate
pip install capymoa==0.15.1
```

Online-iForest runs on Google Colab, so it needs no local installation.

## Reproduce the results

`isolation_forest/src/evaluate.py` rebuilds the tables and the figure **only from the files in `results/scores/`**. Run every method before it, otherwise the missing methods disappear from the tables.

**1. Download the datasets** (main environment)

```bash
python isolation_forest/src/data.py
```

**2. Static and Retrained IForest** (main environment, a few minutes)

```bash
python isolation_forest/src/iforest.py
```

**3. Streaming IForest** (CapyMOA environment)

```bash
python isolation_forest/src/comparator.py       # quick test: Shuttle, seed 0
python isolation_forest/src/comparator.py all   # 6 datasets, 5 seeds: about 30 minutes on our computer
```

**4. Online-iForest** (Google Colab)

Open `data_stream_online_forest_.ipynb` in Colab and run all the cells. The notebook clones this repository and the authors' code itself. Its scores are in `data_stream_project/results/scores/` on Colab. Download the files whose names start with `online_iforest_` and put them in your local `results/scores/` folder before the next step.

**5. Tables and figure** (main environment)

```bash
python isolation_forest/src/evaluate.py
```

**6. Extra tests on INSECTS** (main environment, optional)

```bash
python isolation_forest/src/extra_tests.py
```

## Repository

```
├── isolation_forest/
│   ├── src/
│   │   ├── data.py          download and load the datasets
│   │   ├── iforest.py       static and retrained Isolation Forest
│   │   ├── comparator.py    Streaming Isolation Forest (CapyMOA)
│   │   ├── evaluate.py      AUC, AP, time, segments and figure
│   │   └── extra_tests.py   training without anomalies, ADWIN
│   └── requirements.txt     main environment
├── data_stream_online_forest_.ipynb   Online-iForest, paper reproduction, window tests
└── figures/                 AUC over time on INSECTS
```

`data/` and `results/` are not in the repository because the score files are too big. The scripts create them again.

## Datasets

All the files come from the [repository of the Online-iForest authors](https://github.com/ineveLoppiliF/Online-Isolation-Forest).

| Dataset | Points | Features | Anomalies | Drift |
|---|---|---|---|---|
| Shuttle | 49,097 | 9 | 7.15% | No |
| ForestCover | 286,048 | 10 | 0.96% | No |
| Mammography | 11,183 | 6 | 2.32% | No |
| Annthyroid | 7,200 | 6 | 7.42% | No |
| Satellite | 6,435 | 36 | 31.64% | No |
| INSECTS | 212,514 | 33 | 5.51% | 5 drifts |

INSECTS keeps its original order. The others are shuffled with the seed.

## Protocol

- Seeds 0 to 4.
- The first 2,048 points are a warm-up and are not evaluated.
- Then batches of 100 points: **score first, learn after**.
- A high score means anomaly.
- The four methods never use the labels to learn. Only one extra test does, to understand the results.
- All methods use 32 trees. Isolation Forest and Streaming IForest use 256 points per tree. Online-iForest uses a window of 2,048 points and η = 32.

The paper reproduction in the notebook is separate: it follows the authors' order, learn first and score after.

**Execution times:** the Online-iForest times come from Colab and the others from a personal computer, so they cannot be compared.

## Add a method

Write two files per run in `results/scores/`, then run `isolation_forest/src/evaluate.py`:

- `method__dataset__seed.csv` with the columns `index`, `label` and `score`
- `method__dataset__seed.json` with `method`, `dataset`, `seed` and `total` (time in seconds)

## Who did what

- **Jérôme Lin:** static and retrained Isolation Forest, evaluation code, training without anomalies, ADWIN.
- **Armand Ouchidari:** Online-iForest, paper reproduction, window size and dynamic window tests.
- **Kaïs Djeddou:** Streaming Isolation Forest, introduction and state of the art.

## References

- F. Leveni et al. *Online Isolation Forest.* ICML, 2024. [Code](https://github.com/ineveLoppiliF/Online-Isolation-Forest)
- J. J. Liu et al. *Streaming Isolation Forest.* PAKDD, 2025. [CapyMOA implementation](https://capymoa.org/api/modules/capymoa.anomaly.StreamingIsolationForest.html)
- F. T. Liu, K. M. Ting, Z.-H. Zhou. *Isolation Forest.* ICDM, 2008.

The full list is in the report.
