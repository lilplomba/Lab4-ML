"""Лабораторная работа 4. Сравнение классификаторов."""

import os

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    BaggingClassifier,
    HistGradientBoostingClassifier,
)
import torch
from torch import nn
from dataset import load, prepare, downsample

out = Path("results")
out.mkdir(exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(42)
results = []
history = []
search = []


def decode(scores, threshold=0.5):
    if task == "binary":
        return (scores >= threshold).astype(int).reshape(-1, 1)
    groups = [scores[:, :3]]
    if task == "multi":
        groups.append(scores[:, 3:])
    return np.column_stack([a.argmax(1) for a in groups])


def truth(y):
    return y if task in ["binary", "category"] else decode(y)


def assess(y, scores):
    if task == "binary":
        p, r, t = precision_recall_curve(y.ravel(), scores.ravel())
        f = 2 * p * r / (p + r + 1e-12)
        i = f[:-1].argmax()
        return f[i], t[i]
    return np.mean(np.all(truth(y) == decode(scores), axis=1)), 0.5


def record(name, scores, threshold, setting, count=0):
    a = truth(test_y)
    b = decode(scores, threshold)
    acc = (a == b).all(1).mean()
    avg = "binary" if task == "binary" else "macro"
    extra = [
        fn(a[:, 0], b[:, 0], average=avg, zero_division=0)
        for fn in (precision_score, recall_score, f1_score)
    ]
    results.append(
        [
            task,
            name,
            acc,
            *extra,
            (a[:, 0] == b[:, 0]).mean(),
            (a[:, 1] == b[:, 1]).mean() if task == "multi" else None,
            count,
            str(setting),
            threshold if task == "binary" else None,
        ]
    )
    np.savez_compressed(out / f"{task}_{name}.npz", actual=a, pred=b, scores=scores)
    print(task, name, round(acc, 4), flush=True)


def classic():
    features = [
        downsample(a, 4 if task == "binary" else 8).reshape(len(a), -1)
        for a, b in parts
    ]
    sc = StandardScaler().fit(features[0])
    x, v, q = map(sc.transform, features)
    binary = task == "binary"
    methods = {
        "KNN": [
            KNeighborsClassifier(k, algorithm="brute", weights="distance")
            for k in [5, 17]
        ],
        "SVM": [
            LinearSVC(C=c, dual=False, max_iter=3000, random_state=42)
            for c in [0.01, 1]
        ],
        "Tree": [
            DecisionTreeClassifier(max_depth=d, min_samples_leaf=4, random_state=42)
            for d in [6, 14]
        ],
        "Forest": [
            RandomForestClassifier(n_estimators=35, max_depth=d, random_state=42)
            for d in [8, 16]
        ],
        "Bagging": [
            BaggingClassifier(
                DecisionTreeClassifier(max_depth=d),
                n_estimators=12,
                max_samples=0.55,
                random_state=42,
            )
            for d in [5, 10]
        ],
        "Boost": [
            HistGradientBoostingClassifier(
                max_iter=45, max_leaf_nodes=l, early_stopping=False, random_state=42
            )
            for l in [7, 20]
        ],
    }
    for name, models in methods.items():
        best = -1
        for model in models:
            multi = train_y.shape[1] > 1
            clf = MultiOutputClassifier(model) if multi else model
            clf.fit(x, train_y if multi else train_y.ravel())

            def predict(fitted, u):
                def score(m):
                    return (
                        m.decision_function(u) if name == "SVM" else m.predict_proba(u)
                    )

                if multi:
                    return np.column_stack(
                        [
                            score(m) if name == "SVM" else score(m)[:, 1]
                            for m in fitted.estimators_
                        ]
                    )
                a = score(fitted)
                return a[:, 1] if binary and a.ndim == 2 else a

            val, thr = assess(val_y, predict(clf, v))
            config = str(model).replace("\n", " ")
            search.append([task, name, config, val])
            if val > best:
                best, chosen, cut, params = val, clf, thr, config
        record(name, predict(chosen, q), cut, params)


def network(index, outputs):
    if index == 1:
        layers = [
            nn.Conv2d(3, 12, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(12 * 8 * 8, outputs),
        ]
    elif index == 2:
        layers = [
            nn.Conv2d(3, 12, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(12, 24, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, outputs),
        ]
    else:
        layers = []
        for a, b in [(3, 12), (12, 24)]:
            layers.extend(
                [
                    nn.Conv2d(a, b, 3, padding=1, bias=False),
                    nn.BatchNorm2d(b),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        layers.extend([nn.Flatten(), nn.Linear(24 * 4 * 4, outputs)])
    return nn.Sequential(*layers)


def networks():
    xx, vv, qq = [torch.from_numpy(downsample(a, 16)) for a, b in parts]
    mean = xx.mean((0, 2, 3), keepdim=True)
    sd = xx.std((0, 2, 3), keepdim=True)
    xx, vv, qq = [(u - mean) / sd for u in (xx, vv, qq)]

    def target(y):
        return torch.LongTensor(y[:, 0]) if task == "category" else torch.FloatTensor(y)

    yy, vy = map(target, [train_y, val_y])
    if task == "binary":
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([19.0]))
    elif task == "multi":
        loss = nn.BCEWithLogitsLoss()
    else:
        loss = nn.CrossEntropyLoss()
    for i in [1, 2, 3]:
        torch.manual_seed(42)
        name = "CNN" + str(i)
        net = network(i, dict(binary=1, category=3, onehot=3, multi=6)[task])
        optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
        best = -1
        for epoch in range(1, 7 if task == "binary" else 21):
            net.train()
            for idx in torch.randperm(len(xx)).split(256 if task == "binary" else 64):
                optimizer.zero_grad()
                loss(net(xx[idx]), yy[idx]).backward()
                optimizer.step()
            net.eval()
            with torch.no_grad():

                def forward(u):
                    return torch.cat([net(batch) for batch in u.split(256)])

                tr = forward(xx)
                va = forward(vv)
                score, thr = assess(val_y, va.numpy())

                def acc(logits, y):
                    return np.mean((decode(logits.numpy(), thr) == truth(y)).all(1))

                history.append(
                    [
                        task,
                        name,
                        epoch,
                        loss(tr, yy).item(),
                        loss(va, vy).item(),
                        acc(tr, train_y),
                        acc(va, val_y),
                        score,
                    ]
                )
                if score > best:
                    best, cut, stop = score, thr, epoch
                    state = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(state)
        torch.save(
            dict(state=state, mean=mean, sd=sd, threshold=float(cut)),
            out / f"{task}_{name}.pt",
        )
        with torch.no_grad():
            record(
                name,
                forward(qq).numpy(),
                cut,
                f"epoch={stop}",
                sum(p.numel() for p in net.parameters()),
            )


if __name__ == "__main__":
    data = load()
    for task in ["category", "onehot", "multi", "binary"]:
        parts = prepare(data, task)
        train_y, val_y, test_y = [b for a, b in parts]
        networks()
        classic()
        for filename, rows, cols in [
            (
                "scores",
                results,
                "task model Accuracy Precision Recall F1 FineAccuracy CoarseAccuracy Parameters Config Threshold",
            ),
            (
                "history",
                history,
                "task model epoch train_loss val_loss train_acc val_acc val_score",
            ),
            ("search", search, "task model config val_score"),
        ]:
            pd.DataFrame(rows, columns=cols.split()).to_csv(
                out / (filename + ".csv"), index=False
            )
    from charts import build

    build()
