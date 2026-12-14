"""Официальный CIFAR-100. Проверка архива до чтения pickle."""

import hashlib
import pickle
import tarfile
import urllib.request
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split


def load():
    path = Path("cifar.tar.gz")
    if not path.exists():
        urllib.request.urlretrieve(
            "https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz", path
        )
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "md5").hexdigest()
            != "eb9058c3a382ffc7106e4002c42a8d85"
        ):
            raise ValueError("Неверная контрольная сумма CIFAR-100")
    with tarfile.open(path) as tar:

        def read(name):
            return pickle.load(
                tar.extractfile("cifar-100-python/" + name), encoding="latin1"
            )

        meta = read("meta")
        tr = read("train")
        te = read("test")
    return meta, tr, te


def prepare(data, task):
    meta, tr, te = data
    classes = (
        ["chimpanzee", "man", "beaver"]
        if task == "multi"
        else ["beaver", "dolphin", "seal"]
    )
    fine = [meta["fine_label_names"].index(c) for c in classes]
    coarse = [
        meta["coarse_label_names"].index(c)
        for c in ["large_omnivores_and_herbivores", "people", "aquatic_mammals"]
    ]

    def subset(split):
        f = np.asarray(split["fine_labels"])
        c = np.asarray(split["coarse_labels"])
        x = split["data"].reshape(-1, 3, 32, 32)
        if task == "binary":
            return x, (c == coarse[2]).astype(int)[:, None]
        idx = np.isin(f, fine)
        labels = (f[idx, None] == fine).astype(int)
        if task == "multi":
            labels = np.c_[labels, (c[idx, None] == coarse).astype(int)]
        if task == "category":
            labels = labels.argmax(1)[:, None]
        return x[idx], labels

    x, y = subset(tr)
    train, val = train_test_split(
        np.arange(len(x)),
        test_size=0.2,
        stratify=y[:, 0] if y.shape[1] == 1 else y[:, :3].argmax(1),
        random_state=42,
    )
    return [(x[train], y[train]), (x[val], y[val]), subset(te)]


def downsample(x, size):
    k = 32 // size
    return x.reshape(-1, 3, size, k, size, k).mean((3, 5), dtype=np.float32) / 255
