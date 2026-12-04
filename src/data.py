import numpy as np

from config import DATA_DIR, TEST, TRAIN, VAL


def load(partitions):
    files = [np.load(DATA_DIR / f"{name}.npz") for name in partitions]
    X = np.concatenate([f["X"] for f in files])
    y = np.concatenate([f["y"] for f in files])
    return X, y


def load_splits():
    return load(TRAIN), load(VAL), load(TEST)


def standardize(X, mean, std, median):
    X = np.where(np.isnan(X), median, X)  # missing value replaced with training median
    return ((X - mean) / std).astype(np.float32)


def load_standardized_splits():
    """Used by both RF and LSTM. Train, validation and test data, each parameter standardised with training-set statistics only."""
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()
    mean = np.nanmean(X_train, axis=(0, 1))
    std = np.nanstd(X_train, axis=(0, 1)) + 1e-8
    median = np.nanmedian(X_train, axis=(0, 1))
    X_train = standardize(X_train, mean, std, median)
    X_val = standardize(X_val, mean, std, median)
    X_test = standardize(X_test, mean, std, median)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def load_labels(partitions):
    """Only the labels y, without loading the measurements X."""
    return np.concatenate([np.load(DATA_DIR / f"{name}.npz")["y"] for name in partitions])


def calc_pos_weight(y):
    """M/X weight that balances the two classes: num of non-M/X instances / num of M/X instances."""
    return float((y == 0).sum() / (y == 1).sum())
