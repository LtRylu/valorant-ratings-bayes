"""Common evaluation metrics: log loss, Brier, expected calibration error, calibration curves."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1.0 - EPS)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = clip(np.asarray(p, dtype=np.float64))
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) >= 0.5) == np.asarray(y).astype(bool)))


def calibration_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10):
    """Returns (bin_centers, empirical, predicted_mean, counts) for a reliability diagram."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    centers, emp, pred, n = [], [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            centers.append((bins[b] + bins[b + 1]) / 2)
            emp.append(float(y[mask].mean()))
            pred.append(float(p[mask].mean()))
            n.append(int(mask.sum()))
    return np.array(centers), np.array(emp), np.array(pred), np.array(n)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error — weighted gap between predicted and empirical per bin."""
    centers, emp, pred, counts = calibration_curve(y, p, n_bins=n_bins)
    if counts.sum() == 0:
        return float("nan")
    weights = counts / counts.sum()
    return float(np.sum(weights * np.abs(emp - pred)))


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "accuracy": accuracy(y, p),
        "ece": ece(y, p),
        "n": int(len(y)),
    }
