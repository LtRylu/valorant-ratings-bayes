"""Phase 1 baselines: win-rate (per-team) and Elo with chronological prediction.

Both predictors are causal — they only see matches that happened *strictly before* the prediction
target. The win-rate baseline ignores opponent identity; Elo updates after each map.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def predict_winrate(df: pd.DataFrame, prior_strength: float = 5.0) -> np.ndarray:
    """For each row, predict P(team A wins) = team_a's pre-row win rate / sum of both teams'.

    A Beta(prior_strength/2, prior_strength/2) prior is used to avoid 0/1 estimates for cold teams.
    Predictions are made causally: stats are accumulated row-by-row in chronological order.
    """
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    wins: dict[str, int] = {}
    games: dict[str, int] = {}
    p = np.zeros(len(df))
    half = prior_strength / 2.0
    for i, row in df.iterrows():
        a, b = row["team_a"], row["team_b"]
        wa = (wins.get(a, 0) + half) / (games.get(a, 0) + prior_strength)
        wb = (wins.get(b, 0) + half) / (games.get(b, 0) + prior_strength)
        denom = wa + wb
        p[i] = wa / denom if denom > 0 else 0.5
        wins[a] = wins.get(a, 0) + int(row["winner_a"])
        wins[b] = wins.get(b, 0) + int(not row["winner_a"])
        games[a] = games.get(a, 0) + 1
        games[b] = games.get(b, 0) + 1
    return p


def predict_elo(df: pd.DataFrame, k: float = 24.0, init: float = 1500.0,
                scale: float = 400.0) -> tuple[np.ndarray, dict[str, float]]:
    """Standard Elo over map outcomes. Returns (predictions, final_ratings)."""
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    rating: dict[str, float] = {}
    p = np.zeros(len(df))
    for i, row in df.iterrows():
        a, b = row["team_a"], row["team_b"]
        ra = rating.get(a, init)
        rb = rating.get(b, init)
        ea = 1.0 / (1.0 + 10 ** ((rb - ra) / scale))
        p[i] = ea
        outcome_a = 1.0 if row["winner_a"] else 0.0
        rating[a] = ra + k * (outcome_a - ea)
        rating[b] = rb + k * ((1.0 - outcome_a) - (1.0 - ea))
    return p, rating


def tune_elo_k(df_train: pd.DataFrame, val_frac: float = 0.25,
               grid=(8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 96)) -> tuple[float, list[tuple[float, float]]]:
    """Pick K by chronological holdout *within* the training set. Returns (best_K, [(K, log_loss)])."""
    from src.metrics import log_loss
    df_train = df_train.sort_values(["date", "match_id"]).reset_index(drop=True)
    cut = int(len(df_train) * (1 - val_frac))
    val_idx = np.arange(cut, len(df_train))
    results: list[tuple[float, float]] = []
    for k in grid:
        preds, _ = predict_elo(df_train, k=float(k))
        ll = log_loss(df_train["winner_a"].to_numpy()[val_idx], preds[val_idx])
        results.append((float(k), ll))
    best_k = min(results, key=lambda x: x[1])[0]
    return best_k, results
