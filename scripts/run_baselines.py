"""Run win-rate baseline and Elo (with K tuned on a within-train chronological slice).

Predictions for the test rows are produced by running each predictor over the full panel in time
order — by construction, the row-i prediction only sees rows < i, so the test predictions are causal.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import summary, calibration_curve
from src.models.baseline import predict_elo, predict_winrate, tune_elo_k

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "clean" / "panel.parquet"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_parquet(PANEL).sort_values(["date", "match_id"]).reset_index(drop=True)
    train = df[df["split"] == "train"].copy()
    test_mask = (df["split"] == "test").to_numpy()

    print("[baselines] tuning Elo K on within-train chronological slice...")
    best_k, k_grid = tune_elo_k(train)
    print(f"[baselines] K grid log-losses: {k_grid}")
    print(f"[baselines] best K = {best_k}")

    p_wr = predict_winrate(df)
    p_elo, _ = predict_elo(df, k=best_k)

    y_test = df.loc[test_mask, "winner_a"].to_numpy()
    p_const = np.full(test_mask.sum(), 0.5)

    results = {
        "constant_0.5": summary(y_test, p_const),
        "winrate": summary(y_test, p_wr[test_mask]),
        "elo": summary(y_test, p_elo[test_mask]),
        "elo_k": best_k,
        "elo_k_grid": k_grid,
    }
    print(json.dumps({k: v for k, v in results.items() if k.endswith("k") is False
                      and k != "elo_k_grid"}, indent=2, default=float))

    # Persist per-row predictions for downstream comparison.
    preds = pd.DataFrame({
        "match_id": df["match_id"],
        "date": df["date"],
        "split": df["split"],
        "winner_a": df["winner_a"],
        "p_winrate": p_wr,
        "p_elo": p_elo,
    })
    preds.to_parquet(OUT_DIR / "preds_baselines.parquet", index=False)
    (OUT_DIR / "metrics_baselines.json").write_text(
        json.dumps(results, indent=2, default=float), encoding="utf-8"
    )

    # Save the calibration curve data for later figures.
    cal = {
        "winrate": [a.tolist() for a in calibration_curve(y_test, p_wr[test_mask])],
        "elo": [a.tolist() for a in calibration_curve(y_test, p_elo[test_mask])],
    }
    (OUT_DIR / "calibration_baselines.json").write_text(
        json.dumps(cal, indent=2, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
