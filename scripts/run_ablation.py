"""Phase 5 — assemble the ablation table across all six models.

Reads the per-row predictions saved by each phase script, builds a single comparison frame, and
writes results/ablation.json + figures.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import summary, calibration_curve

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PANEL = ROOT / "data" / "clean" / "panel.parquet"

MODELS = [
    ("constant", None),
    ("winrate",  "preds_baselines.parquet"),
    ("elo",      "preds_baselines.parquet"),
    ("flat_bt",  "preds_flat_bt.parquet"),
    ("hier_map", "preds_hier_map.parquet"),
    ("hier_full","preds_hier_full.parquet"),
]
PRED_COL = {
    "winrate":  "p_winrate",
    "elo":      "p_elo",
    "flat_bt":  "p_flat_bt",
    "hier_map": "p_hier_map",
    "hier_full":"p_hier_full",
}


def load_predictions() -> pd.DataFrame:
    """Build a single dataframe with one column per model's predicted probability."""
    panel = pd.read_parquet(PANEL)[
        ["match_id", "date", "split", "winner_a", "team_a", "team_b",
         "map", "team_a_region", "team_b_region", "cross_regional", "tier"]
    ].copy()
    panel = panel.sort_values(["date", "match_id"]).reset_index(drop=True)
    out = panel.copy()
    out["p_constant"] = 0.5
    for name, fn in MODELS:
        if fn is None:
            continue
        path = RESULTS / fn
        df = pd.read_parquet(path).sort_values(["date", "match_id"]).reset_index(drop=True)
        col = PRED_COL[name]
        if len(df) != len(out):
            # Some prediction files only cover non-empty maps; align on (match_id, map).
            out = out.merge(
                df[["match_id", "map", col]],
                on=["match_id", "map"], how="left",
            )
        else:
            out[col] = df[col].to_numpy()
    return out


def evaluate_split(df: pd.DataFrame, mask: np.ndarray, label: str) -> list[dict]:
    rows = []
    y = df.loc[mask, "winner_a"].to_numpy()
    if len(y) == 0:
        return rows
    rows.append({"slice": label, "n": int(len(y)), "model": "constant",
                 **summary(y, np.full(len(y), 0.5))})
    for name, _ in MODELS:
        if name == "constant":
            continue
        col = PRED_COL[name]
        p = df.loc[mask, col].to_numpy()
        rows.append({"slice": label, "n": int(len(y)), "model": name, **summary(y, p)})
    return rows


def main() -> None:
    df = load_predictions()
    test = df["split"] == "test"
    print(f"Loaded {len(df)} rows, {int(test.sum())} test rows")

    # Headline: aggregate test metrics.
    train = df["split"] == "train"
    rows: list[dict] = []
    rows += evaluate_split(df, test.to_numpy(), "test_all")
    rows += evaluate_split(df, (test & ~df["cross_regional"]).to_numpy(), "test_within_region")
    rows += evaluate_split(df, (test & (df["tier"] == "VCT_Regional")).to_numpy(), "test_VCT_Regional")
    # Cross-regional matches all sit in the train slice (LOCK//IN was Feb-March 2023, before the
    # late-May test cut). We therefore evaluate them held-in-style to assess whether the
    # hierarchical structure improves predictions on cross-regional play specifically.
    rows += evaluate_split(df, (train & df["cross_regional"]).to_numpy(), "train_cross_regional")
    rows += evaluate_split(df, (train & (df["tier"] == "VCT_Intl")).to_numpy(), "train_VCT_Intl")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "ablation.csv", index=False)
    print("\n=== Ablation ===")
    pivot = table.pivot_table(index="model", columns="slice",
                              values="log_loss", aggfunc="first")
    print("Log loss by slice:")
    print(pivot.round(4).to_string())
    print("\nAccuracy by slice:")
    print(table.pivot_table(index="model", columns="slice",
                            values="accuracy", aggfunc="first").round(4).to_string())
    print("\nECE by slice:")
    print(table.pivot_table(index="model", columns="slice",
                            values="ece", aggfunc="first").round(4).to_string())

    (RESULTS / "ablation.json").write_text(
        json.dumps(rows, indent=2, default=float), encoding="utf-8"
    )

    # Calibration data for all models (test set).
    cal = {}
    y = df.loc[test, "winner_a"].to_numpy()
    cal["constant"] = [a.tolist() for a in calibration_curve(y, np.full(len(y), 0.5))]
    for name, _ in MODELS:
        if name == "constant":
            continue
        cal[name] = [a.tolist() for a in calibration_curve(y, df.loc[test, PRED_COL[name]].to_numpy())]
    (RESULTS / "calibration_all.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
