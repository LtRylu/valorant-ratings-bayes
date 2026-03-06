"""Paired bootstrap on per-prediction losses for the cross-regional held-out slice.

Re-fits each Bayesian model on the within-region training rows, predicts the held-out
cross-regional matches, and returns:
  - 95% bootstrap CI for log-loss differences vs Elo and vs win-rate
  - Sign-test count: how often each Bayesian model has lower per-row loss than Elo

Also reports two intuitive anchors:
  - mean predicted probability assigned to the actual winner
  - per-decile reliability comparison (where each model's "70% confident" calls actually land)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import EPS
from src.models import baseline, flat_bt, hier_full, hier_map

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "clean" / "panel.parquet"
INDEX = ROOT / "data" / "clean" / "indexes.json"
OUT = ROOT / "results"

N_BOOT = 5000
RNG_SEED = 7


def per_row_logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = N_BOOT,
                        seed: int = RNG_SEED, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = diff[idx].mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(diff.mean()), float(lo), float(hi)


def main() -> None:
    df = pd.read_parquet(PANEL)
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    n_teams = idx["n_teams"]; n_maps = idx["n_maps"]
    n_regions = idx["n_regions"]; n_buckets = idx["n_buckets"]
    team_region_idx = np.array(idx["team_region_idx"], dtype=np.int32)

    train = df[(df["split"] == "train") & (~df["cross_regional"])]
    held = df[(df["split"] == "train") & (df["cross_regional"])]
    print(f"[bootstrap] within-region train {len(train)}  held cross-regional {len(held)}")

    full = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    p_wr = baseline.predict_winrate(full)
    p_elo, _ = baseline.predict_elo(full, k=48.0)
    held_idx = full.index[(full["split"] == "train") & full["cross_regional"]].to_numpy()
    y_held = full.loc[held_idx, "winner_a"].to_numpy().astype(np.float64)

    print("[bootstrap] fitting flat BT...")
    mcmc_bt = flat_bt.fit(
        train["team_a_idx"].to_numpy(), train["team_b_idx"].to_numpy(),
        train["winner_a"].astype(int).to_numpy(), n_teams,
        num_warmup=1000, num_samples=1000, num_chains=2,
    )
    p_bt = flat_bt.predict(mcmc_bt, held["team_a_idx"].to_numpy(), held["team_b_idx"].to_numpy())

    print("[bootstrap] fitting hier_map...")
    mcmc_hm = hier_map.fit(
        train["team_a_idx"].to_numpy(), train["team_b_idx"].to_numpy(),
        train["map_idx"].to_numpy(),
        train["winner_a"].astype(int).to_numpy(), n_teams, n_maps,
        num_warmup=1500, num_samples=1500, num_chains=2,
    )
    p_hm = hier_map.predict(
        mcmc_hm, held["team_a_idx"].to_numpy(), held["team_b_idx"].to_numpy(),
        held["map_idx"].to_numpy(),
    )

    print("[bootstrap] fitting hier_full...")
    mcmc_hf = hier_full.fit(
        train["team_a_idx"].to_numpy(), train["team_b_idx"].to_numpy(),
        train["map_idx"].to_numpy(), train["t_bucket"].to_numpy(),
        team_region_idx, train["winner_a"].astype(int).to_numpy(),
        n_teams, n_maps, n_regions, n_buckets,
        num_warmup=2000, num_samples=2000, num_chains=2,
    )
    last_train_bucket = int(train["t_bucket"].max())
    p_hf = hier_full.predict(
        mcmc_hf, held["team_a_idx"].to_numpy(), held["team_b_idx"].to_numpy(),
        held["map_idx"].to_numpy(), held["t_bucket"].to_numpy(),
        last_train_bucket=last_train_bucket,
    )

    preds = {
        "winrate":   p_wr[held_idx],
        "elo":       p_elo[held_idx],
        "flat_bt":   np.asarray(p_bt),
        "hier_map":  np.asarray(p_hm),
        "hier_full": np.asarray(p_hf),
    }
    losses = {k: per_row_logloss(y_held, p) for k, p in preds.items()}

    # Paired bootstrap: per-row loss differences between each pair of (model, baseline).
    out: dict[str, dict] = {}
    for model in ["flat_bt", "hier_map", "hier_full"]:
        for baseline_name in ["elo", "winrate"]:
            diff = losses[baseline_name] - losses[model]   # positive => model better
            mean, lo, hi = paired_bootstrap_ci(diff)
            sign = int((diff > 0).sum())
            out[f"{model}_vs_{baseline_name}"] = {
                "n": int(len(diff)),
                "model_loss": float(losses[model].mean()),
                "baseline_loss": float(losses[baseline_name].mean()),
                "diff_mean": mean,
                "diff_ci95": [lo, hi],
                "model_better_count": sign,
                "model_better_frac": float(sign / len(diff)),
            }

    print("\n=== Paired bootstrap (95% CI) on cross-regional held-out ===")
    print(f"{'comparison':<24}{'mean diff':>10}{'95% CI':>22}{'wins':>10}")
    for k, v in out.items():
        print(f"{k:<24}{v['diff_mean']:>+10.4f}"
              f"   [{v['diff_ci95'][0]:+.4f}, {v['diff_ci95'][1]:+.4f}]"
              f"  {v['model_better_count']:>2}/{v['n']}")

    # Intuitive anchor: mean P(actual winner) per model.
    print("\n=== Mean P(actual winner) ===")
    p_winner = {}
    for k, p in preds.items():
        # If team_a won, p_winner = p; else 1-p
        p_act = np.where(y_held == 1, p, 1 - p)
        p_winner[k] = float(p_act.mean())
        print(f"{k:<10}  {p_winner[k]:.3f}")

    # Calibration anchor: of "high-confidence" calls (model says >70% for one side),
    # what fraction actually win? Use the higher-probability side.
    print("\n=== Where high-confidence (>70% on the favoured side) calls land ===")
    cal_anchor = {}
    for k, p in preds.items():
        side_p = np.maximum(p, 1 - p)         # confidence in the favoured side
        favoured_won = (p >= 0.5) == (y_held == 1)
        mask = side_p >= 0.7
        n = int(mask.sum())
        emp = float(favoured_won[mask].mean()) if n else float("nan")
        avg_pred = float(side_p[mask].mean()) if n else float("nan")
        cal_anchor[k] = {"n_calls": n, "predicted_mean": avg_pred, "empirical": emp}
        print(f"{k:<10}  n={n:>3}  predicted {avg_pred:.3f}  empirical {emp:.3f}")

    (OUT / "bootstrap_xreg.json").write_text(
        json.dumps({"comparisons": out,
                    "p_winner_mean": p_winner,
                    "high_conf_calibration": cal_anchor}, indent=2, default=float),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
