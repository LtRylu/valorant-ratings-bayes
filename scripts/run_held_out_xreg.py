"""Held-out cross-regional evaluation.

Hide every cross-regional match from training, fit each Bayesian model on the within-region
training rows, then predict the cross-regional matches as a held-out set. This is the cleanest
test of whether the regional hierarchy actually helps predict cross-regional outcomes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import summary
from src.models import baseline, flat_bt, hier_full, hier_map

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "clean" / "panel.parquet"
INDEX = ROOT / "data" / "clean" / "indexes.json"
OUT = ROOT / "results"


def main() -> None:
    df = pd.read_parquet(PANEL)
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    n_teams = idx["n_teams"]; n_maps = idx["n_maps"]
    n_regions = idx["n_regions"]; n_buckets = idx["n_buckets"]
    team_region_idx = np.array(idx["team_region_idx"], dtype=np.int32)

    train = df[(df["split"] == "train") & (~df["cross_regional"])]
    held = df[(df["split"] == "train") & (df["cross_regional"])]
    print(f"[xreg] within-region train: {len(train)}, cross-regional held-out: {len(held)}")

    # Baselines: run on the full ordered panel but mark cross-regional rows as "test" for metrics.
    full = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    p_wr = baseline.predict_winrate(full)
    p_elo, _ = baseline.predict_elo(full, k=48.0)
    held_idx = full.index[(full["split"] == "train") & full["cross_regional"]].to_numpy()
    y_held = full.loc[held_idx, "winner_a"].to_numpy()

    res = {}
    res["winrate"] = summary(y_held, p_wr[held_idx])
    res["elo"] = summary(y_held, p_elo[held_idx])

    # Bayesian models: fit on within-region train only, predict cross-regional rows.
    print("[xreg] fitting flat BT...")
    mcmc_bt = flat_bt.fit(
        train["team_a_idx"].to_numpy(), train["team_b_idx"].to_numpy(),
        train["winner_a"].astype(int).to_numpy(), n_teams,
        num_warmup=1000, num_samples=1000, num_chains=2,
    )
    p_bt = flat_bt.predict(mcmc_bt, held["team_a_idx"].to_numpy(), held["team_b_idx"].to_numpy())
    res["flat_bt"] = summary(held["winner_a"].to_numpy(), p_bt)

    print("[xreg] fitting hier_map...")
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
    res["hier_map"] = summary(held["winner_a"].to_numpy(), p_hm)

    print("[xreg] fitting hier_full...")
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
    res["hier_full"] = summary(held["winner_a"].to_numpy(), p_hf)

    print("\n=== Cross-regional held-out (n=%d) ===" % len(held))
    for k, v in res.items():
        print(f"{k:10s}  log_loss {v['log_loss']:.4f}  brier {v['brier']:.4f}  "
              f"acc {v['accuracy']:.3f}  ece {v['ece']:.4f}")

    (OUT / "held_out_xreg.json").write_text(json.dumps(res, indent=2, default=float),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
