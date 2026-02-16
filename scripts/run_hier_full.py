"""Fit the full hierarchical model (region + map + time drift)."""
from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from src.metrics import summary, calibration_curve
from src.models import hier_full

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

    train = df[df["split"] == "train"]; test = df[df["split"] == "test"]
    print(f"[hier-full] train {len(train)}  test {len(test)}  teams {n_teams}  "
          f"maps {n_maps}  regions {n_regions}  buckets {n_buckets}")

    mcmc = hier_full.fit(
        team_a_idx=train["team_a_idx"].to_numpy(),
        team_b_idx=train["team_b_idx"].to_numpy(),
        map_idx=train["map_idx"].to_numpy(),
        bucket_idx=train["t_bucket"].to_numpy(),
        team_region_idx=team_region_idx,
        y=train["winner_a"].astype(int).to_numpy(),
        n_teams=n_teams, n_maps=n_maps,
        n_regions=n_regions, n_buckets=n_buckets,
        num_warmup=2000, num_samples=2000, num_chains=2,
    )

    last_train_bucket = int(train["t_bucket"].max())
    p_test = hier_full.predict(
        mcmc, test["team_a_idx"].to_numpy(), test["team_b_idx"].to_numpy(),
        test["map_idx"].to_numpy(), test["t_bucket"].to_numpy(),
        last_train_bucket=last_train_bucket,
    )
    p_train = hier_full.predict(
        mcmc, train["team_a_idx"].to_numpy(), train["team_b_idx"].to_numpy(),
        train["map_idx"].to_numpy(), train["t_bucket"].to_numpy(),
        last_train_bucket=last_train_bucket,
    )
    metrics = summary(test["winner_a"].to_numpy(), p_test)
    print("[hier-full] test metrics:", json.dumps(metrics, indent=2, default=float))

    inf = az.from_numpyro(mcmc)
    rhat_ds = az.rhat(inf); ess_ds = az.ess(inf)
    rhat_max = max(float(np.asarray(rhat_ds[v]).max()) for v in rhat_ds.data_vars)
    ess_min = min(float(np.asarray(ess_ds[v]).min()) for v in ess_ds.data_vars)
    n_div = int(np.asarray(inf.sample_stats["diverging"]).sum()) \
        if "diverging" in getattr(inf, "sample_stats", {}) else None
    diag = {"rhat_max": rhat_max, "ess_min": ess_min, "n_divergent": n_div}
    print("[hier-full] diagnostics:", diag)

    s = mcmc.get_samples()
    teams = idx["teams"]; maps_ = idx["maps"]; regions = idx["regions"]

    # Skills (point summary).
    skill_samples = np.asarray(s["skill"])
    pd.DataFrame({
        "team": teams,
        "skill_mean": skill_samples.mean(axis=0),
        "skill_sd": skill_samples.std(axis=0),
        "home_region": [regions[r] for r in team_region_idx.tolist()],
    }).sort_values("skill_mean", ascending=False).to_parquet(
        OUT / "skills_hier_full.parquet", index=False
    )

    # Region means: full posterior over mu_region[r] and pairwise gaps.
    mu_region = np.asarray(s["mu_region"])  # (S, R)
    region_summary = []
    for ri, r in enumerate(regions):
        x = mu_region[:, ri]
        region_summary.append({
            "region": r, "mu_mean": float(x.mean()),
            "mu_q05": float(np.quantile(x, 0.05)),
            "mu_q95": float(np.quantile(x, 0.95)),
        })
    pd.DataFrame(region_summary).to_parquet(OUT / "regions_hier_full.parquet", index=False)

    # Pairwise region gaps (informative for the writeup).
    pairs = []
    for i in range(n_regions):
        for j in range(i + 1, n_regions):
            gap = mu_region[:, i] - mu_region[:, j]
            pairs.append({
                "a": regions[i], "b": regions[j],
                "gap_mean": float(gap.mean()),
                "gap_q05": float(np.quantile(gap, 0.05)),
                "gap_q95": float(np.quantile(gap, 0.95)),
                "P(a > b)": float((gap > 0).mean()),
            })
    pd.DataFrame(pairs).to_parquet(OUT / "region_gaps_hier_full.parquet", index=False)

    # Drift summary by bucket per team.
    drift = np.asarray(s["drift"])  # (S, T, K)
    drift_rows = []
    for ti, t in enumerate(teams):
        for kk in range(drift.shape[2]):
            drift_rows.append({
                "team": t, "bucket": kk,
                "drift_mean": float(drift[:, ti, kk].mean()),
                "drift_sd": float(drift[:, ti, kk].std()),
            })
    pd.DataFrame(drift_rows).to_parquet(OUT / "drift_hier_full.parquet", index=False)

    # Map effects.
    map_eff = np.asarray(s["map_effect"])  # (S, T, M)
    eff_rows = []
    for ti, t in enumerate(teams):
        for mi, mname in enumerate(maps_):
            eff_rows.append({
                "team": t, "map": mname,
                "effect_mean": float(map_eff[:, ti, mi].mean()),
                "effect_sd": float(map_eff[:, ti, mi].std()),
            })
    pd.DataFrame(eff_rows).to_parquet(OUT / "map_effects_hier_full.parquet", index=False)

    # Per-row predictions.
    df_out = df[["match_id", "date", "split", "winner_a", "team_a", "team_b",
                 "map", "team_a_region", "team_b_region", "cross_regional"]].copy()
    p_all = hier_full.predict(
        mcmc, df["team_a_idx"].to_numpy(), df["team_b_idx"].to_numpy(),
        df["map_idx"].to_numpy(), df["t_bucket"].to_numpy(),
        last_train_bucket=last_train_bucket,
    )
    df_out["p_hier_full"] = p_all
    df_out.to_parquet(OUT / "preds_hier_full.parquet", index=False)

    np.savez_compressed(
        OUT / "samples_hier_full.npz",
        skill=skill_samples,
        map_effect=map_eff,
        drift=drift,
        mu_region=mu_region,
        sigma_region=np.asarray(s["sigma_region"]),
        sigma_drift=np.asarray(s["sigma_drift"]),
        tau_team=np.asarray(s["tau_team"]),
    )

    cal = [a.tolist() for a in calibration_curve(test["winner_a"].to_numpy(), p_test)]
    (OUT / "metrics_hier_full.json").write_text(json.dumps({
        "test": metrics,
        "train": summary(train["winner_a"].to_numpy(), p_train),
        "diagnostics": diag,
        "calibration_test": cal,
    }, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
