"""Fit hierarchical map model on train, predict test, persist results + samples."""
from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from src.metrics import summary, calibration_curve
from src.models import hier_map

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "clean" / "panel.parquet"
INDEX = ROOT / "data" / "clean" / "indexes.json"
OUT = ROOT / "results"


def main() -> None:
    df = pd.read_parquet(PANEL)
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    n_teams = idx["n_teams"]; n_maps = idx["n_maps"]
    train = df[df["split"] == "train"]; test = df[df["split"] == "test"]
    print(f"[hier-map] train {len(train)}  test {len(test)}  teams {n_teams}  maps {n_maps}")

    mcmc = hier_map.fit(
        team_a_idx=train["team_a_idx"].to_numpy(),
        team_b_idx=train["team_b_idx"].to_numpy(),
        map_idx=train["map_idx"].to_numpy(),
        y=train["winner_a"].astype(int).to_numpy(),
        n_teams=n_teams, n_maps=n_maps,
        num_warmup=1500, num_samples=1500, num_chains=2,
    )
    p_test = hier_map.predict(
        mcmc, test["team_a_idx"].to_numpy(), test["team_b_idx"].to_numpy(), test["map_idx"].to_numpy()
    )
    p_train = hier_map.predict(
        mcmc, train["team_a_idx"].to_numpy(), train["team_b_idx"].to_numpy(), train["map_idx"].to_numpy()
    )
    metrics = summary(test["winner_a"].to_numpy(), p_test)
    print("[hier-map] test metrics:", json.dumps(metrics, indent=2, default=float))

    inf = az.from_numpyro(mcmc)
    rhat_ds = az.rhat(inf); ess_ds = az.ess(inf)
    rhat_max = max(float(np.asarray(rhat_ds[v]).max()) for v in rhat_ds.data_vars)
    ess_min = min(float(np.asarray(ess_ds[v]).min()) for v in ess_ds.data_vars)
    n_div = int(np.asarray(inf.sample_stats["diverging"]).sum()) \
        if "diverging" in getattr(inf, "sample_stats", {}) else None
    diag = {"rhat_max": rhat_max, "ess_min": ess_min, "n_divergent": n_div}
    print("[hier-map] diagnostics:", diag)

    s = mcmc.get_samples()
    skill_mean = np.asarray(s["skill"]).mean(axis=0)
    skill_sd = np.asarray(s["skill"]).std(axis=0)
    map_eff_mean = np.asarray(s["map_effect"]).mean(axis=0)
    map_eff_sd = np.asarray(s["map_effect"]).std(axis=0)
    tau_team_mean = np.asarray(s["tau_team"]).mean(axis=0)

    teams = idx["teams"]; maps_ = idx["maps"]
    pd.DataFrame({
        "team": teams, "skill_mean": skill_mean, "skill_sd": skill_sd,
        "tau_team_mean": tau_team_mean,
    }).sort_values("skill_mean", ascending=False).to_parquet(
        OUT / "skills_hier_map.parquet", index=False
    )

    eff_rows = []
    for ti, t in enumerate(teams):
        for mi, mname in enumerate(maps_):
            eff_rows.append({
                "team": t, "map": mname,
                "effect_mean": float(map_eff_mean[ti, mi]),
                "effect_sd": float(map_eff_sd[ti, mi]),
            })
    pd.DataFrame(eff_rows).to_parquet(OUT / "map_effects_hier_map.parquet", index=False)

    df_out = df[["match_id", "date", "split", "winner_a", "team_a", "team_b", "map"]].copy()
    p_all = hier_map.predict(
        mcmc, df["team_a_idx"].to_numpy(), df["team_b_idx"].to_numpy(), df["map_idx"].to_numpy()
    )
    df_out["p_hier_map"] = p_all
    df_out.to_parquet(OUT / "preds_hier_map.parquet", index=False)

    np.savez_compressed(
        OUT / "samples_hier_map.npz",
        skill=np.asarray(s["skill"]),
        map_effect=np.asarray(s["map_effect"]),
        tau_team=np.asarray(s["tau_team"]),
        sigma_team=np.asarray(s["sigma_team"]),
        tau_map_global=np.asarray(s["tau_map_global"]),
    )

    cal = [a.tolist() for a in calibration_curve(test["winner_a"].to_numpy(), p_test)]
    (OUT / "metrics_hier_map.json").write_text(json.dumps({
        "test": metrics,
        "train": summary(train["winner_a"].to_numpy(), p_train),
        "diagnostics": diag,
        "calibration_test": cal,
    }, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
