"""Fit flat Bayesian Bradley-Terry on train, predict test, save samples + diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from src.metrics import summary, calibration_curve
from src.models import flat_bt

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "clean" / "panel.parquet"
INDEX = ROOT / "data" / "clean" / "indexes.json"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_parquet(PANEL)
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    n_teams = idx["n_teams"]

    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()
    print(f"[flat-bt] train rows: {len(train)}, test rows: {len(test)}, n_teams: {n_teams}")

    mcmc = flat_bt.fit(
        team_a_idx=train["team_a_idx"].to_numpy(),
        team_b_idx=train["team_b_idx"].to_numpy(),
        y=train["winner_a"].astype(int).to_numpy(),
        n_teams=n_teams,
        num_warmup=1000, num_samples=1000, num_chains=2,
    )
    mcmc.print_summary(exclude_deterministic=True)

    p_test = flat_bt.predict(mcmc, test["team_a_idx"].to_numpy(), test["team_b_idx"].to_numpy())
    p_train = flat_bt.predict(mcmc, train["team_a_idx"].to_numpy(), train["team_b_idx"].to_numpy())
    y_test = test["winner_a"].to_numpy()
    metrics = summary(y_test, p_test)
    print("[flat-bt] test metrics:", json.dumps(metrics, indent=2, default=float))

    # Diagnostics via arviz. arviz 1.x returns a DataTree; reduce to scalars manually.
    inf = az.from_numpyro(mcmc)
    rhat_ds = az.rhat(inf)
    ess_ds = az.ess(inf)
    rhat_max = max(float(np.asarray(rhat_ds[v]).max()) for v in rhat_ds.data_vars)
    ess_min = min(float(np.asarray(ess_ds[v]).min()) for v in ess_ds.data_vars)
    sample_stats = inf.sample_stats if hasattr(inf, "sample_stats") else None
    n_div = None
    if sample_stats is not None and "diverging" in sample_stats:
        n_div = int(np.asarray(sample_stats["diverging"]).sum())
    diag = {"rhat_max": rhat_max, "ess_min": ess_min, "n_divergent": n_div}
    print("[flat-bt] diagnostics:", diag)

    samples = mcmc.get_samples()
    skill_mean = np.asarray(samples["skill"]).mean(axis=0)
    skill_sd = np.asarray(samples["skill"]).std(axis=0)
    teams = idx["teams"]
    skills_df = pd.DataFrame({
        "team": teams,
        "skill_mean": skill_mean,
        "skill_sd": skill_sd,
    }).sort_values("skill_mean", ascending=False)
    skills_df.to_parquet(OUT / "skills_flat_bt.parquet", index=False)
    print(skills_df.head(10).to_string(index=False))

    # Save predictions and metrics.
    df_out = df[["match_id", "date", "split", "winner_a", "team_a", "team_b", "map"]].copy()
    p_all = flat_bt.predict(mcmc, df["team_a_idx"].to_numpy(), df["team_b_idx"].to_numpy())
    df_out["p_flat_bt"] = p_all
    df_out.to_parquet(OUT / "preds_flat_bt.parquet", index=False)

    np.savez_compressed(
        OUT / "samples_flat_bt.npz",
        skill=np.asarray(samples["skill"]),
        sigma_team=np.asarray(samples["sigma_team"]),
    )

    cal = [a.tolist() for a in calibration_curve(y_test, p_test)]
    out_metrics = {
        "test": metrics,
        "train": summary(train["winner_a"].to_numpy(), p_train),
        "diagnostics": diag,
        "calibration_test": cal,
    }
    (OUT / "metrics_flat_bt.json").write_text(
        json.dumps(out_metrics, indent=2, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
