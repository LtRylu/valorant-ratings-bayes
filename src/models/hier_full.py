"""Phase 4 — full hierarchy: region pooling + per-team map effects + random-walk time drift.

    mu_region[r]                ~ Normal(0, 0.5)
    sigma_region                ~ HalfNormal(0.7)
    skill_team[t]               ~ Normal(mu_region[home_region[t]], sigma_region^2)

    tau_map_global              ~ HalfNormal(0.5)
    tau_team[t]                 ~ HalfNormal(tau_map_global)
    map_raw[t, m]               ~ Normal(0, 1)
    map_effect[t, m]            =  tau_team[t] * map_raw[t, m]

    sigma_drift                 ~ HalfNormal(0.15)
    delta_skill[t, k] (raw)     ~ Normal(0, 1)             # k indexes 14-day buckets
    drift[t, k]                 = cumsum_k( sigma_drift * delta_skill[t, :k+1] )

    P(A beats B on map M at bucket k) = sigmoid(
        (skill[a] + drift[a, k] + map_effect[a, M])
      - (skill[b] + drift[b, k] + map_effect[b, M]))

Identifiability: skill_team is centred on its regional mean, and we soft-anchor by giving mu_region a
zero-centred prior. Drift is a random walk *from zero* per team — it captures changes from the
team's average skill over the panel rather than a level. The same drift is applied at train and test
time using the test rows' bucket index, which is the time-aware prediction.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


def model(team_a_idx, team_b_idx, map_idx, bucket_idx,
          team_region_idx,
          n_teams: int, n_maps: int, n_regions: int, n_buckets: int,
          y=None):
    sigma_region = numpyro.sample("sigma_region", dist.HalfNormal(0.7))
    with numpyro.plate("regions", n_regions):
        mu_region = numpyro.sample("mu_region", dist.Normal(0.0, 0.5))

    with numpyro.plate("teams", n_teams):
        skill = numpyro.sample(
            "skill",
            dist.Normal(mu_region[team_region_idx], sigma_region),
        )

    tau_map_global = numpyro.sample("tau_map_global", dist.HalfNormal(0.25))
    with numpyro.plate("teams_map_tau", n_teams):
        tau_team = numpyro.sample("tau_team", dist.HalfNormal(tau_map_global))

    with numpyro.plate("maps", n_maps, dim=-1):
        with numpyro.plate("teams_for_maps", n_teams, dim=-2):
            map_raw = numpyro.sample("map_raw", dist.Normal(0.0, 1.0))
    map_effect = numpyro.deterministic("map_effect", map_raw * tau_team[:, None])

    # Drift is a per-bucket innovation; tighten so cumulative drift stays well-bounded
    # over the ~20-bucket panel.
    sigma_drift = numpyro.sample("sigma_drift", dist.HalfNormal(0.06))
    with numpyro.plate("buckets", n_buckets, dim=-1):
        with numpyro.plate("teams_for_drift", n_teams, dim=-2):
            delta_raw = numpyro.sample("delta_raw", dist.Normal(0.0, 1.0))
    drift = numpyro.deterministic(
        "drift", jnp.cumsum(sigma_drift * delta_raw, axis=-1)
    )  # (n_teams, n_buckets)

    # Logit slope (a.k.a. temperature^-1). Allows the model to learn how sharp the link from
    # skill-diff to win probability should be — without it, accumulated parameter scales
    # tend to produce over-confident predictions on holdout.
    beta = numpyro.sample("beta", dist.HalfNormal(1.0))

    a_total = (skill[team_a_idx]
               + drift[team_a_idx, bucket_idx]
               + map_effect[team_a_idx, map_idx])
    b_total = (skill[team_b_idx]
               + drift[team_b_idx, bucket_idx]
               + map_effect[team_b_idx, map_idx])
    numpyro.sample("obs", dist.Bernoulli(logits=beta * (a_total - b_total)), obs=y)


def fit(team_a_idx, team_b_idx, map_idx, bucket_idx,
        team_region_idx, y,
        n_teams: int, n_maps: int, n_regions: int, n_buckets: int,
        num_warmup: int = 1500, num_samples: int = 1500, num_chains: int = 2,
        seed: int = 0):
    kernel = NUTS(model, target_accept_prob=0.95)
    mcmc = MCMC(
        kernel, num_warmup=num_warmup, num_samples=num_samples,
        num_chains=num_chains, progress_bar=True, chain_method="sequential",
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        team_a_idx=jnp.asarray(team_a_idx),
        team_b_idx=jnp.asarray(team_b_idx),
        map_idx=jnp.asarray(map_idx),
        bucket_idx=jnp.asarray(bucket_idx),
        team_region_idx=jnp.asarray(team_region_idx),
        n_teams=n_teams, n_maps=n_maps, n_regions=n_regions, n_buckets=n_buckets,
        y=jnp.asarray(y),
    )
    return mcmc


def predict(mcmc, team_a_idx, team_b_idx, map_idx, bucket_idx,
            last_train_bucket: int | None = None) -> np.ndarray:
    """Posterior-predictive P(team A wins) for each row.

    For buckets beyond `last_train_bucket`, we cap the drift index — i.e. predict using each
    team's drift "as of the last observed training period" rather than letting the random walk
    extrapolate forward (which only adds variance without signal under the random-walk prior).
    """
    s = mcmc.get_samples()
    skill = np.asarray(s["skill"])           # (S, T)
    drift = np.asarray(s["drift"])           # (S, T, K)
    map_eff = np.asarray(s["map_effect"])    # (S, T, M)
    beta = np.asarray(s["beta"])[:, None]    # (S, 1)
    a = np.asarray(team_a_idx); b = np.asarray(team_b_idx)
    m = np.asarray(map_idx);     k = np.asarray(bucket_idx)
    if last_train_bucket is not None:
        k = np.minimum(k, last_train_bucket)
    a_total = skill[:, a] + drift[:, a, k] + map_eff[:, a, m]
    b_total = skill[:, b] + drift[:, b, k] + map_eff[:, b, m]
    p = 1.0 / (1.0 + np.exp(-beta * (a_total - b_total)))
    return p.mean(axis=0)
