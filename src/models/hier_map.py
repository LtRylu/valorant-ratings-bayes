"""Phase 3 — Bradley-Terry with per-team, per-map effects (partial-pooled within team).

    skill_team[t]               ~ Normal(0, sigma_team^2)
    sigma_team                  ~ HalfNormal(1)
    tau_team[t]                 ~ HalfNormal(0.5)              # team-specific spread of map effects
    map_effect[t, m] (raw)      ~ Normal(0, 1)
    map_effect[t, m]            =  tau_team[t] * raw            # non-centered parameterisation
    P(A beats B on map M)       =  sigmoid((skill[a] + map_eff[a,M]) - (skill[b] + map_eff[b,M]))

Partial pooling: a team with many observations on a map gets a posterior map_effect that's well
pinned down. A team with few observations gets `tau_team * raw` shrunk toward zero by the prior.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


def model(team_a_idx, team_b_idx, map_idx, n_teams: int, n_maps: int, y=None):
    sigma_team = numpyro.sample("sigma_team", dist.HalfNormal(1.0))
    # Tighter prior on map-effect spread — with ~3 maps per (team,map) cell, the data can't
    # support large team-specific map deviations, so we shrink harder.
    tau_map_global = numpyro.sample("tau_map_global", dist.HalfNormal(0.25))

    with numpyro.plate("teams", n_teams):
        skill = numpyro.sample("skill", dist.Normal(0.0, sigma_team))
        # Per-team scale of map effects, hierarchical: tau_t ~ HalfNormal(tau_map_global).
        tau_team = numpyro.sample("tau_team", dist.HalfNormal(tau_map_global))

    with numpyro.plate("maps", n_maps, dim=-1):
        with numpyro.plate("teams_for_maps", n_teams, dim=-2):
            map_raw = numpyro.sample("map_raw", dist.Normal(0.0, 1.0))
    map_effect = numpyro.deterministic("map_effect", map_raw * tau_team[:, None])

    beta = numpyro.sample("beta", dist.HalfNormal(1.0))
    a_total = skill[team_a_idx] + map_effect[team_a_idx, map_idx]
    b_total = skill[team_b_idx] + map_effect[team_b_idx, map_idx]
    numpyro.sample("obs", dist.Bernoulli(logits=beta * (a_total - b_total)), obs=y)


def fit(team_a_idx, team_b_idx, map_idx, y, n_teams: int, n_maps: int,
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
        n_teams=n_teams, n_maps=n_maps,
        y=jnp.asarray(y),
    )
    return mcmc


def predict(mcmc, team_a_idx, team_b_idx, map_idx) -> np.ndarray:
    s = mcmc.get_samples()
    skill = np.asarray(s["skill"])              # (S, T)
    map_eff = np.asarray(s["map_effect"])       # (S, T, M)
    beta = np.asarray(s["beta"])[:, None]
    a = np.asarray(team_a_idx); b = np.asarray(team_b_idx); m = np.asarray(map_idx)
    a_total = skill[:, a] + map_eff[:, a, m]
    b_total = skill[:, b] + map_eff[:, b, m]
    p = 1.0 / (1.0 + np.exp(-beta * (a_total - b_total)))
    return p.mean(axis=0)
