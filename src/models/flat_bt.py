"""Phase 2 — flat Bayesian Bradley-Terry.

    skill_team[t] ~ Normal(0, sigma_team^2)
    sigma_team    ~ HalfNormal(1)
    P(A beats B on a map) = sigmoid(skill[a] - skill[b])

The likelihood is map-level Bernoulli on `winner_a`. Predictions on holdout maps are made by
posterior-predictive averaging: P_pred = mean_s sigmoid(skill_s[a] - skill_s[b]).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


def model(team_a_idx, team_b_idx, n_teams: int, y=None):
    sigma_team = numpyro.sample("sigma_team", dist.HalfNormal(1.0))
    beta = numpyro.sample("beta", dist.HalfNormal(1.0))
    with numpyro.plate("teams", n_teams):
        skill = numpyro.sample("skill", dist.Normal(0.0, sigma_team))
    logits = beta * (skill[team_a_idx] - skill[team_b_idx])
    numpyro.sample("obs", dist.Bernoulli(logits=logits), obs=y)


def fit(team_a_idx, team_b_idx, y, n_teams: int,
        num_warmup: int = 1000, num_samples: int = 1000, num_chains: int = 2,
        seed: int = 0):
    kernel = NUTS(model, target_accept_prob=0.9)
    mcmc = MCMC(
        kernel, num_warmup=num_warmup, num_samples=num_samples,
        num_chains=num_chains, progress_bar=True,
        chain_method="sequential",
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        team_a_idx=jnp.asarray(team_a_idx),
        team_b_idx=jnp.asarray(team_b_idx),
        n_teams=n_teams,
        y=jnp.asarray(y),
    )
    return mcmc


def predict(mcmc, team_a_idx, team_b_idx) -> np.ndarray:
    """Posterior-predictive P(team A wins) for each (a,b) pair."""
    samples = mcmc.get_samples()
    skill = np.asarray(samples["skill"])  # (S, n_teams)
    beta = np.asarray(samples["beta"])[:, None]
    a = np.asarray(team_a_idx)
    b = np.asarray(team_b_idx)
    logits = beta * (skill[:, a] - skill[:, b])
    p = 1.0 / (1.0 + np.exp(-logits))
    return p.mean(axis=0)
