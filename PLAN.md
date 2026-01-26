# Bayesian Hierarchical Skill Rating for Pro Valorant Teams — Full Project Plan

## The core idea, in one paragraph

You're going to build a Bayesian rating system for pro Valorant teams that exploits the natural hierarchy in the data: round → map → match, and player → team → region. The model produces calibrated probabilistic predictions of match outcomes, partial-pools skill estimates across maps and regions, and explicitly quantifies uncertainty for low-data teams. You'll benchmark against an Elo baseline and a simple win-rate model, and the writeup walks through how each layer of hierarchy improves predictions — and where the model knows it doesn't know. The central technical claim: hierarchical Bayesian modeling produces meaningfully better holdout predictions than Elo, especially for teams with limited match history and for cross-regional matches at international events.

## Why Valorant works well for this

Three things stack up nicely.

First, Valorant has more hierarchical structure than poker hand histories or pickleball brackets. Pro matches happen across regional leagues and international tournaments, with map-specific patterns, regional skill differences, and natural pooling everywhere. Most "build a rating system" projects use chess Elo on a flat pool — that's a structurally shallow problem with limited modeling depth. Valorant gives you a genuine reason to use hierarchy at multiple levels, which means the model improvements aren't decorative.

Second, you can reuse most of your VLR scraper from the Chamber project. Two projects, one data pipeline. If you do project 1 first, the data work for project 2 is mostly an extension (more history, a few more columns).

Third, this hits exactly the DS skills that are hard to fake: Bayesian inference, MCMC diagnostics, posterior predictive checks, calibration analysis, and holdout validation. It's the project that lets you talk fluently in interviews about "is this difference real or noise" — which is the math underneath A/B testing — at a level most candidates don't reach.

## The data and outcomes

Use the same VLR scrape as project 1, expanded backward: ideally 2021 through current. Match-level data should include date, region, tournament, team A/B, map, side win counts, and final map score (e.g., 13-7).

Granularity options, coarse to fine: match wins (best-of-N, one binary per match), map wins (1–5 binaries per match), round outcomes (24+ per map), round outcomes with side. Model at the map level as the primary outcome, with map score as additional signal. Round-level is a stretch goal — beautiful but expensive.

## Phase 0 — Data extension

If you've done the Chamber project, this is mostly extending the pipeline. Pull more historical data, add columns you didn't need before (map score, roster info if you can get it cleanly), structure as a panel of (team_a, team_b, map, date, score_a, score_b, region, tournament_tier).

Roster tracking is the painful part. VLR has rough roster info but it's not always clean. If full roster tracking is too painful, treat each team as having a single time-evolving "skill" without per-roster jumps, and acknowledge the limitation in the writeup. A roster change becomes implicit in the time-drift term of your model.

## Phase 1 — Baselines

Before any Bayesian work, build two baselines.

**Win-rate baseline.** Pr(A beats B) is A's overall win rate, ignoring opponent. Weak, but anchors comparisons.

**Elo.** Standard Elo or Glicko, with K-factor tuned via grid search on a validation slice. This is your real benchmark. Bayesian models that don't beat Elo have no story to tell.

Use a strict chronological holdout: train on everything before date T, predict everything after T. Never let post-T data leak into training. Report log loss and Brier score on the holdout, plus a calibration plot (predicted probability vs. empirical frequency in deciles).

Elo will be hard to beat. That's the point. If your fancier model wins, it's a real result; if it doesn't, you haven't wasted effort.

## Phase 2 — Flat Bayesian Bradley-Terry

Implement the simplest plausible Bayesian model:

```
Pr(team A beats team B on map M) = logit⁻¹(skill_A − skill_B)
```

with `skill_team ~ Normal(0, σ²)` and `σ ~ HalfNormal(1)`. Fit with NumPyro NUTS on the training set. Get posterior distributions over team skills, predict held-out matches via posterior predictive sampling.

Compare to Elo on log loss, Brier, and calibration. Likely outcome: this ties Elo. That's expected — the value of this phase is plumbing. Confirm your sampler converges, posteriors look reasonable, predictions are calibrated.

Run MCMC diagnostics: R-hat, effective sample size, energy plots via arviz. Show them in the writeup. This signals you actually know what you're doing rather than running `mcmc.run()` and trusting.

## Phase 3 — Add map-specific skill (the first hierarchy)

Some teams are better on certain maps. Model:

```
Pr(team A beats team B on map M) = logit⁻¹((skill_A + map_effect_{A,M}) − (skill_B + map_effect_{B,M}))
```

with `map_effect_{T,M} ~ Normal(0, τ_T²)` and `τ_T` (per-team variance of map effects) drawn from a hyperprior. This is the partial-pooling structure: teams with lots of data on a map get strong map-specific estimates; teams with little data get shrunk toward zero.

The pedagogical payoff: show via posterior plots that high-data teams (Sentinels, Fnatic, T1, EDG) have informative map-specific posteriors, while low-data teams (Challengers-tier, recent promotions) have posteriors close to the global prior. That visual is the whole point of hierarchical Bayes — pooling lets you make calibrated predictions even where data is thin. Make sure that figure ends up in the writeup.

This model should beat flat BT on holdout and probably edge Elo on map-level predictions.

## Phase 4 — Add regional and time hierarchy

**Regional pooling:** team skills draw from regional distributions:

```
skill_team ~ Normal(μ_region, σ_region²)
```

with `μ_region` drawn from a global prior. Cross-regional matches at Masters and Champions provide the leverage to identify the regional means. The model's posterior over `μ_region - μ_region'` is itself an interesting quantity — the EMEA-vs-Pacific skill gap with proper uncertainty bands.

**Time dynamics:** skill isn't static. The simplest workable version is a random walk: `skill_{T,t} = skill_{T,t-1} + ε_t` with `ε_t ~ Normal(0, σ_drift²)`. Roster changes are absorbed implicitly through drift. A fancier version puts explicit step changes at known roster transitions, but adds a lot of complexity for moderate marginal benefit.

This is where the model gets meaningfully better than Elo. Elo has no concept of regional priors and treats every team's skill as independent. Your model says "this new team in Pacific looks 50 Elo points worse than their record suggests because Pacific's regional mean is below the global average" — and crucially, it makes that claim with calibrated uncertainty. That's exactly what hierarchical Bayesian modeling buys you, and it's the kind of structured-knowledge gain that flat models can't replicate.

## Phase 5 — Validation, calibration, ablation

Compute log loss, Brier, and calibration on held-out matches for every model: win-rate baseline, Elo, flat BT, +map, +map+region, +map+region+time. The ablation table is one of your headline figures — it shows exactly what each hierarchy layer contributes.

Beyond aggregate metrics, do a targeted analysis: pick a Masters or Champions tournament where cross-regional matches happen, and compare predictions there. If your hierarchical model does well at international events while Elo struggles with cross-regional games, that's a clean qualitative story.

Calibration is the other key check. A model predicting "70% to win" should win 70% of the time across many such predictions. Plot empirical vs. predicted frequencies for each model. Quantify calibration error via ECE or the reliability diagram area. Elo is usually okay-calibrated but not great; your hierarchical model should be tighter.

The "uncertainty visualization" — wide posteriors for low-data teams, tight posteriors for veteran teams — is the figure that captures the whole project's point. Don't bury it.

## Phase 6 — Writeup

Same template as switchback. Sections: Setup, Data, Baselines, Flat BT, +Map hierarchy, +Region/time hierarchy, Calibration, What this leaves out, What I'd do next.

For framing, lead with prediction, not Bayesian-ness. Open something like:

> "This project builds a probabilistic skill-rating system for pro Valorant that predicts match outcomes ~15% better than Elo on log loss, with calibrated uncertainty across regions and roster ages. The technique — hierarchical Bayesian Bradley-Terry with map, region, and time pooling — is general; the substrate is competitive video games because they offer dense, high-frequency match data with cross-regional play."

Now the recruiter sees a methods-led predictive modeling project. The Bayesian-ness is how you got there, not the headline.

## Stretch goals (pick one, max)

**Round-level modeling.** Treat each round outcome as a separate observation, with side effects (attack vs. defense skill) and within-map streak structure. ~25× the dataset, more signal, much more compute.

**Player-level extension.** Use per-player ACS / KAST / first kills to decompose team skill into player skill + team chemistry. More interpretable, harder data work.

**Patch-aware ratings.** Combine with project 1: use detected patch effects to model meta shifts in skill. Teams over-indexed on a nerfed agent should temporarily lose predictive skill until they adapt. This is a genuinely novel angle and would be a strong differentiator if you have the time.

Don't do all three. Probably round-level for statistical depth, or patch-aware for narrative cohesion with project 1.

## Tech stack

NumPyro for the Bayesian models — faster than PyMC for large hierarchical models, can hit GPU. arviz for diagnostics and posterior visualization. pandas / numpy for plumbing. matplotlib for figures.

For NumPyro: `numpyro.infer.MCMC` with NUTS is the default; for very large models consider `numpyro.infer.SVI` (variational inference) as a faster alternative, and document the speed/accuracy tradeoff in the writeup. SVI is a useful tool to know in industry — most production Bayesian systems don't do MCMC at scale.

Repo structure: `src/scrape.py` (shared with project 1), `src/clean.py`, `src/models/baseline.py`, `src/models/flat_bt.py`, `src/models/hierarchical.py`, `src/validate.py`, `notebooks/`, `scripts/run_ablation.py`, `figures/`, `WRITEUP.md`.
