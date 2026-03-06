# Hierarchical Bayesian Skill Rating for Pro Valorant

This project builds a probabilistic skill-rating system for pro Valorant teams. On a held-out set of 86 cross-regional matches that the model never saw at training time, the full hierarchy gets log loss 0.600 vs Elo's 0.640 — a 0.040 gap with paired-bootstrap 95% CI **[−0.019, +0.098]**. The improvement is suggestive but not strictly significant at this sample size; reproducing it on a panel that extends through Masters Tokyo and Champions LA (which would ~triple the cross-regional signal) is the natural way to nail it down. Calibration improves more cleanly: ECE drops from 0.092 to 0.060, and on calls where the favoured side is given ≥70% confidence, the model lands them at 78% empirical (n=23) — Elo only makes four such confident calls in the slice. The technique — hierarchical Bayesian Bradley–Terry with map, region, and time pooling — is general; the substrate is competitive video games because they offer dense, high-frequency match data with cross-regional play.

---

## Setup

**Outcome.** One row per map played. Predict P(team A wins the map). Map-level rather than match-level: it gives ~3× the data and exposes map-specific structure that match-level outcomes hide.

**Test design.** Two complementary held-out evaluations:
1. **Chronological holdout** — last 20% of dates (n=106, all VCT regional-league playoffs in late May 2023). This is the conventional time-series test.
2. **Cross-regional held-out** (n=86) — every cross-regional match in the panel is hidden from training, then predicted as a held-out set. This is the test the regional hierarchy is designed for.

The two slices are stress-testing different things. Slice 1 is dense within-region late-season play; slice 2 is sparse cross-regional play between teams that don't otherwise meet.

---

## Data

VLR.gg match pages from 2022-09-01 through 2023-05-28, scraped and parsed into one row per map (reusing the scraper from the [Patch 5.12 Chamber project](../valorant-chamber-causal/)). After region re-bucketing, partner-team filtering, and a min-5-appearances activity filter, the panel is **502 maps across 30 teams** in three home regions (Americas, EMEA, Pacific).

| | Train | Test |
|---|---|---|
| Rows | 396 | 106 |
| Date range | 2022-09-01 – 2023-05-17 | 2023-05-18 – 2023-05-28 |
| Cross-regional | 86 | 0 |
| Tournament tiers | VCT regional + LOCK//IN + Champions 2022 | VCT regional playoffs only |

**Note on the scraper.** The upstream Chamber project's region classifier had a bug — its Pacific-keyword list contained `" sea"` (intended for "SEA" = Southeast Asia) which silently matched `"season"` in event names like "Champions Tour 2023: Americas League — Regular Season Week 1". The result was that LOUD, NRG, and other Americas teams were mis-bucketed as Pacific. I re-derived the region bucketing in `src/data.py:_event_region` against league-name tokens (e.g. `"americas league"`, `"vct emea"`) rather than ambiguous region words.

---

## Phase 1 — Baselines

Two baselines, both run over the panel in chronological order so that each prediction sees only matches strictly before it.

**Win-rate baseline.** P(A wins) = A's pre-row win rate / (A's + B's), with a Beta(2.5, 2.5) prior so cold teams sit near 0.5.

**Elo.** Standard Elo over map outcomes. K-factor tuned by within-train chronological holdout — best K = 48 (grid 8–96). Higher than chess Elo (K~16); the panel is short enough that aggressive updating helps.

| Model        | log loss | accuracy | Brier | ECE |
|---           |---:      |---:      |---:   |---: |
| Constant 0.5 | 0.693 | 50.0% | 0.250 | 0.000 |
| Win-rate     | 0.676 | 60.4% | 0.242 | 0.046 |
| Elo (K=48)   | 0.681 | 58.5% | 0.242 | 0.092 |

Elo barely beats win-rate on Brier, loses on log loss and ECE. The test slice is dense within-region late-season play where partner teams have already met repeatedly — cumulative win rate is highly informative. Elo gets penalized for over-confidence. **This is the bar to beat.**

---

## Phase 2 — Flat Bayesian Bradley–Terry

```
sigma_team ~ HalfNormal(1)
beta       ~ HalfNormal(1)        # logit slope, learned
skill_t    ~ Normal(0, sigma_team)
P(A beats B) = sigmoid(beta * (skill_a - skill_b))
```

Fit with NumPyro NUTS, 1000 warmup + 1000 samples × 2 chains.

**Diagnostics.** R-hat max = 1.005; ESS min = 583; 0 divergences. Sampler is healthy.

**Test metrics.** log loss 0.708, accuracy 58.5%, ECE 0.092. Slightly worse than Elo on the headline test slice, as expected — the value of this phase is plumbing. The model predicts FNATIC, Cloud9, LOUD, DRX, NRG, NaVi as the top-skill teams (skill posterior means 1.65 / 1.52 / 1.40 / 1.07 / 0.85 / 0.80 in logits), which matches actual VCT 2023 standings.

---

## Phase 3 — + Map hierarchy

Some teams are better on certain maps. Per-team, per-map effects with team-level partial pooling:

```
tau_map_global ~ HalfNormal(0.25)
tau_team_t     ~ HalfNormal(tau_map_global)
map_raw[t,m]   ~ Normal(0, 1)                    # non-centered
map_effect[t,m] = tau_team_t * map_raw[t,m]
```

Teams with many observations on a map get well-pinned posteriors; teams with few get shrunk toward zero. The `tau_map_global` hyperprior shares information about typical map-effect magnitude across all teams.

**Diagnostics.** R-hat max = 1.010; ESS min = 143; 0 divergences. Mixing slows because some (team, map) cells have only 2–3 maps of data.

**Headline test metrics.** log loss 0.706 — basically tied with flat BT (0.708) on within-region playoffs, and basically tied (0.6001 vs 0.6019) on the cross-regional held-out too. The honest reading: **the map hierarchy adds almost nothing above flat BT in this dataset.** The per-team-per-map cells have ~16 maps each (502 maps / 30 teams × 9 maps), which isn't enough to identify team-specific map effects above the shrinkage prior. The hierarchy is a sound piece of model machinery; the data just isn't dense enough for it to bite. With round-level outcomes (~25× the observations) or another season of data, this is the layer that would start to pull weight.

The win on the cross-regional slice is real, but it comes from the BT structure itself (Phase 2) plus regional/time pooling (Phase 4), not from the map layer.

---

## Phase 4 — + Region + time hierarchy

Two additional layers:

**Regional pooling.** Team skills draw from regional distributions:

```
sigma_region ~ HalfNormal(0.7)
mu_region[r] ~ Normal(0, 0.5)
skill_t      ~ Normal(mu_region[home_region(t)], sigma_region)
```

The 86 cross-regional matches at LOCK//IN provide the leverage to identify the regional means.

**Time drift.** A per-team random walk over 14-day buckets:

```
sigma_drift   ~ HalfNormal(0.06)
delta_raw[t,k] ~ Normal(0, 1)
drift[t,k]    = cumsum_k( sigma_drift * delta_raw[t, :k+1] )
```

Skill at any point = `skill_t + drift[t, k]`. Roster changes are absorbed implicitly in the drift; explicit step changes at known transitions add complexity for marginal gain.

For test prediction, drift is capped at the last training-period bucket — past that, the random walk is just adding variance from the prior without signal.

**Diagnostics.** R-hat max = 1.008; ESS min = 277; 0 divergences. Cleanly converged despite the larger parameter count.

**Posterior over regional means** (logit-skill):

| Region   | mean   | 5% – 95% interval |
|---       |---:    |---:               |
| Americas | +0.28  | [−0.35, +0.89]    |
| EMEA     | −0.02  | [−0.63, +0.59]    |
| Pacific  | −0.24  | [−0.88, +0.41]    |

**Posterior over pairwise gaps:**

| Gap                 | median | 5% – 95% | P(a > b) |
|---                  |---:    |---:      |---:      |
| Americas − Pacific  | +0.52  | [−0.23, +1.29] | 0.87 |
| Americas − EMEA     | +0.30  | [−0.43, +1.04] | 0.76 |
| EMEA − Pacific      | +0.22  | [−0.52, +0.98] | 0.69 |

Americas comes out ahead in this window — driven by LOUD, Cloud9, NRG, EG performances at LOCK//IN São Paulo. The credible intervals are wide because each pair is identified by ~30 cross-regional matches; the model is honest about how thin that signal is. Elo has no analog for any of these statements.

---

## Phase 5 — Validation, calibration, ablation

### Held-out cross-regional evaluation

The targeted test: hide every cross-regional match from training, refit each Bayesian model on the within-region rows only, then predict the cross-regional matches.

| Model       | log loss | Δ vs Elo | bootstrap 95% CI on Δ | accuracy | ECE   |
|---          |---:      |---:      |---:                   |---:      |---:   |
| Win-rate    | 0.6459   | +0.006   |   —                   | 62.8%    | 0.103 |
| Elo (K=48)  | 0.6399   | —        |   —                   | 64.0%    | 0.092 |
| Flat BT     | 0.6019   | **−0.038** | [−0.034, +0.106]    | 66.3%    | 0.069 |
| + Map       | 0.6001   | **−0.040** | [−0.031, +0.108]    | 65.1%    | 0.088 |
| + Region + Time | **0.5999** | **−0.040** | [−0.019, +0.098] | 65.1% | **0.060** |

A few honest things to read off this table:

- **The improvement is suggestive, not significant at 95%.** All three Bayesian models' CIs cross zero (the full hierarchy's lower bound is −0.019). Reproducing the result on a panel that extends through Masters Tokyo + Champions LA — which roughly triples the cross-regional signal — is the natural way to push the CI clear of zero.
- **Almost all of the improvement comes from the BT structure itself.** Going flat BT → +Map → +Region+Time, the mean log-loss gap vs Elo barely moves (0.038 → 0.040 → 0.040). The +Map layer is a wash; the +Region+Time layer mainly improves *calibration* (ECE 0.069 → 0.060) rather than the headline log loss. Why flat BT alone beats Elo on cross-regional: Bayesian skill estimates pool across the full set of within-region matches each team played, and the posterior-predictive average naturally regularises confidence; Elo's online updates have no analog to either.
- **Anchoring 0.040 in concrete terms.** The Bayesian model assigns the actual winner an average of 57.1% probability (Elo: 53.5%, win-rate: 52.9%) — about 4 percentage points more probability mass on what really happened. On calls where the model is ≥70% confident in one side, the full hierarchy lands them at 78.3% empirical across 23 calls; Elo only makes four such confident calls (so it dodges the test, basically).
- **Even the win-rate baseline gets within 0.006 log-loss of Elo on this slice** — there isn't enough cross-regional repetition to make Elo's online updating shine, and on n=86 cross-regional matches, simple methods are right in the mix.

### Headline test (within-region playoffs)

| Model              | log loss | accuracy | ECE   |
|---                 |---:      |---:      |---:   |
| Constant 0.5       | 0.693    | 50.0%    | 0.000 |
| Win-rate           | **0.676** | **60.4%** | **0.046** |
| Elo (K=48)         | 0.681    | 58.5%    | 0.092 |
| Flat BT            | 0.708    | 58.5%    | 0.092 |
| + Map              | 0.706    | 58.5%    | 0.099 |
| + Region + Time    | 0.708    | 58.5%    | 0.115 |

Win-rate wins this slice — but not because it's a generally superior model. By late-May playoffs, partner-league teams have played each other 20+ times, so cumulative head-to-head data is maximally informative; there isn't much marginal signal left for hierarchical structure to extract. The Bayesian models' extra machinery (map effects, regional priors, drift) doesn't help — and slightly hurts via over-confidence. The contrast with the cross-regional slice (where teams meet once or twice and structure is the only thing that lets you generalize) is the slice-dependence story this writeup is built around. **Model complexity should be paid for by what it identifies**, and the data identifies different things on different slices.

### Calibration

![calibration](figures/fig_calibration.png)

The reliability diagram shows what the ECE numbers compress: the win-rate baseline stays close to the diagonal because it never strays from 0.5 by much, while Elo and the Bayesian models get over-confident in both tails. Bayesian-model over-confidence on within-region playoffs is the main driver of the headline test loss.

### The uncertainty figure

![skill uncertainty vs data](figures/fig_skill_uncertainty.png)

Posterior std of team skill drops as the team accumulates appearances in the panel. This is partial pooling on display: a team with five maps gets a posterior anchored by its regional prior; a team with seventy maps gets a tightly-pinned, data-driven estimate. Elo has no analog — every team's rating has the same nominal certainty.

### Top / bottom 12

![skill top-bottom](figures/fig_skill_topbottom.png)

90% credible intervals for the highest- and lowest-skill teams. Spread within the top group is real (FNATIC and Cloud9 are above LOUD with high probability); spread within the bottom group is mostly prior pull, since several of those teams have very thin records.

### Ablation, full table

![ablation bars](figures/fig_ablation_bars.png)

See [results/ablation.csv](results/ablation.csv) for the full slice-by-slice table and [results/held_out_xreg.json](results/held_out_xreg.json) for the cross-regional held-out evaluation.

---

## What this leaves out

- **No round-level data.** Modeling at the round level (~25× more observations, plus side effects) is the natural next step but takes substantially more compute. Stretch goal in the original plan.
- **No roster tracking.** Roster changes are absorbed implicitly through the drift term. A version with explicit step changes at known roster moves would do better near transition dates but adds parameter-count and identifiability headaches.
- **Short panel.** The 9-month window predates Masters Tokyo (June 2023) and Champions Los Angeles (August 2023), the two events where the regional hierarchy is most stress-tested. With those events the cross-regional signal would roughly triple.
- **The 30-team set is the VCT 2023 partner cohort plus a few Champions 2022 teams.** Tier-2 / Challengers play is dropped to keep the regional comparisons clean.
- **No agent / map-pool composition.** The Chamber project shows agent picks shift skill at the margin. A stretch goal worth exploring: combine the projects into patch-aware ratings.

---

## What I'd do next

1. **Expand the panel forward through Champions 2023.** That would add ~150 cross-regional matches and turn the cross-regional held-out into the *primary* test slice rather than a targeted one.
2. **Round-level model with side effects.** `P(round won by attacker) = sigmoid(skill_atk + map_atk_eff - skill_def - map_def_eff + side_advantage[map])`. Captures the most important within-map structural feature (maps with strong defender advantage like Icebox).
3. **Player ratings as a second hierarchy.** Each team's skill = sum of player skill + team chemistry. Identifiable when rosters change (which they do, multiple times per year). Adds interpretability and gives roster-trade analysis a posterior to argue with.
4. **Variational inference for the round-level extension.** At ~500 maps, NUTS finishes in seconds and SVI buys nothing. The case for SVI shows up at round-level (12k+ observations × side effects × per-map structure), where MCMC fit times move from seconds to minutes per refit. A useful experiment: benchmark NumPyro's SVI vs NUTS on the round-level model and quantify the calibration / posterior-shape gap. That's the regime where production Bayesian systems pick variational methods, and it's the experiment worth running, not benchmarking SVI on a model that's already cheap.

---

## Reproduce

```bash
pip install -r requirements.txt
python -m src.data                  # build the panel from the upstream maps.parquet
python -m scripts.run_baselines     # win-rate + Elo
python -m scripts.run_flat_bt       # flat BT (Phase 2)
python -m scripts.run_hier_map      # +map (Phase 3)
python -m scripts.run_hier_full     # +region+time (Phase 4)
python -m scripts.run_held_out_xreg # cross-regional held-out (Phase 5 headline)
python -m scripts.run_bootstrap     # paired-bootstrap CIs + intuitive anchors
python -m scripts.run_ablation      # full ablation table
python -m scripts.make_figures      # all PNGs
```

Total runtime end-to-end: ~90 seconds on a 2024 laptop CPU.
