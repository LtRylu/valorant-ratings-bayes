# Bayesian Hierarchical Skill Rating for Pro Valorant

Hierarchical Bayesian Bradley–Terry skill ratings for pro Valorant teams, with map, region, and time pooling. On 86 cross-regional matches held out from training, the full hierarchy improves log loss over Elo by 0.040 (0.600 vs 0.640; paired-bootstrap 95% CI [−0.019, +0.098]) and cuts ECE by 35% (0.060 vs 0.092). The improvement is suggestive but not strictly significant at this sample size — the writeup is honest about why and how a forward-extended panel would close that gap.

See [WRITEUP.md](WRITEUP.md) for the full results, figures, and discussion.

## Layout

```
data/clean/panel.parquet     — one row per map, with team/map/region/bucket indices
data/clean/indexes.json      — team/map/region index dictionaries
src/
  data.py                    — Phase 0: build panel from the Chamber project's maps.parquet
  metrics.py                 — log loss / Brier / ECE / calibration curves
  models/
    baseline.py              — Phase 1: win-rate + Elo
    flat_bt.py               — Phase 2: flat Bradley-Terry (NumPyro)
    hier_map.py              — Phase 3: +per-team map effects
    hier_full.py             — Phase 4: +region pooling +time drift
scripts/
  run_baselines.py
  run_flat_bt.py
  run_hier_map.py
  run_hier_full.py
  run_held_out_xreg.py       — Phase 5 headline: hide cross-regional, predict them
  run_bootstrap.py           — paired bootstrap CIs + intuitive anchors
  run_ablation.py            — slice-by-slice ablation table
  make_figures.py            — all PNGs to figures/
results/                     — predictions, samples, metrics, ablation
figures/                     — calibration, region gaps, skill plots, ...
```

## Reproduce

```bash
pip install -r requirements.txt
python -m src.data
python -m scripts.run_baselines
python -m scripts.run_flat_bt
python -m scripts.run_hier_map
python -m scripts.run_hier_full
python -m scripts.run_held_out_xreg
python -m scripts.run_ablation
python -m scripts.make_figures
```

End-to-end ~90 seconds on a CPU.

## Data source

Reuses the VLR.gg scraper and parsed `maps.parquet` from the [Patch 5.12 Chamber causal-inference project](../valorant-chamber-causal/). The panel covers 2022-09 to 2023-05 (Champions 2022 → LOCK//IN São Paulo → first VCT regional league season).

## Key dependencies

- `numpyro` 0.21 — MCMC (NUTS)
- `arviz` 1.1 — diagnostics
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`
