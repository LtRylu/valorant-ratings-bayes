"""Phase 5/6 — produce headline figures.

  fig_skill_uncertainty.png   posterior std vs. # appearances (the partial-pooling visual)
  fig_calibration.png         reliability diagram for all models on the test set
  fig_region_gaps.png         posterior over pairwise regional gaps (mu_Region - mu_Region')
  fig_skill_topbottom.png     posterior intervals for top/bottom 12 teams
  fig_map_effects_topteams.png  per-team map effect posteriors for the top-skilled teams
  fig_drift_examples.png      drift trajectories for a few teams
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PANEL = ROOT / "data" / "clean" / "panel.parquet"
INDEX = ROOT / "data" / "clean" / "indexes.json"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150,
    "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25,
})


def fig_skill_uncertainty():
    df = pd.read_parquet(PANEL)
    skills = pd.read_parquet(RESULTS / "skills_hier_full.parquet")
    counts = pd.concat([df["team_a"], df["team_b"]]).value_counts().rename("n_apps")
    out = skills.merge(counts, left_on="team", right_index=True, how="left")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(out["n_apps"], out["skill_sd"], s=22, c="#3b82f6", edgecolor="black",
               linewidths=0.4, alpha=0.85)
    # Highlight a few extremes.
    top = out.nlargest(3, "skill_sd"); bot = out.nsmallest(3, "skill_sd")
    for _, r in pd.concat([top, bot]).iterrows():
        ax.annotate(r["team"], (r["n_apps"], r["skill_sd"]), fontsize=8,
                    xytext=(4, 0), textcoords="offset points")
    ax.set_xlabel("Map appearances in panel (data per team)")
    ax.set_ylabel("Posterior std of team skill")
    ax.set_title("Partial pooling: less data → wider posterior")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_skill_uncertainty.png")
    plt.close(fig)


def fig_calibration():
    cal = json.loads((RESULTS / "calibration_all.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", alpha=0.6, label="perfect")
    palette = {
        "winrate":  ("#9ca3af", "win-rate baseline"),
        "elo":      ("#f59e0b", "Elo (K=32)"),
        "flat_bt":  ("#60a5fa", "flat BT"),
        "hier_map": ("#3b82f6", "+ map hierarchy"),
        "hier_full":("#1d4ed8", "+ region + time"),
    }
    for name, (color, label) in palette.items():
        if name not in cal:
            continue
        centers, emp, pred, n = cal[name]
        if not centers:
            continue
        ax.plot(pred, emp, "-o", color=color, label=label, markersize=4, linewidth=1.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("predicted P(team A wins)"); ax.set_ylabel("empirical frequency")
    ax.set_title("Reliability diagram (test set)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "fig_calibration.png"); plt.close(fig)


def fig_region_gaps():
    samples = np.load(RESULTS / "samples_hier_full.npz")
    mu = samples["mu_region"]   # (S, R)
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    regions = idx["regions"]
    pairs = [(i, j) for i in range(len(regions)) for j in range(len(regions)) if i < j]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.6 * len(pairs), 3.5), sharey=True)
    if len(pairs) == 1:
        axes = [axes]
    for ax, (i, j) in zip(axes, pairs):
        gap = mu[:, i] - mu[:, j]
        ax.hist(gap, bins=40, color="#3b82f6", alpha=0.85, edgecolor="black", linewidth=0.3)
        ax.axvline(0, color="black", linestyle="--", alpha=0.6)
        med = np.median(gap); lo, hi = np.quantile(gap, [0.05, 0.95])
        ax.axvline(med, color="red", linewidth=1.5)
        ax.set_title(f"{regions[i]} − {regions[j]}\nmedian {med:+.2f}  [{lo:+.2f}, {hi:+.2f}]")
        ax.set_xlabel("logit-skill gap")
    axes[0].set_ylabel("posterior samples")
    fig.suptitle("Posterior over regional skill gaps")
    fig.tight_layout(); fig.savefig(FIGS / "fig_region_gaps.png"); plt.close(fig)


def fig_skill_topbottom():
    skills = pd.read_parquet(RESULTS / "skills_hier_full.parquet")
    df = pd.read_parquet(PANEL)
    counts = pd.concat([df["team_a"], df["team_b"]]).value_counts().rename("n_apps")
    skills = skills.merge(counts, left_on="team", right_index=True, how="left")
    top = skills.nlargest(12, "skill_mean")
    bot = skills.nsmallest(12, "skill_mean").iloc[::-1]
    block = pd.concat([top, bot])
    palette = {"Pacific": "#3b82f6", "Americas": "#f59e0b", "EMEA": "#10b981"}
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    y = np.arange(len(block))
    colors = [palette.get(r, "#666") for r in block["home_region"]]
    ax.errorbar(block["skill_mean"], y,
                xerr=1.64 * block["skill_sd"],   # 90% intervals
                fmt="o", color="black", ecolor="gray", capsize=2, markersize=4)
    for yi, c in zip(y, colors):
        ax.scatter(block["skill_mean"].iloc[yi], yi, color=c, s=32, zorder=3,
                   edgecolor="black", linewidth=0.4)
    ax.set_yticks(y); ax.set_yticklabels(block["team"])
    ax.axvline(0, color="black", linestyle="--", alpha=0.6)
    ax.set_xlabel("Posterior mean skill (logit) — 90% interval")
    ax.set_title("Top 12 / Bottom 12 by posterior skill")
    handles = [plt.Line2D([0], [0], marker="o", linestyle="",
                          markerfacecolor=v, markeredgecolor="black", label=k)
               for k, v in palette.items()]
    ax.legend(handles=handles, title="home region", loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "fig_skill_topbottom.png"); plt.close(fig)


def fig_map_effects_topteams():
    skills = pd.read_parquet(RESULTS / "skills_hier_full.parquet")
    map_eff = pd.read_parquet(RESULTS / "map_effects_hier_full.parquet")
    top_teams = skills.nlargest(6, "skill_mean")["team"].tolist()
    sub = map_eff[map_eff["team"].isin(top_teams)].copy()
    maps_order = (sub.groupby("map")["effect_mean"].mean().sort_values().index.tolist())
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(maps_order))
    width = 0.13
    palette = plt.cm.viridis(np.linspace(0.1, 0.9, len(top_teams)))
    for i, team in enumerate(top_teams):
        sub_t = sub[sub["team"] == team].set_index("map").reindex(maps_order)
        ax.errorbar(
            x + i * width - width * (len(top_teams) - 1) / 2,
            sub_t["effect_mean"],
            yerr=1.64 * sub_t["effect_sd"], fmt="o", color=palette[i],
            label=team, capsize=2, markersize=4,
        )
    ax.set_xticks(x); ax.set_xticklabels(maps_order, rotation=20)
    ax.axhline(0, color="black", linestyle="--", alpha=0.6)
    ax.set_ylabel("Map effect (logit)")
    ax.set_title("Per-team map effects, top-skilled teams (90% intervals)")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout(); fig.savefig(FIGS / "fig_map_effects_topteams.png"); plt.close(fig)


def fig_drift_examples():
    drift = pd.read_parquet(RESULTS / "drift_hier_full.parquet")
    skills = pd.read_parquet(RESULTS / "skills_hier_full.parquet")
    teams_to_show = (
        skills.nlargest(3, "skill_mean")["team"].tolist()
        + skills.nsmallest(3, "skill_mean")["team"].tolist()
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    palette = plt.cm.tab10(np.arange(len(teams_to_show)))
    for i, t in enumerate(teams_to_show):
        sub = drift[drift["team"] == t].sort_values("bucket")
        ax.plot(sub["bucket"], sub["drift_mean"], color=palette[i], label=t, linewidth=1.5)
        ax.fill_between(sub["bucket"],
                        sub["drift_mean"] - 1.64 * sub["drift_sd"],
                        sub["drift_mean"] + 1.64 * sub["drift_sd"],
                        color=palette[i], alpha=0.13)
    ax.axhline(0, color="black", linestyle="--", alpha=0.6)
    ax.set_xlabel("14-day bucket index"); ax.set_ylabel("Drift from team mean (logit)")
    ax.set_title("Skill drift for top-3 / bottom-3 teams (90% intervals)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(FIGS / "fig_drift_examples.png"); plt.close(fig)


def fig_ablation_bar():
    table = pd.read_csv(RESULTS / "ablation.csv")
    sub = table[table["slice"] == "test_all"].copy()
    sub = sub[sub["model"] != "constant"]
    order = ["winrate", "elo", "flat_bt", "hier_map", "hier_full"]
    sub["model"] = pd.Categorical(sub["model"], order, ordered=True)
    sub = sub.sort_values("model")
    palette = {"winrate": "#9ca3af", "elo": "#f59e0b", "flat_bt": "#60a5fa",
               "hier_map": "#3b82f6", "hier_full": "#1d4ed8"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, label in zip(
        axes, ["log_loss", "brier", "ece"],
        ["log loss (lower better)", "Brier (lower better)", "ECE (lower better)"],
    ):
        ax.bar(sub["model"].astype(str), sub[metric],
               color=[palette[m] for m in sub["model"].astype(str)],
               edgecolor="black", linewidth=0.4)
        ax.set_title(label)
        for tick in ax.get_xticklabels():
            tick.set_rotation(20)
    fig.suptitle("Test-set metrics — all models")
    fig.tight_layout(); fig.savefig(FIGS / "fig_ablation_bars.png"); plt.close(fig)


def main() -> None:
    fig_skill_uncertainty()
    fig_calibration()
    fig_region_gaps()
    fig_skill_topbottom()
    fig_map_effects_topteams()
    fig_drift_examples()
    fig_ablation_bar()
    print("[figures] wrote PNGs to", FIGS)


if __name__ == "__main__":
    main()
