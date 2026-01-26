"""Phase 0 — build the panel for ratings models from the Chamber project's maps.parquet.

Output (data/clean/panel.parquet): one row per map with
    match_id, date, week, event, region (= team_a's home region; "International" if cross-regional),
    tier, team_a, team_b, map, score_a, score_b, winner_a (bool),
    team_a_idx, team_b_idx, map_idx, region_idx,
    team_a_region, team_b_region, cross_regional (bool), t_bucket
plus a chronological train/test split column `split`.

Key design choice: international tournaments (LOCK//IN, Champions, Masters) appear in the source
data with no regional label because they're cross-regional. We *want* those rows because cross-regional
matches are exactly what identifies the regional hierarchy in Phase 4. So we infer each team's home
region from their regional-league appearances, then keep international matches whose teams both have
known home regions.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHAMBER_PARQUET = ROOT.parent / "valorant-chamber-causal" / "data" / "clean" / "maps.parquet"
OUT = ROOT / "data" / "clean" / "panel.parquet"
INDEX_OUT = ROOT / "data" / "clean" / "indexes.json"

DROP_TIERS = {"GameChangers"}              # GameChangers is a separate circuit; exclude.
MIN_TEAM_MAPS = 5                          # need enough observations for a per-team posterior
HOLDOUT_FRAC = 0.20                        # last 20% of dates are the strict chronological holdout
HOME_REGIONS = {"Americas", "EMEA", "Pacific"}


def _event_region(event) -> str:
    """Bucket an event into Americas / EMEA / Pacific / GameChangers / International / Other.

    "International" covers events without a single home region (LOCK//IN, Masters, Champions).
    Used to infer team home regions and to label cross-regional matches downstream.
    """
    if not isinstance(event, str):
        return "Other"
    e = event.lower().replace("�", "")  # strip mojibake replacement char
    if "game changers" in e:
        return "GameChangers"
    # International tournaments: no home region.
    intl_kw = ["valorant champions 2022", "valorant champions 2023",
               "lock//in", "lock in", "masters", "lcq", "last chance qualifier"]
    if any(k in e for k in intl_kw):
        return "International"
    # Region tags must be specific — match league tokens, not "season".
    pacific_kw = ["pacific league", "pacific:", "vct pacific", "champions tour 2023: pacific",
                  "korea", " kr ", "japan", "thailand", "indonesia", "vietnam",
                  "philippines", "singapore", "south asia", "oceania",
                  "vcl pacific", "challengers korea", "challengers japan",
                  "challengers vietnam", "challengers indonesia", "challengers thailand"]
    if any(k in e for k in pacific_kw):
        return "Pacific"
    emea_kw = ["emea league", "emea:", "vct emea", "champions tour 2023: emea",
               "vcl emea", "challengers emea", "turkey", "europe", " mena",
               "spain", "france", "dach", "italy", "polski", "poland",
               "northern europe", "portugal", "german"]
    if any(k in e for k in emea_kw):
        return "EMEA"
    americas_kw = ["americas league", "americas:", "vct americas",
                   "champions tour 2023: americas", "vcl americas",
                   "challengers north america", "north america", "brazil",
                   "latam", " lan ", "lcn", "vcl na", "vcl brazil",
                   "challengers brazil"]
    if any(k in e for k in americas_kw):
        return "Americas"
    if any(k in e for k in ["china", "vcl cn"]):
        return "China"
    return "Other"


_TEAM_OVERRIDES = {
    # Mojibake from the upstream Chamber HTML cache that loses á/ñ/é. Fix by hand.
    "LEVIATN": "Leviatan",
    "LEVIATN GC": "Leviatan GC",
}


def _clean_team(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.replace("�", "").replace("?", "").strip()
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s)
    return _TEAM_OVERRIDES.get(s, s)


def load_panel() -> pd.DataFrame:
    if not CHAMBER_PARQUET.exists():
        raise SystemExit(f"Source parquet not found: {CHAMBER_PARQUET}.")
    df = pd.read_parquet(CHAMBER_PARQUET)

    df = df.copy()
    df["team_a"] = df["team_a"].map(_clean_team)
    df["team_b"] = df["team_b"].map(_clean_team)
    # Re-bucket events from the event string. The upstream Chamber project's classifier matches
    # the substring " sea" against "season" — so VCT regional-league matches with "Regular Season"
    # in the event name end up tagged Pacific by mistake. Re-derive cleanly here.
    df["region_event"] = df["event"].map(_event_region)

    df = df[~df["tier"].isin(DROP_TIERS)]
    df = df[df["team_a"].str.len() > 1]
    df = df[df["team_b"].str.len() > 1]
    df = df[df["team_a"] != df["team_b"]]
    df = df[df["team_a_score"] != df["team_b_score"]]  # drop ties (rare overtime weirdness)

    # Infer each team's home region from their REGIONAL-LEAGUE matches (not international ones).
    # Take the most common regional bucket per team.
    regional = df[df["region_event"].isin(HOME_REGIONS)]
    home_a = regional.groupby("team_a")["region_event"].agg(
        lambda s: s.mode().iloc[0] if len(s) else None)
    home_b = regional.groupby("team_b")["region_event"].agg(
        lambda s: s.mode().iloc[0] if len(s) else None)
    team_home: dict[str, str] = {}
    for t, r in home_a.items():
        if r:
            team_home[t] = r
    for t, r in home_b.items():
        if r and t not in team_home:
            team_home[t] = r

    df["team_a_region"] = df["team_a"].map(team_home)
    df["team_b_region"] = df["team_b"].map(team_home)
    # Keep matches where both teams have known home regions in the main set.
    df = df.dropna(subset=["team_a_region", "team_b_region"])

    df["cross_regional"] = df["team_a_region"] != df["team_b_region"]
    df["region"] = np.where(df["cross_regional"], "International", df["team_a_region"])

    # Activity filter (>= MIN_TEAM_MAPS appearances per team after the home-region pruning).
    for _ in range(2):  # iterate to a fixed-ish point
        appearances = pd.concat([df["team_a"], df["team_b"]]).value_counts()
        active = set(appearances[appearances >= MIN_TEAM_MAPS].index)
        df = df[df["team_a"].isin(active) & df["team_b"].isin(active)]

    # Map activity filter (drop very rare maps, e.g. Breeze in this window).
    map_counts = df["map"].value_counts()
    keep_maps = set(map_counts[map_counts >= 15].index)
    df = df[df["map"].isin(keep_maps)]

    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    df["winner_a"] = df["team_a_score"] > df["team_b_score"]

    teams = sorted(set(df["team_a"]).union(df["team_b"]))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    maps_ = sorted(df["map"].unique())
    map_to_idx = {m: i for i, m in enumerate(maps_)}
    # For modeling: regions index uses HOME regions only (not "International").
    # Each team is assigned to one home region.
    home_regions_sorted = sorted(HOME_REGIONS)
    region_to_idx = {r: i for i, r in enumerate(home_regions_sorted)}

    df["team_a_idx"] = df["team_a"].map(team_to_idx)
    df["team_b_idx"] = df["team_b"].map(team_to_idx)
    df["map_idx"] = df["map"].map(map_to_idx)
    df["team_a_region_idx"] = df["team_a_region"].map(region_to_idx)
    df["team_b_region_idx"] = df["team_b_region"].map(region_to_idx)
    team_region_idx = np.array(
        [region_to_idx[team_home[t]] for t in teams], dtype=np.int32
    )

    t0 = df["date"].min()
    df["t_days"] = (df["date"] - t0).dt.days.astype(np.int32)
    bucket_days = 14
    df["t_bucket"] = (df["t_days"] // bucket_days).astype(np.int32)

    n = len(df)
    cut = int(n * (1 - HOLDOUT_FRAC))
    cut_date = df["date"].iloc[cut]
    df["split"] = np.where(df["date"] < cut_date, "train", "test")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    indexes = {
        "teams": teams,
        "maps": maps_,
        "regions": home_regions_sorted,
        "team_to_idx": team_to_idx,
        "map_to_idx": map_to_idx,
        "region_to_idx": region_to_idx,
        "team_home": team_home,
        "team_region_idx": team_region_idx.tolist(),
        "n_teams": len(teams),
        "n_maps": len(maps_),
        "n_regions": len(home_regions_sorted),
        "n_buckets": int(df["t_bucket"].max() + 1),
        "split_cut_date": str(cut_date.date()),
        "rows_total": int(n),
        "rows_train": int((df["split"] == "train").sum()),
        "rows_test": int((df["split"] == "test").sum()),
        "min_team_maps": MIN_TEAM_MAPS,
    }
    INDEX_OUT.write_text(json.dumps(indexes, indent=2, default=str), encoding="utf-8")
    return df


def main() -> None:
    df = load_panel()
    print(f"[panel] {len(df)} rows; {len(set(df['team_a']).union(df['team_b']))} teams")
    print(f"[panel] date range: {df['date'].min().date()} .. {df['date'].max().date()}")
    print(f"[panel] regions:           {df['region'].value_counts().to_dict()}")
    print(f"[panel] team_a_region:     {df['team_a_region'].value_counts().to_dict()}")
    print(f"[panel] cross_regional:    {df['cross_regional'].value_counts().to_dict()}")
    print(f"[panel] maps:              {df['map'].value_counts().to_dict()}")
    print(f"[panel] tiers:             {df['tier'].value_counts().to_dict()}")
    print(f"[panel] split:             {df['split'].value_counts().to_dict()}")
    print(f"[panel] wrote:             {OUT}")


if __name__ == "__main__":
    main()
