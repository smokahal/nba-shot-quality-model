import time
import os
import pandas as pd
from nba_api.stats.endpoints import (
    ShotChartDetail,
    PlayByPlayV3,
    PlayerDashPtShots,
    CommonAllPlayers,
    LeagueGameLog,
)
from nba_api.stats.static import teams

SLEEP = 1.5  # seconds between requests to avoid rate limiting

_all_players_df = None  # in-memory cache, populated once per server lifetime


def _load_players():
    """Load all NBA players, caching after first call."""
    global _all_players_df
    if _all_players_df is None:
        time.sleep(SLEEP)
        res = CommonAllPlayers(is_only_current_season=0)
        _all_players_df = res.get_data_frames()[0]
    return _all_players_df


def search_players(query, limit=8):
    """Return list of {id, name} dicts whose names contain the query string."""
    df = _load_players()
    q = query.lower().strip()
    if not q:
        return []
    mask = df["DISPLAY_FIRST_LAST"].str.lower().apply(
        lambda name: any(part.startswith(q) for part in name.split())
    )
    matches = df[mask].head(limit)
    return [{"id": int(r.PERSON_ID), "name": r.DISPLAY_FIRST_LAST} for _, r in matches.iterrows()]


def _cache_path(cache_dir, name):
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{name}.csv")


def _load_or_fetch(cache_path, fetch_fn):
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path)
    df = fetch_fn()
    df.to_csv(cache_path, index=False)
    return df


def fetch_shot_data(seasons, cache_dir):
    """Fetch all shots for all teams across the given seasons. Returns combined DataFrame."""
    all_shots = []
    nba_teams = teams.get_teams()

    for season in seasons:
        season_shots = []
        for team in nba_teams:
            team_id = team["id"]
            team_abbr = team["abbreviation"]
            cpath = _cache_path(cache_dir, f"shots_{team_abbr}_{season.replace('-', '_')}")

            def _fetch(tid=team_id, s=season):
                time.sleep(SLEEP)
                res = ShotChartDetail(
                    team_id=tid,
                    player_id=0,
                    season_nullable=s,
                    season_type_all_star="Regular Season",
                    context_measure_simple="FGA",
                )
                return res.get_data_frames()[0]

            df = _load_or_fetch(cpath, _fetch)
            if not df.empty:
                df["SEASON"] = season
                season_shots.append(df)
                print(f"  {team_abbr} {season}: {len(df)} shots")

        if season_shots:
            all_shots.append(pd.concat(season_shots, ignore_index=True))

    return pd.concat(all_shots, ignore_index=True) if all_shots else pd.DataFrame()


def fetch_player_shots(player_id, seasons, cache_dir):
    """Fetch shot chart data for a single player across seasons."""
    all_shots = []
    for season in seasons:
        cpath = _cache_path(cache_dir, f"shots_player_{player_id}_{season.replace('-', '_')}")

        def _fetch(pid=player_id, s=season):
            time.sleep(SLEEP)
            res = ShotChartDetail(
                team_id=0,
                player_id=pid,
                season_nullable=s,
                season_type_all_star="Regular Season",
                context_measure_simple="FGA",
            )
            return res.get_data_frames()[0]

        df = _load_or_fetch(cpath, _fetch)
        if not df.empty:
            df["SEASON"] = season
            all_shots.append(df)

    return pd.concat(all_shots, ignore_index=True) if all_shots else pd.DataFrame()


def fetch_play_by_play(game_ids, cache_dir):
    """Fetch PlayByPlayV3 for a list of game IDs. Returns combined DataFrame with score info."""
    all_pbp = []
    for game_id in game_ids:
        cpath = _cache_path(cache_dir, f"pbp_{game_id}")

        def _fetch(gid=game_id):
            time.sleep(SLEEP)
            res = PlayByPlayV3(game_id=gid)
            df = res.get_data_frames()[0]
            cols = ["gameId", "actionNumber", "period", "clock", "scoreHome", "scoreAway",
                    "isFieldGoal", "actionType", "personId"]
            return df[[c for c in cols if c in df.columns]]

        df = _load_or_fetch(cpath, _fetch)
        if not df.empty:
            all_pbp.append(df)

    return pd.concat(all_pbp, ignore_index=True) if all_pbp else pd.DataFrame()


def fetch_player_defender_stats(player_id, seasons):
    """Fetch aggregate shooting stats by closest defender distance for a player."""
    dist_ranges = ["0-2 Feet - Very Tight", "2-4 Feet - Tight", "4-6 Feet - Open", "6+ Feet - Wide Open"]
    results = {}

    for dist in dist_ranges:
        season_rows = []
        for season in seasons:
            try:
                time.sleep(SLEEP)
                res = PlayerDashPtShots(
                    player_id=player_id,
                    season=season,
                    close_def_dist_range_nullable=dist,
                )
                df = res.get_data_frames()[0]
                if not df.empty:
                    season_rows.append(df)
            except Exception as e:
                print(f"Warning: could not fetch defender stats for dist={dist} season={season}: {e}")

        if season_rows:
            combined = pd.concat(season_rows, ignore_index=True)
            fga = combined["FGA"].sum() if "FGA" in combined.columns else 0
            fgm = combined["FGM"].sum() if "FGM" in combined.columns else 0
            results[dist] = {
                "FGA": fga,
                "FGM": fgm,
                "FG_PCT": fgm / fga if fga > 0 else 0.0,
            }

    return results


def get_player_id(player_name):
    """Look up NBA player ID by name. Returns (player_id, full_name) or raises ValueError."""
    df = _load_players()
    name_lower = player_name.lower().strip()
    match = df[df["DISPLAY_FIRST_LAST"].str.lower() == name_lower]
    if match.empty:
        # fuzzy: check if name_lower is contained
        match = df[df["DISPLAY_FIRST_LAST"].str.lower().str.contains(name_lower, na=False)]
    if match.empty:
        raise ValueError(f"Player '{player_name}' not found. Check spelling.")
    row = match.iloc[0]
    return int(row["PERSON_ID"]), row["DISPLAY_FIRST_LAST"]
