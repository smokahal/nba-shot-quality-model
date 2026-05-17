import time
import os
import json
import unicodedata
import pandas as pd


def _normalize(s):
    """Lowercase + strip diacritics so 'Nikola Jokic' matches 'Nikola Jokić'."""
    if not isinstance(s, str):
        return ""
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower().strip()
from nba_api.stats.endpoints import (
    ShotChartDetail,
    PlayByPlayV3,
    PlayerDashPtShots,
    CommonAllPlayers,
    LeagueGameLog,
)
from nba_api.stats.static import teams
from nba_api.stats.library.http import NBAStatsHTTP

# NBA Stats API requires browser-like headers or it returns blocked/malformed responses
NBAStatsHTTP.HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Referer": "https://www.nba.com/",
    "Connection": "keep-alive",
    "Pragma": "no-cache",
    "Cache-Control": "no-cache",
}

SLEEP = 2.5  # seconds between requests to avoid rate limiting


class NBADataUnavailable(Exception):
    """Raised when an NBA Stats endpoint repeatedly fails (throttle, malformed response, etc.)."""


def _call_with_retry(fn, *, label, retries=3, base_sleep=2.0):
    """Run fn() with exponential backoff. Converts library KeyErrors (the 'resultSet'
    symptom of a throttled/malformed NBA response) into NBADataUnavailable."""
    last = None
    for attempt in range(retries):
        try:
            return fn()
        except (KeyError, json.JSONDecodeError, ValueError) as e:
            last = e
        except Exception as e:
            last = e
        time.sleep(base_sleep * (2 ** attempt))
    raise NBADataUnavailable(f"{label}: {last!r}")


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
    """Return list of {id, name} dicts whose names contain the query string.
    Diacritic-insensitive: 'jokic' matches 'Jokić'."""
    df = _load_players()
    q = _normalize(query)
    if not q:
        return []
    mask = df["DISPLAY_FIRST_LAST"].apply(
        lambda name: any(part.startswith(q) for part in _normalize(name).split())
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

            try:
                df = _load_or_fetch(
                    cpath,
                    lambda: _call_with_retry(_fetch, label=f"ShotChartDetail team={team_abbr} {season}"),
                )
            except NBADataUnavailable as e:
                print(f"  Warning: skipping {team_abbr} {season}: {e}")
                continue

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

        try:
            df = _load_or_fetch(
                cpath,
                lambda: _call_with_retry(_fetch, label=f"ShotChartDetail player={player_id} {season}"),
            )
        except NBADataUnavailable as e:
            print(f"Warning: skipping {season} for player {player_id}: {e}")
            continue

        if not df.empty:
            df["SEASON"] = season
            all_shots.append(df)

    return pd.concat(all_shots, ignore_index=True) if all_shots else pd.DataFrame()


def fetch_defended_shots(player_id, seasons, cache_dir):
    """Fetch DFGA shot chart (includes CLOSE_DEF_DIST per shot) and cache to CSV.
    Returns empty DataFrame if the DFGA endpoint is unavailable (falls back to heuristic).

    On failure, writes a `.unavailable` marker so subsequent analyze calls skip the API
    instead of re-hammering the endpoint every request.
    """
    all_dfga = []
    for season in seasons:
        cpath = _cache_path(cache_dir, f"shots_dfga_{player_id}_{season.replace('-', '_')}")
        marker = cpath + ".unavailable"

        if os.path.exists(cpath):
            df = pd.read_csv(cpath)
            if not df.empty:
                df["SEASON"] = season
                all_dfga.append(df)
            continue

        if os.path.exists(marker):
            # Known-bad: skip silently to preserve API budget for other endpoints.
            continue

        try:
            time.sleep(SLEEP)
            res = ShotChartDetail(
                team_id=0,
                player_id=player_id,
                season_nullable=season,
                season_type_all_star="Regular Season",
                context_measure_simple="DFGA",
            )
            df = res.get_data_frames()[0]
            if not df.empty:
                df.to_csv(cpath, index=False)
                df["SEASON"] = season
                all_dfga.append(df)
        except Exception as e:
            print(f"Warning: DFGA unavailable for player {player_id} season {season}: {e}")
            print("  Falling back to zone/action-type heuristic for defender pressure.")
            try:
                with open(marker, "w") as f:
                    f.write(repr(e))
            except OSError:
                pass

    if not all_dfga:
        return pd.DataFrame()
    return pd.concat(all_dfga, ignore_index=True)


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

        try:
            df = _load_or_fetch(
                cpath,
                lambda: _call_with_retry(_fetch, label=f"PlayByPlayV3 game={game_id}"),
            )
        except NBADataUnavailable as e:
            print(f"Warning: skipping PBP for game {game_id}: {e}")
            continue

        if not df.empty:
            all_pbp.append(df)

    return pd.concat(all_pbp, ignore_index=True) if all_pbp else pd.DataFrame()


def fetch_player_defender_stats(player_id, seasons, cache_dir=None):
    """Fetch aggregate shooting stats by closest defender distance for a player.

    Uses PlayerDashPtShots' ClosestDefenderShooting data set (one call per season),
    which returns all four distance buckets in a single response.
    """
    dist_ranges = ["0-2 Feet - Very Tight", "2-4 Feet - Tight", "4-6 Feet - Open", "6+ Feet - Wide Open"]

    if cache_dir:
        cpath = _cache_path(cache_dir, f"defender_stats_{player_id}")
        if os.path.exists(cpath):
            cached = pd.read_csv(cpath)
            results = {}
            for _, row in cached.iterrows():
                results[row["dist"]] = {
                    "FGA": int(row["FGA"]),
                    "FGM": int(row["FGM"]),
                    "FG_PCT": float(row["FG_PCT"]),
                }
            return results

    per_season_frames = []
    for season in seasons:
        def _fetch(s=season):
            time.sleep(SLEEP)
            res = PlayerDashPtShots(team_id=0, player_id=player_id, season=s)
            # Use named accessor — response order varies; index lookup is fragile.
            return res.closest_defender_shooting.get_data_frame()

        try:
            df = _call_with_retry(_fetch, label=f"PlayerDashPtShots player={player_id} {season}")
        except NBADataUnavailable as e:
            print(f"Warning: defender stats unavailable for season {season}: {e}")
            continue

        if not df.empty:
            per_season_frames.append(df)

    results = {}
    if per_season_frames:
        combined = pd.concat(per_season_frames, ignore_index=True)
        combined = combined[combined["CLOSE_DEF_DIST_RANGE"].isin(dist_ranges)]
        agg = combined.groupby("CLOSE_DEF_DIST_RANGE", sort=False).agg(FGA=("FGA", "sum"), FGM=("FGM", "sum"))
        for dist in dist_ranges:
            if dist in agg.index:
                fga = int(agg.loc[dist, "FGA"])
                fgm = int(agg.loc[dist, "FGM"])
                results[dist] = {
                    "FGA": fga,
                    "FGM": fgm,
                    "FG_PCT": (fgm / fga) if fga > 0 else 0.0,
                }

    if cache_dir and results:
        rows = [{"dist": d, "FGA": v["FGA"], "FGM": v["FGM"], "FG_PCT": v["FG_PCT"]}
                for d, v in results.items()]
        pd.DataFrame(rows).to_csv(cpath, index=False)

    return results


def get_player_id(player_name):
    """Look up NBA player ID by name. Returns (player_id, full_name) or raises ValueError.
    Diacritic-insensitive: 'Nikola Jokic' matches 'Nikola Jokić'."""
    df = _load_players()
    target = _normalize(player_name)
    normalized = df["DISPLAY_FIRST_LAST"].apply(_normalize)
    match = df[normalized == target]
    if match.empty:
        match = df[normalized.str.contains(target, na=False, regex=False)]
    if match.empty:
        raise ValueError(f"Player '{player_name}' not found. Check spelling.")
    row = match.iloc[0]
    return int(row["PERSON_ID"]), row["DISPLAY_FIRST_LAST"]
