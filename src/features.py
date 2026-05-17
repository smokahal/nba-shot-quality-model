import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

FEATURE_COLS = [
    "shot_distance",
    "shot_angle",
    "loc_x",
    "loc_y",
    "shot_zone_basic_enc",
    "shot_zone_area_enc",
    "shot_zone_range_enc",
    "is_3pt",
    "action_type_group_enc",
    "period",
    "minutes_remaining",
    "seconds_remaining",
    "seconds_left_in_game",
    "is_clutch",
]

ACTION_TYPE_MAP = {
    # Dunks
    "Dunk Shot": "dunk",
    "Alley Oop Dunk Shot": "dunk",
    "Reverse Dunk Shot": "dunk",
    "Driving Dunk Shot": "dunk",
    "Running Dunk Shot": "dunk",
    "Slam Dunk Shot": "dunk",
    # Layups
    "Layup Shot": "layup",
    "Driving Layup Shot": "layup",
    "Running Layup Shot": "layup",
    "Reverse Layup Shot": "layup",
    "Alley Oop Layup Shot": "layup",
    "Finger Roll Layup Shot": "layup",
    "Driving Finger Roll Layup Shot": "layup",
    "Running Finger Roll Layup Shot": "layup",
    "Putback Layup Shot": "layup",
    "Tip Layup Shot": "layup",
    # Hooks
    "Hook Shot": "hook",
    "Running Hook Shot": "hook",
    "Driving Hook Shot": "hook",
    "Turnaround Hook Shot": "hook",
    # Pull-up jump shots (off the dribble)
    "Pull Up Jump Shot": "pull_up",
    "Step Back Jump Shot": "pull_up",
    "Turnaround Jump Shot": "pull_up",
    "Driving Floating Jump Shot": "pull_up",
    "Driving Floating Bank Jump Shot": "pull_up",
    "Fadeaway Jump Shot": "pull_up",
    "Running Pull-Up Jump Shot": "pull_up",
    # Catch-and-shoot
    "Jump Shot": "catch_and_shoot",
    "Running Jump Shot": "catch_and_shoot",
    "Bank Shot": "catch_and_shoot",
    # Tip shots
    "Tip Shot": "tip",
    "Putback Shot": "tip",
}

ACTION_TYPE_GROUPS = ["dunk", "layup", "hook", "pull_up", "catch_and_shoot", "tip", "other"]

DEFENDER_PRESSURE_MAP = {
    # (zone, action_group) -> pressure
    ("Restricted Area", "dunk"): "contested",
    ("Restricted Area", "layup"): "contested",
    ("Restricted Area", "hook"): "contested",
    ("Restricted Area", "pull_up"): "contested",
    ("Restricted Area", "catch_and_shoot"): "contested",
    ("Restricted Area", "tip"): "contested",
    ("Restricted Area", "other"): "contested",
    ("In The Paint (Non-RA)", "dunk"): "contested",
    ("In The Paint (Non-RA)", "layup"): "contested",
    ("In The Paint (Non-RA)", "hook"): "contested",
    ("In The Paint (Non-RA)", "pull_up"): "contested",
    ("In The Paint (Non-RA)", "catch_and_shoot"): "contested",
    ("In The Paint (Non-RA)", "tip"): "contested",
    ("In The Paint (Non-RA)", "other"): "contested",
    ("Mid-Range", "pull_up"): "contested",
    ("Mid-Range", "catch_and_shoot"): "open",
    ("Mid-Range", "dunk"): "contested",
    ("Mid-Range", "layup"): "contested",
    ("Mid-Range", "hook"): "contested",
    ("Mid-Range", "tip"): "contested",
    ("Mid-Range", "other"): "open",
    ("Left Corner 3", "catch_and_shoot"): "open",
    ("Left Corner 3", "pull_up"): "open",
    ("Left Corner 3", "other"): "open",
    ("Right Corner 3", "catch_and_shoot"): "open",
    ("Right Corner 3", "pull_up"): "open",
    ("Right Corner 3", "other"): "open",
    ("Above the Break 3", "catch_and_shoot"): "open",
    ("Above the Break 3", "pull_up"): "contested",
    ("Above the Break 3", "other"): "open",
    ("Backcourt", "catch_and_shoot"): "open",
    ("Backcourt", "other"): "open",
}


def engineer_features(df):
    """Transform raw ShotChartDetail DataFrame into model-ready features."""
    df = df.copy()

    df["shot_angle"] = np.degrees(np.arctan2(df["LOC_X"].abs(), df["LOC_Y"] + 52.5))
    df["loc_x"] = df["LOC_X"]
    df["loc_y"] = df["LOC_Y"]
    df["shot_distance"] = df["SHOT_DISTANCE"].astype(float)
    df["is_3pt"] = (df["SHOT_TYPE"] == "3PT Field Goal").astype(int)

    df["action_type_group"] = df["ACTION_TYPE"].map(ACTION_TYPE_MAP).fillna("other")

    df["period"] = df["PERIOD"].astype(int)
    df["minutes_remaining"] = df["MINUTES_REMAINING"].astype(int)
    df["seconds_remaining"] = df["SECONDS_REMAINING"].astype(int)

    periods_left = (4 - df["period"]).clip(lower=0)
    df["seconds_left_in_game"] = (
        periods_left * 720
        + df["minutes_remaining"] * 60
        + df["seconds_remaining"]
    )
    df["is_clutch"] = (
        (df["period"] >= 4) & (df["seconds_left_in_game"] <= 120)
    ).astype(int)

    zone_le = LabelEncoder()
    area_le = LabelEncoder()
    range_le = LabelEncoder()
    action_le = LabelEncoder()

    df["shot_zone_basic_enc"] = zone_le.fit_transform(df["SHOT_ZONE_BASIC"].fillna("Unknown"))
    df["shot_zone_area_enc"] = area_le.fit_transform(df["SHOT_ZONE_AREA"].fillna("Unknown"))
    df["shot_zone_range_enc"] = range_le.fit_transform(df["SHOT_ZONE_RANGE"].fillna("Unknown"))
    df["action_type_group_enc"] = action_le.fit_transform(df["action_type_group"])

    encoders = {
        "zone": zone_le,
        "area": area_le,
        "range": range_le,
        "action": action_le,
    }

    X = df[FEATURE_COLS].astype(float)
    y = df["SHOT_MADE_FLAG"].astype(int)

    return X, y, df, encoders


def apply_encoders(df, encoders):
    """Apply pre-fitted encoders (from training) to a new DataFrame."""
    df = df.copy()

    df["shot_angle"] = np.degrees(np.arctan2(df["LOC_X"].abs(), df["LOC_Y"] + 52.5))
    df["loc_x"] = df["LOC_X"]
    df["loc_y"] = df["LOC_Y"]
    df["shot_distance"] = df["SHOT_DISTANCE"].astype(float)
    df["is_3pt"] = (df["SHOT_TYPE"] == "3PT Field Goal").astype(int)
    df["action_type_group"] = df["ACTION_TYPE"].map(ACTION_TYPE_MAP).fillna("other")

    df["period"] = df["PERIOD"].astype(int)
    df["minutes_remaining"] = df["MINUTES_REMAINING"].astype(int)
    df["seconds_remaining"] = df["SECONDS_REMAINING"].astype(int)

    periods_left = (4 - df["period"]).clip(lower=0)
    df["seconds_left_in_game"] = (
        periods_left * 720
        + df["minutes_remaining"] * 60
        + df["seconds_remaining"]
    )
    df["is_clutch"] = (
        (df["period"] >= 4) & (df["seconds_left_in_game"] <= 120)
    ).astype(int)

    def _safe_transform(le, col):
        known = set(le.classes_)
        return le.transform([v if v in known else le.classes_[0] for v in col])

    df["shot_zone_basic_enc"] = _safe_transform(encoders["zone"], df["SHOT_ZONE_BASIC"].fillna("Unknown"))
    df["shot_zone_area_enc"] = _safe_transform(encoders["area"], df["SHOT_ZONE_AREA"].fillna("Unknown"))
    df["shot_zone_range_enc"] = _safe_transform(encoders["range"], df["SHOT_ZONE_RANGE"].fillna("Unknown"))
    df["action_type_group_enc"] = _safe_transform(encoders["action"], df["action_type_group"])

    return df[FEATURE_COLS].astype(float), df


def infer_defender_pressure(df):
    """Map (SHOT_ZONE_BASIC, action_type_group) to 'contested' or 'open'."""
    df = df.copy()
    df["defender_pressure"] = df.apply(
        lambda r: DEFENDER_PRESSURE_MAP.get(
            (r.get("SHOT_ZONE_BASIC", ""), r.get("action_type_group", "")), "open"
        ),
        axis=1,
    )
    return df


def assign_defender_pressure(shots_df, dfga_df=None):
    """
    Assign defender_pressure using real CLOSE_DEF_DIST from DFGA shot chart where available.
    Threshold: < 4 feet -> 'contested', >= 4 feet -> 'open'.
    Falls back to zone/action-type heuristic for shots without tracking data.
    """
    shots_df = shots_df.copy()

    if dfga_df is not None and not dfga_df.empty and "CLOSE_DEF_DIST" in dfga_df.columns:
        # Normalise join keys to the same string format
        shots_df["GAME_ID"] = shots_df["GAME_ID"].astype(str).str.zfill(10)
        shots_df["GAME_EVENT_ID"] = shots_df["GAME_EVENT_ID"].astype(str)

        dfga_slim = dfga_df[["GAME_ID", "GAME_EVENT_ID", "CLOSE_DEF_DIST"]].copy()
        dfga_slim["GAME_ID"] = dfga_slim["GAME_ID"].astype(str).str.zfill(10)
        dfga_slim["GAME_EVENT_ID"] = dfga_slim["GAME_EVENT_ID"].astype(str)
        dfga_slim = dfga_slim.drop_duplicates(subset=["GAME_ID", "GAME_EVENT_ID"])

        shots_df = shots_df.merge(dfga_slim, on=["GAME_ID", "GAME_EVENT_ID"], how="left")

        has_dist = shots_df["CLOSE_DEF_DIST"].notna()
        shots_df.loc[has_dist & (shots_df["CLOSE_DEF_DIST"] < 4), "defender_pressure"] = "contested"
        shots_df.loc[has_dist & (shots_df["CLOSE_DEF_DIST"] >= 4), "defender_pressure"] = "open"

        # Fallback heuristic for shots without tracking data
        no_dist = ~has_dist
        if no_dist.any():
            fallback = infer_defender_pressure(shots_df[no_dist].copy())
            shots_df.loc[no_dist, "defender_pressure"] = fallback["defender_pressure"].values
    else:
        shots_df = infer_defender_pressure(shots_df)

    return shots_df


def add_score_margin(shots_df, pbp_df):
    """
    Join shots to play-by-play to get score margin at time of shot.
    Uses GAME_ID + PERIOD + closest clock match.
    """
    shots_df = shots_df.copy()

    def parse_clock(clock_str):
        if pd.isna(clock_str):
            return None
        # Format: "PT05M30.00S" or "5:30"
        clock_str = str(clock_str)
        if clock_str.startswith("PT"):
            clock_str = clock_str[2:].replace("M", ":").replace("S", "").split(".")[0]
        parts = clock_str.split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        return None

    pbp_df = pbp_df.copy()
    pbp_df["clock_seconds"] = pbp_df["clock"].apply(parse_clock)
    pbp_df["scoreHome"] = pd.to_numeric(pbp_df["scoreHome"], errors="coerce").fillna(0)
    pbp_df["scoreAway"] = pd.to_numeric(pbp_df["scoreAway"], errors="coerce").fillna(0)
    pbp_df["score_margin_home"] = pbp_df["scoreHome"] - pbp_df["scoreAway"]
    pbp_df["GAME_ID"] = pbp_df["gameId"].astype(str).str.zfill(10)

    shots_df["shot_clock_seconds"] = (
        shots_df["MINUTES_REMAINING"].astype(int) * 60
        + shots_df["SECONDS_REMAINING"].astype(int)
    )

    merged_rows = []
    for game_id, shot_group in shots_df.groupby("GAME_ID"):
        pbp_game = pbp_df[pbp_df["GAME_ID"] == str(game_id)]
        if pbp_game.empty:
            shot_group["score_margin"] = 0
            shot_group["is_close_game"] = False
            merged_rows.append(shot_group)
            continue

        for period, period_shots in shot_group.groupby("PERIOD"):
            pbp_period = pbp_game[pbp_game["period"] == period].copy()
            if pbp_period.empty:
                period_shots = period_shots.copy()
                period_shots["score_margin"] = 0
                period_shots["is_close_game"] = False
                merged_rows.append(period_shots)
                continue

            # Sort ascending by clock_seconds (lower = later in the period).
            # For each shot, find the most recent PBP event that happened BEFORE it:
            # that means the smallest pbp clock_seconds that is still >= shot_clock_seconds
            # (more time remaining = earlier in the period = before the shot).
            pbp_sorted = (
                pbp_period
                .dropna(subset=["clock_seconds"])
                .sort_values("clock_seconds")
                [["clock_seconds", "score_margin_home"]]
                .rename(columns={"clock_seconds": "pbp_clock_seconds"})
            )
            shots_sorted = period_shots.sort_values("shot_clock_seconds")

            # direction="forward": for each shot, pick smallest pbp_clock >= shot_clock
            merged = pd.merge_asof(
                shots_sorted,
                pbp_sorted,
                left_on="shot_clock_seconds",
                right_on="pbp_clock_seconds",
                direction="forward",
            )
            merged["score_margin"] = merged["score_margin_home"].fillna(0).astype(int)
            merged["is_close_game"] = merged["score_margin"].abs() <= 5
            merged_rows.append(merged)

    if not merged_rows:
        shots_df["score_margin"] = 0
        shots_df["is_close_game"] = False
        return shots_df
    return pd.concat(merged_rows, ignore_index=True)
