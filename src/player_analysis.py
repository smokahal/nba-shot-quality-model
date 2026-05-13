import os
import pickle
import pandas as pd

from src.fetch_data import (
    get_player_id,
    fetch_player_shots,
    fetch_play_by_play,
    fetch_player_defender_stats,
)
from src.features import apply_encoders, infer_defender_pressure, add_score_margin
from src.train import load_model
from src.visualize import plot_shot_chart, plot_hexbin_chart, plot_zone_breakdown

SEASONS = ["2021-22", "2022-23", "2023-24"]


def _build_filter(df, mode):
    """Return a boolean mask based on the chosen analysis mode."""
    if mode == "all":
        return pd.Series([True] * len(df), index=df.index)
    elif mode == "open":
        return df["defender_pressure"] == "open"
    elif mode == "contested":
        return df["defender_pressure"] == "contested"
    elif mode == "clutch":
        return df["is_clutch"] == 1
    elif mode == "close_game":
        return df.get("is_close_game", pd.Series([False] * len(df))).astype(bool)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose: all, open, contested, clutch, close_game")


def analyze_player(
    player_name,
    seasons=None,
    mode="all",
    chart_type="scatter",
    model_dir="models",
    cache_dir="data/cache",
    season_filter=None,
):
    """
    Full pipeline for player shot quality analysis.

    player_name:   e.g. "Stephen Curry"
    seasons:       list of seasons to pull data from (default: SEASONS)
    mode:          one of: all, open, contested, clutch, close_game
    chart_type:    "scatter" or "hexbin"
    season_filter: single season string to restrict display (e.g. "2023-24")
    """
    if seasons is None:
        seasons = SEASONS

    print(f"\nLooking up player: {player_name}")
    player_id, full_name = get_player_id(player_name)
    print(f"Found: {full_name} (ID: {player_id})")

    print(f"Fetching shot data for {full_name}...")
    shots_df = fetch_player_shots(player_id, seasons, cache_dir)

    if shots_df.empty:
        print(f"No shot data found for {full_name}.")
        return

    print(f"Total shots loaded: {len(shots_df)}")

    # Load model + encoders
    model = load_model(model_dir)
    encoders_path = os.path.join(model_dir, "encoders.pkl")
    if not os.path.exists(encoders_path):
        raise FileNotFoundError(
            f"Encoders not found at {encoders_path}. Run 'python main.py train' first."
        )
    with open(encoders_path, "rb") as f:
        encoders = pickle.load(f)

    # Feature engineering
    X, shots_df = apply_encoders(shots_df, encoders)

    # Infer defender pressure heuristic
    shots_df = infer_defender_pressure(shots_df)

    # Add score margin if mode requires it
    needs_score = mode == "close_game"
    if needs_score:
        print("Fetching play-by-play for score margin (this may take a moment)...")
        game_ids = shots_df["GAME_ID"].unique().tolist()
        pbp_df = fetch_play_by_play(game_ids, cache_dir)
        if not pbp_df.empty:
            shots_df = add_score_margin(shots_df, pbp_df)
        else:
            print("Warning: no play-by-play data found; is_close_game will default to False.")
            shots_df["is_close_game"] = False

    # Optional: restrict to a specific season for display
    if season_filter:
        shots_df = shots_df[shots_df["SEASON"] == season_filter].reset_index(drop=True)
        X = X.loc[shots_df.index].reset_index(drop=True)
        if shots_df.empty:
            print(f"No shots found for season {season_filter}.")
            return

    # Build filter mask
    filter_mask = _build_filter(shots_df, mode)

    # Print defender stats (aggregate, from API)
    print(f"\nFetching defender proximity stats for {full_name}...")
    defender_stats = fetch_player_defender_stats(player_id, seasons)
    if defender_stats:
        print("\n  Aggregate shooting by closest defender distance:")
        print(f"  {'Range':<30} {'FGA':>6} {'FGM':>6} {'FG%':>7}")
        print("  " + "-" * 52)
        for dist, stats in defender_stats.items():
            print(f"  {dist:<30} {stats['FGA']:>6} {stats['FGM']:>6} {stats['FG_PCT']:>7.1%}")

    # Print overall summary
    subset = shots_df[filter_mask]
    if not subset.empty:
        xfg_all = model.predict_proba(X)[:, 1]
        shots_df["xFG"] = xfg_all
        subset = shots_df[filter_mask]
        actual_fg = subset["SHOT_MADE_FLAG"].mean()
        avg_xfg = subset["xFG"].mean()
        print(f"\n  Filter: '{mode}' | Shots: {len(subset)}")
        print(f"  Actual FG%: {actual_fg:.1%}  |  Model xFG%: {avg_xfg:.1%}")
        diff = actual_fg - avg_xfg
        print(f"  Shooting vs expectation: {'+' if diff >= 0 else ''}{diff:.1%}")

    # Build title
    season_label = season_filter if season_filter else f"{seasons[0]}–{seasons[-1]}"
    mode_label = {
        "all": "All Shots",
        "open": "Open Shots",
        "contested": "Contested Shots",
        "clutch": "Clutch Situations (Q4, ≤2 min)",
        "close_game": "Close Games (margin ≤5)",
    }.get(mode, mode)
    title = f"{full_name} | {season_label} | {mode_label}"

    # Shot chart
    print(f"\nGenerating {chart_type} shot chart...")
    if chart_type == "hexbin":
        plot_hexbin_chart(shots_df, model, X, title, filter_mask=filter_mask)
    else:
        plot_shot_chart(shots_df, model, X, title, filter_mask=filter_mask)

    # Zone breakdown bar chart
    plot_zone_breakdown(shots_df, model, X, full_name, filter_mask=filter_mask)
