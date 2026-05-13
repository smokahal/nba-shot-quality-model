"""
NBA Shot Quality Model
======================
Usage:
  python main.py train
      Fetch shot data for 2021-22 to 2023-24, train XGBoost model, save to models/

  python main.py analyze "LeBron James"
      Show shot chart for player (all shots, scatter view)

  python main.py analyze "Stephen Curry" --mode open
      Show only open shots

  python main.py analyze "Giannis Antetokounmpo" --mode clutch
      Show only clutch-situation shots (Q4 / OT, <=2 min)

  python main.py analyze "Kevin Durant" --mode close_game
      Show only shots taken in close games (score margin <= 5)

  python main.py analyze "Jayson Tatum" --mode contested --chart hexbin
      Hexbin heat map of contested shots

  python main.py analyze "Nikola Jokic" --season 2023-24
      Restrict analysis to a single season

Flags:
  --mode      all | open | contested | clutch | close_game  (default: all)
  --chart     scatter | hexbin                              (default: scatter)
  --season    e.g. 2023-24                                  (default: all 3 seasons)
"""

import argparse
import os
import pickle

SEASONS = ["2021-22", "2022-23", "2023-24"]
CACHE_DIR = "data/cache"
MODEL_DIR = "models"


def cmd_train(args):
    from src.fetch_data import fetch_shot_data
    from src.features import engineer_features
    from src.train import train_model

    print("=== NBA Shot Quality Model — Training Pipeline ===\n")
    print(f"Seasons: {SEASONS}")
    print(f"This will fetch data for all 30 teams × 3 seasons.")
    print(f"Cached data lives in '{CACHE_DIR}/' — subsequent runs are instant.\n")

    print("Fetching shot data...")
    shots_df = fetch_shot_data(SEASONS, CACHE_DIR)
    print(f"\nTotal shots loaded: {len(shots_df):,}")

    print("\nEngineering features...")
    X, y, shots_df, encoders = engineer_features(shots_df)
    print(f"Feature matrix: {X.shape}")
    print(f"Make rate: {y.mean():.3f}")

    # Save encoders alongside the model
    os.makedirs(MODEL_DIR, exist_ok=True)
    encoders_path = os.path.join(MODEL_DIR, "encoders.pkl")
    with open(encoders_path, "wb") as f:
        pickle.dump(encoders, f)
    print(f"Encoders saved to {encoders_path}")

    # Use season as stratification column if available
    seasons_col = shots_df["SEASON"] if "SEASON" in shots_df.columns else None

    print("\nTraining model...")
    model = train_model(X, y, seasons_col=seasons_col, model_dir=MODEL_DIR)
    print("\nTraining complete.")


def cmd_analyze(args):
    from src.player_analysis import analyze_player

    analyze_player(
        player_name=args.player,
        seasons=SEASONS,
        mode=args.mode,
        chart_type=args.chart,
        model_dir=MODEL_DIR,
        cache_dir=CACHE_DIR,
        season_filter=args.season,
    )


def main():
    parser = argparse.ArgumentParser(
        description="NBA Shot Quality Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # train subcommand
    subparsers.add_parser("train", help="Fetch data and train the XGBoost model")

    # analyze subcommand
    analyze_parser = subparsers.add_parser("analyze", help="Analyze a player's shot quality")
    analyze_parser.add_argument("player", type=str, help="Player name, e.g. 'Stephen Curry'")
    analyze_parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "open", "contested", "clutch", "close_game"],
        help="Filter shots by situation (default: all)",
    )
    analyze_parser.add_argument(
        "--chart",
        type=str,
        default="scatter",
        choices=["scatter", "hexbin"],
        help="Chart style (default: scatter)",
    )
    analyze_parser.add_argument(
        "--season",
        type=str,
        default=None,
        help="Restrict to a single season, e.g. 2023-24",
    )

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "analyze":
        cmd_analyze(args)


if __name__ == "__main__":
    main()
