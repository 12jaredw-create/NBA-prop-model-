"""
End-to-end NBA Field Goal Attempts (FGA) modeling pipeline for +EV prop detection.

Requirements covered:
- Data ingestion via nba_api and The Odds API (requests)
- Feature engineering for pace/defense/minutes trends
- Poisson regression using statsmodels
- Exact over/under probabilities via scipy.stats.poisson
- EV% calculation against market implied probabilities
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from nba_api.stats.endpoints import leaguegamelog, leaguedashteamstats, playergamelog
from scipy.stats import poisson


# -----------------------------
# Configuration placeholders
# -----------------------------
ODDS_API_KEY = "YOUR_ODDS_API_KEY_HERE"
ODDS_API_BASE = "https://api.the-odds-api.com/v4/sports"
SPORT_KEY = "basketball_nba"
REGIONS = "us"
BOOKMAKER = "draftkings"  # change to your preferred sportsbook key
MARKET = "player_field_goals"  # this may vary by Odds API plan/market naming


@dataclass
class PropBet:
    player_name: str
    matchup: str
    line: float
    over_american_odds: int
    under_american_odds: int


# -----------------------------
# Utilities
# -----------------------------
def american_to_implied_prob(american_odds: int) -> float:
    """Convert American odds to implied probability (not vig-adjusted)."""
    if american_odds > 0:
        return 100 / (american_odds + 100)
    return abs(american_odds) / (abs(american_odds) + 100)


def expected_value_pct(model_prob: float, american_odds: int) -> float:
    """
    Compute expected value as a percentage of stake.

    EV% = p(win) * payout_multiple - p(lose)
    where payout_multiple is net profit per 1 unit staked.
    """
    payout_multiple = american_odds / 100 if american_odds > 0 else 100 / abs(american_odds)
    ev = model_prob * payout_multiple - (1 - model_prob)
    return ev * 100


def normalize_matchup_to_opponent(matchup: str, team_abbrev: str) -> Optional[str]:
    """Parse opponent abbreviation from nba_api MATCHUP strings like 'LAL vs. BOS' or 'LAL @ BOS'."""
    if not isinstance(matchup, str):
        return None
    parts = matchup.replace("vs.", "vs").split()
    if len(parts) < 3:
        return None
    # Usually format: TEAM vs OPP or TEAM @ OPP
    candidate = parts[-1]
    return candidate if candidate != team_abbrev else None


# -----------------------------
# Data ingestion
# -----------------------------
def fetch_player_game_logs(player_id: int, season: str = "2024-25") -> pd.DataFrame:
    """Pull historical player game logs from nba_api."""
    logs = playergamelog.PlayerGameLog(player_id=player_id, season=season).get_data_frames()[0]
    logs["GAME_DATE"] = pd.to_datetime(logs["GAME_DATE"])
    logs = logs.sort_values("GAME_DATE").reset_index(drop=True)
    return logs


def fetch_team_context(season: str = "2024-25") -> pd.DataFrame:
    """Pull team pace and defensive rating from nba_api league team stats."""
    team_stats = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="PerGame",
    ).get_data_frames()[0]

    cols_needed = ["TEAM_ID", "TEAM_ABBREVIATION", "PACE", "DEF_RATING"]
    missing = [c for c in cols_needed if c not in team_stats.columns]
    if missing:
        raise KeyError(f"Required team stat columns missing from nba_api response: {missing}")

    return team_stats[cols_needed].rename(
        columns={
            "TEAM_ABBREVIATION": "TEAM_ABBREV",
            "PACE": "Team_Pace",
            "DEF_RATING": "Team_Defensive_Rating",
        }
    )


def fetch_live_fga_props(api_key: str) -> List[PropBet]:
    """
    Pull upcoming player field goal props from The Odds API.

    NOTE: Market keys can vary by subscription tier and API changes.
    Validate MARKET constant with your account docs/dashboard.
    """
    url = f"{ODDS_API_BASE}/{SPORT_KEY}/odds"
    params = {
        "apiKey": api_key,
        "regions": REGIONS,
        "markets": MARKET,
        "bookmakers": BOOKMAKER,
        "oddsFormat": "american",
        "dateFormat": "iso",
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    events = resp.json()

    props: List[PropBet] = []
    for event in events:
        home = event.get("home_team", "")
        away = event.get("away_team", "")
        matchup = f"{away} @ {home}"

        for bookmaker in event.get("bookmakers", []):
            for market in bookmaker.get("markets", []):
                if market.get("key") != MARKET:
                    continue

                # Group outcomes by (player, line)
                grouped: Dict[Tuple[str, float], Dict[str, int]] = {}
                for outcome in market.get("outcomes", []):
                    player = outcome.get("description") or outcome.get("name")
                    side = (outcome.get("name") or "").lower()  # usually 'Over'/'Under'
                    line = float(outcome.get("point")) if outcome.get("point") is not None else None
                    price = outcome.get("price")

                    if not player or line is None or price is None:
                        continue

                    key = (player, line)
                    grouped.setdefault(key, {})[side] = int(price)

                for (player, line), side_prices in grouped.items():
                    if "over" in side_prices and "under" in side_prices:
                        props.append(
                            PropBet(
                                player_name=player,
                                matchup=matchup,
                                line=line,
                                over_american_odds=side_prices["over"],
                                under_american_odds=side_prices["under"],
                            )
                        )

    return props


# -----------------------------
# Feature engineering
# -----------------------------
def build_feature_table(player_logs: pd.DataFrame, team_context: pd.DataFrame) -> pd.DataFrame:
    """Merge player game logs with team and opponent context; engineer model features."""
    df = player_logs.copy()

    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce")
    df["FGA"] = pd.to_numeric(df["FGA"], errors="coerce")

    df["Player_Season_Avg_FGA"] = df["FGA"].expanding().mean().shift(1)
    df["Minutes_Played_Trend"] = df["MIN"].rolling(window=5, min_periods=2).mean().shift(1)

    if "TEAM_ABBREVIATION" in df.columns:
        df = df.rename(columns={"TEAM_ABBREVIATION": "TEAM_ABBREV"})

    df["OPP_ABBREV"] = df.apply(
        lambda r: normalize_matchup_to_opponent(r.get("MATCHUP"), r.get("TEAM_ABBREV")),
        axis=1,
    )

    # Merge team pace for player's own team
    df = df.merge(
        team_context[["TEAM_ABBREV", "Team_Pace"]],
        on="TEAM_ABBREV",
        how="left",
    )

    # Merge opponent pace/def rating
    opp = team_context[["TEAM_ABBREV", "Team_Pace", "Team_Defensive_Rating"]].rename(
        columns={
            "TEAM_ABBREV": "OPP_ABBREV",
            "Team_Pace": "Opponent_Pace",
            "Team_Defensive_Rating": "Opponent_Defensive_Rating",
        }
    )
    df = df.merge(opp, on="OPP_ABBREV", how="left")

    model_cols = [
        "FGA",
        "Player_Season_Avg_FGA",
        "Team_Pace",
        "Opponent_Pace",
        "Opponent_Defensive_Rating",
        "Minutes_Played_Trend",
    ]
    df = df.dropna(subset=model_cols).reset_index(drop=True)
    return df


# -----------------------------
# Modeling
# -----------------------------
def fit_poisson_fga_model(feature_df: pd.DataFrame):
    """
    Fit Poisson GLM where E[FGA|X] = lambda = exp(X * beta).

    Poisson is natural for count outcomes like shot attempts, and the log link
    ensures lambda (expected FGA) stays positive.
    """
    y = feature_df["FGA"]
    X = feature_df[
        [
            "Player_Season_Avg_FGA",
            "Team_Pace",
            "Opponent_Pace",
            "Opponent_Defensive_Rating",
            "Minutes_Played_Trend",
        ]
    ]
    X = sm.add_constant(X)

    model = sm.GLM(y, X, family=sm.families.Poisson())
    results = model.fit()
    return results


def project_player_lambda(model_results, upcoming_features: pd.DataFrame) -> float:
    """Project expected FGA (lambda) for one upcoming matchup row."""
    X_new = sm.add_constant(upcoming_features, has_constant="add")
    pred = model_results.predict(X_new)
    return float(pred.iloc[0])


# -----------------------------
# Betting logic
# -----------------------------
def poisson_over_under_probs(lmbda: float, line: float) -> Tuple[float, float]:
    """
    Compute exact probabilities for integer FGA counts around a half-point line.

    For a line like 18.5:
    - Over wins when FGA >= 19 => 1 - CDF(18)
    - Under wins when FGA <= 18 => CDF(18)

    If the line is a whole number (rare for props), this treats pushes explicitly.
    """
    if line % 1 == 0.5:
        k = math.floor(line)
        p_under = poisson.cdf(k, lmbda)
        p_over = 1 - p_under
        return p_over, p_under

    # whole-number line: push at exactly line
    k = int(line)
    p_under = poisson.cdf(k - 1, lmbda)
    p_over = 1 - poisson.cdf(k, lmbda)
    return p_over, p_under


def evaluate_prop_ev(lmbda: float, prop: PropBet) -> Dict[str, float]:
    """Calculate model probabilities, implied probabilities, and EV% for over and under."""
    p_over_model, p_under_model = poisson_over_under_probs(lmbda, prop.line)

    p_over_implied = american_to_implied_prob(prop.over_american_odds)
    p_under_implied = american_to_implied_prob(prop.under_american_odds)

    ev_over = expected_value_pct(p_over_model, prop.over_american_odds)
    ev_under = expected_value_pct(p_under_model, prop.under_american_odds)

    return {
        "lambda": lmbda,
        "line": prop.line,
        "p_over_model": p_over_model,
        "p_under_model": p_under_model,
        "p_over_implied": p_over_implied,
        "p_under_implied": p_under_implied,
        "ev_over_pct": ev_over,
        "ev_under_pct": ev_under,
    }


def flag_plus_ev_bets(prop_results: List[Tuple[PropBet, Dict[str, float]]], threshold_pct: float = 3.0) -> None:
    """Print any over/under side with EV above threshold."""
    print(f"\nBets flagged above +{threshold_pct:.1f}% EV:\n")
    found = False
    for prop, metrics in prop_results:
        if metrics["ev_over_pct"] > threshold_pct:
            found = True
            print(
                f"OVER | {prop.player_name} | {prop.matchup} | Line {prop.line} | "
                f"Odds {prop.over_american_odds:+d} | Lambda {metrics['lambda']:.2f} | "
                f"Model P={metrics['p_over_model']:.3f} | EV={metrics['ev_over_pct']:.2f}%"
            )

        if metrics["ev_under_pct"] > threshold_pct:
            found = True
            print(
                f"UNDER | {prop.player_name} | {prop.matchup} | Line {prop.line} | "
                f"Odds {prop.under_american_odds:+d} | Lambda {metrics['lambda']:.2f} | "
                f"Model P={metrics['p_under_model']:.3f} | EV={metrics['ev_under_pct']:.2f}%"
            )

    if not found:
        print("No props met the EV threshold.")


# -----------------------------
# End-to-end orchestration
# -----------------------------
def run_pipeline_for_player(player_id: int, season: str = "2024-25") -> None:
    """
    End-to-end run for a player:
    1) Ingest historical logs/team context
    2) Build features and fit Poisson model
    3) Pull live props
    4) Score each available prop and flag +EV edges

    In production, you would map player names from odds feed to player IDs and run
    this for multiple players with a cached feature store.
    """
    player_logs = fetch_player_game_logs(player_id=player_id, season=season)
    team_context = fetch_team_context(season=season)

    feature_df = build_feature_table(player_logs, team_context)
    if len(feature_df) < 15:
        raise ValueError("Not enough historical rows after feature engineering to fit stable model.")

    poisson_results = fit_poisson_fga_model(feature_df)

    # Upcoming features placeholder:
    # Replace this with your actual pregame estimate row for the player/opponent.
    upcoming_features = pd.DataFrame(
        [
            {
                "Player_Season_Avg_FGA": feature_df["Player_Season_Avg_FGA"].iloc[-1],
                "Team_Pace": feature_df["Team_Pace"].iloc[-1],
                "Opponent_Pace": feature_df["Opponent_Pace"].iloc[-1],
                "Opponent_Defensive_Rating": feature_df["Opponent_Defensive_Rating"].iloc[-1],
                "Minutes_Played_Trend": feature_df["Minutes_Played_Trend"].iloc[-1],
            }
        ]
    )

    lambda_proj = project_player_lambda(poisson_results, upcoming_features)

    live_props = fetch_live_fga_props(api_key=ODDS_API_KEY)

    # Simple name filter placeholder. In production use robust player-id mapping.
    player_name = player_logs["PLAYER_NAME"].iloc[0] if "PLAYER_NAME" in player_logs.columns else ""
    candidate_props = [p for p in live_props if p.player_name.lower() == player_name.lower()]

    results = [(prop, evaluate_prop_ev(lambda_proj, prop)) for prop in candidate_props]

    print(poisson_results.summary())
    flag_plus_ev_bets(results, threshold_pct=3.0)


if __name__ == "__main__":
    # Example placeholder player ID (LeBron James). Replace with your desired player.
    EXAMPLE_PLAYER_ID = 2544

    try:
        run_pipeline_for_player(player_id=EXAMPLE_PLAYER_ID, season="2024-25")
    except Exception as exc:
        print(f"Pipeline failed: {exc}")
