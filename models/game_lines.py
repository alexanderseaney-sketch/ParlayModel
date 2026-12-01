"""
Game-level picks: who wins (moneyline) and who covers (point spread).

Honest design note (walk-forward tests in backtesting/backtest_game_lines.py, 2018-2026):
the betting market is the best forecaster of NFL games we can get for free. Its
favorite won 66.6% of games (log loss 0.609). Our own models did worse:
  - repo Elo:                           63.4% winners, log loss 0.636
  - Elo + EPA/QB/rest ridge model:      64.3% winners, log loss 0.632
  - that model with the market added:   no better than the market alone
Against the spread no model beat 52.4% (the -110 break-even) in a stable way; the
"model disagrees by 4+ points" bets hit 53-57% in 2018-24 and then 39-44% in 2025-26.

So this module is market-first: it turns the consensus lines in schedules.csv into
fair (no-vig) chances, which is what a pick or a parlay should be judged against.
The use is price shopping: on a prediction market (Underdog Predict / Kalshi), a
contract is only worth buying when its price in cents is below the fair chance here
minus fees. Elo is kept as a second opinion only.

Usage:
    python models/game_lines.py            # next week with lines
    python models/game_lines.py 2026 13    # a given week
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.elo_baseline import EloRatings

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def load_schedules(path: str = None) -> pd.DataFrame:
    s = pd.read_csv(path or os.path.join(RAW_DIR, "schedules.csv"))
    for c in ("home_team", "away_team"):
        s[c] = s[c].replace(TEAM_FIX)
    return s.sort_values(["season", "week", "gameday", "gametime"]).reset_index(drop=True)


def implied_prob(ml) -> np.ndarray:
    """American odds -> implied probability (vig still in)."""
    ml = np.asarray(ml, dtype=float)
    ml = np.where(np.abs(ml) < 100, np.nan, ml)  # a few bad rows in old schedules
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0))


def no_vig_home_prob(home_ml, away_ml) -> np.ndarray:
    h, a = implied_prob(home_ml), implied_prob(away_ml)
    return h / (h + a)


def spread_residuals(sched: pd.DataFrame) -> np.ndarray:
    """Historical (home margin - closing spread). Used for alt-spread chances instead
    of a normal curve, because key numbers (3, 7) make the normal curve wrong by up
    to 4 points of probability."""
    g = sched.dropna(subset=["result", "spread_line"])
    r = (g["result"] - g["spread_line"]).to_numpy()
    # Mirrored so the market spread itself is exactly 50/50 (home teams covered 48.5%
    # in 2018-26, but that gap is not stable enough to price in).
    return np.concatenate([r, -r])


def cover_prob(margin_line: float, spread_line: float, resid: np.ndarray, side: str = "home") -> float:
    """Chance the home (or away) team beats `margin_line`, given the market spread.
    margin_line uses nflverse convention: home margin. Home -3.5 means margin_line=3.5.
    Pushes are split out (counted as half) so 'fair' matches a pushless contract."""
    x = margin_line - spread_line
    over = (resid > x).mean() + 0.5 * (resid == x).mean()
    return float(over if side == "home" else 1 - over)


def elo_through(sched: pd.DataFrame, season: int, week: int) -> EloRatings:
    """Elo ratings built from every game played before (season, week)."""
    elo, cur = EloRatings(), None
    played = sched.dropna(subset=["home_score", "away_score"])
    played = played[(played["season"] < season) | ((played["season"] == season) & (played["week"] < week))]
    for _, g in played.iterrows():
        if cur is not None and g["season"] != cur:
            elo.regress_to_mean()
        cur = g["season"]
        elo.update(g["home_team"], g["away_team"], g["home_score"], g["away_score"])
    if cur is not None and cur < season:
        elo.regress_to_mean()
    return elo


def week_lines(season: int = None, week: int = None, sched: pd.DataFrame = None) -> pd.DataFrame:
    """One row per game: favorite, fair win chance, spread, fair cover chance, Elo view."""
    sched = load_schedules() if sched is None else sched
    if season is None:
        today = pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d")
        upcoming = sched[(sched["gameday"] >= today) & sched["home_moneyline"].notna()]
        if upcoming.empty:
            return pd.DataFrame()
        season, week = int(upcoming.iloc[0]["season"]), int(upcoming.iloc[0]["week"])
    wk = sched[(sched["season"] == season) & (sched["week"] == week) & sched["home_moneyline"].notna()].copy()
    if wk.empty:
        return pd.DataFrame()
    resid = spread_residuals(sched[(sched["season"] < season) | (sched["week"] < week)])
    elo = elo_through(sched, season, week)
    rows = []
    for _, g in wk.iterrows():
        p_home = float(no_vig_home_prob(g["home_moneyline"], g["away_moneyline"]))
        fav_home = p_home >= 0.5
        fav, dog = (g["home_team"], g["away_team"]) if fav_home else (g["away_team"], g["home_team"])
        sp = float(g["spread_line"])
        e = elo.predict(g["home_team"], g["away_team"])
        e_home = e["home_win_prob"]
        rows.append({
            "game_id": g["game_id"], "gameday": g["gameday"], "gametime": g["gametime"],
            "away": g["away_team"], "home": g["home_team"],
            "away_qb": g.get("away_qb_name"), "home_qb": g.get("home_qb_name"),
            "favorite": fav, "underdog": dog,
            "fav_win_prob": round(max(p_home, 1 - p_home), 3),
            "fav_ml": g["home_moneyline"] if fav_home else g["away_moneyline"],
            "fav_spread": f"{fav} -{abs(sp):g}" if sp != 0 else "PK",
            # chance the favorite covers / the underdog covers, pushes split
            "fav_cover_prob": round(cover_prob(sp, sp, resid, "home" if fav_home else "away") if sp else 0.5, 3),
            # alt spreads: chance the favorite wins by more than 3 / 7 points
            "fav_by_3plus_prob": round(cover_prob(3.0 if fav_home else -3.0, sp, resid, "home" if fav_home else "away"), 3),
            "fav_by_7plus_prob": round(cover_prob(7.0 if fav_home else -7.0, sp, resid, "home" if fav_home else "away"), 3),
            "total": g["total_line"],
            "elo_fav_win_prob": round(e_home if fav_home else 1 - e_home, 3),
            "elo_agrees": (e_home >= 0.5) == fav_home,
            # Elo's margin minus the market's, from the favorite's side. 4+ either way is
            # the only angle worth tracking (53% ATS 2018-26, n=511, lost in 2023 and
            # 2025): a watch-list test, NOT a proven edge.
            "elo_gap_pts": round((-e["implied_home_spread"] - sp) * (1 if fav_home else -1), 1),
        })
    return pd.DataFrame(rows)


def parlay_fair_prob(probs) -> float:
    """Cross-game legs are close to independent (market favorite wins did not correlate
    with game totals in the 2014-26 test). Same-game ML + spread legs are NOT
    independent; don't multiply those."""
    return float(np.prod(list(probs)))


def worth_buying(price_cents: float, fair_prob: float, fee_cents: float = 2.0) -> float:
    """Edge per $1 contract on a prediction market: fair chance minus price and fees.
    Positive means the contract is cheap vs the consensus market."""
    return round(fair_prob - (price_cents + fee_cents) / 100.0, 3)


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:3]]
    df = week_lines(*args) if len(args) == 2 else week_lines()
    if df.empty:
        print("No games with lines found.")
    else:
        cols = ["gameday", "gametime", "away", "home", "favorite", "fav_win_prob", "fav_spread",
                "fav_cover_prob", "fav_by_3plus_prob", "fav_by_7plus_prob", "total", "elo_fav_win_prob", "elo_gap_pts"]
        print(df[cols].to_string(index=False))
