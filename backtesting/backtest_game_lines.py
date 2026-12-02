"""
Walk-forward test: can our own models pick winners / spreads better than the market?

Uses only data/raw/schedules.csv (free nflverse lines: consensus moneylines and
spread, effectively the closing number). Every Elo prediction uses only games before
it. Writes backtesting/game_lines_backtest_summary.json.

The bigger EPA/QB/rest model was tested separately (backtesting/research_game_lines_epa.py,
needs nflverse play-by-play); its numbers are copied into the summary under "epa_model".

Usage:
    python backtesting/backtest_game_lines.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.elo_baseline import EloRatings
from models.game_lines import load_schedules, no_vig_home_prob

OUT = os.path.join(os.path.dirname(__file__), "game_lines_backtest_summary.json")
FIRST_TEST_SEASON = 2018

# From research_game_lines_epa.py run 2026-12-01 (2018-2026 wk 12, 2,396 games, ridge on
# Elo + EWM EPA off/def + pass/rush matchups + QB EPA + new-QB + rest + division,
# trained each season (each week in 2026) on earlier games only).
EPA_MODEL = {
    "games": 2396,
    "winner_acc": {"market": 0.666, "epa_model": 0.643, "elo": 0.634, "epa_model_plus_market": 0.665},
    "log_loss": {"market": 0.6088, "epa_model": 0.6320, "elo": 0.6356, "epa_model_plus_market": 0.6113},
    "margin_mae": {"market": 9.80, "epa_model": 10.19, "elo": 10.21},
    "ats_hit_by_edge": {"0+": [2337, 0.496], "3+": [766, 0.508], "4+": [456, 0.511], "5+": [272, 0.544]},
    "ats_edge4_by_season": {"2018": 0.571, "2019": 0.552, "2020": 0.5, "2021": 0.529, "2022": 0.462,
                            "2023": 0.488, "2024": 0.574, "2025": 0.389, "2026": 0.391},
    "verdict": "No edge. Adding the market spread as a feature leaves almost nothing for team stats.",
}


def ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run():
    s = load_schedules()
    s = s[s["game_type"].isin(["REG", "WC", "DIV", "CON", "SB"])]
    elo, cur, rows = EloRatings(), None, []
    for _, g in s.iterrows():
        if pd.isna(g["home_score"]):
            continue
        if cur is not None and g["season"] != cur:
            elo.regress_to_mean()
        cur = g["season"]
        e = elo.predict(g["home_team"], g["away_team"])
        rows.append({"season": g["season"], "week": g["week"], "result": g["result"], "spread": g["spread_line"],
                     "hml": g["home_moneyline"], "aml": g["away_moneyline"], "elo_p": e["home_win_prob"],
                     "elo_spread": -e["implied_home_spread"]})
        elo.update(g["home_team"], g["away_team"], g["home_score"], g["away_score"])
    d = pd.DataFrame(rows)
    d = d[(d["season"] >= FIRST_TEST_SEASON) & d["hml"].notna() & d["spread"].notna() & (d["result"] != 0)].copy()
    d["mkt_p"] = no_vig_home_prob(d["hml"], d["aml"])
    d["home_win"] = (d["result"] > 0).astype(float)

    out = {"games": int(len(d)), "seasons": f"{FIRST_TEST_SEASON}-{int(d['season'].max())}"}
    out["winner_acc"] = {"market": round(float(((d.mkt_p > .5) == (d.result > 0)).mean()), 3),
                         "elo": round(float(((d.elo_p > .5) == (d.result > 0)).mean()), 3)}
    out["log_loss"] = {"market": round(ll(d.mkt_p, d.home_win), 4), "elo": round(ll(d.elo_p, d.home_win), 4)}
    for w in (0.1, 0.2, 0.3):
        out["log_loss"][f"blend_{int(w*100)}pct_elo"] = round(ll((1 - w) * d.mkt_p + w * d.elo_p, d.home_win), 4)

    # Calibration of the market favorite
    fp = np.maximum(d.mkt_p, 1 - d.mkt_p)
    fw = np.where(d.mkt_p >= .5, d.result > 0, d.result < 0)
    b = pd.cut(fp, [.5, .6, .7, .8, .9, 1.0])
    cal = pd.DataFrame({"b": b, "fp": fp, "fw": fw}).groupby("b", observed=True).agg(n=("fw", "size"), market=("fp", "mean"), won=("fw", "mean"))
    out["favorite_calibration"] = {str(k): {"n": int(r.n), "market": round(r.market, 3), "won": round(r.won, 3)} for k, r in cal.iterrows()}

    # ATS: bet the side Elo prefers vs the spread
    a = d[d.result != d.spread].copy()
    a["cover"] = a.result > a.spread
    a["edge"] = a.elo_spread - a.spread
    ats = {}
    for th in (0, 2, 3, 4, 5):
        x = a[a.edge.abs() >= th]
        ats[f"{th}+"] = [int(len(x)), round(float(((x.edge > 0) == x.cover).mean()), 3)]
    out["elo_ats_hit_by_edge"] = ats
    x = a[a.edge.abs() >= 4]
    out["elo_ats_edge4_by_season"] = {str(k): round(float(v), 3) for k, v in ((x.edge > 0) == x.cover).groupby(x.season).mean().items()}
    out["home_cover_rate"] = round(float(a.cover.mean()), 3)
    out["ats_break_even_at_minus_110"] = 0.524
    out["epa_model"] = EPA_MODEL
    out["verdict"] = ("Market favorite is the best 'who wins' pick (about 2 of 3). No free model beats the "
                      "closing spread or moneyline in a stable way, so use models/game_lines.py fair chances "
                      "to judge prices, not to find picks the market missed.")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "epa_model"}, indent=2))


if __name__ == "__main__":
    run()
