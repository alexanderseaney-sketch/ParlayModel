"""
"Line jumped since last week": Unders on a line Underdog raised 30%+ from the same
player's line for the same stat in his previous game (added 2026-12-02).

Underdog resets each line every week, and after a big game (or a role bump) it raises the
next week's line too far. On real Underdog closing lines, 2026 weeks 5-12, every prop on a
volume stat (catches, yards, attempts, tackles, fantasy points) whose line was 30%+ above
his line one or two weeks earlier went Over 37% of the time, while Underdog's own devigged
price said 46% (n=1035, 396 players, 216 team-games). The gap was 8-9 points in weeks 5-9
and again in weeks 10-12, and the Under hit more than its price said in every one of the
eight weeks. Game-clustered bootstrap 95% interval for the gap: -12 to -5 points. A 15-30%
raise showed a smaller gap (-3.5 points); a cut showed nothing, so only raises count.

It is not the same thing as models/line_moves.moved_your_way (a raise WITHIN this week,
open to close): only 22% of these props had one, and the gap is the same without them.
It is not "he had a big game" either: the player's last result against his last line
showed no stable effect on its own. It is the size of the reset that Underdog overshoots.
Price-only moves (the multiplier changing with no line change) were tested the same day
and showed nothing.

pick_rules counts such an Under as proven whenever the model is also on the Under (model
Under chance over 50%); where the model liked the Over the Under hit only 49%. Walk-forward,
weeks 5-12, this adds 327 picks at 62.7% (Champions value 1.09) to the proven rule. The
track record's pick_rule_check grades them on their own (`line_jump`); check that line
after each new week and drop the path if its Champions value is under 1.00 over three
new weeks. Found on weeks 5-12 themselves, so weeks 13+ are its real test.
"""
import numpy as np
import pandas as pd

# Volume stats only: TD, interception, sack, kicking and yes/no props move in price, not line.
STATS = {
    "receiving_rec", "receiving_yds", "receiving_tgts", "rushing_att", "rushing_yds", "rush_rec_yds",
    "passing_yds", "passing_att", "passing_comps", "passing_and_rushing_yds",
    "tackles", "tackles_and_assists", "assists", "fantasy_points",
}
JUMP = 0.30       # this week's line at least 30% above his previous game's line
LOOKBACK = 2      # previous line must be from one of the last two weeks (covers a bye)
FLOOR = 0.5       # divide by at least this, so 0.5 -> 1.5 lines don't count as +200%


def _kickoffs(schedules: pd.DataFrame) -> pd.DataFrame:
    s = schedules.copy()
    if "game_type" in s.columns:
        s = s[s["game_type"] == "REG"]
    s["kickoff"] = pd.to_datetime(s["gameday"].astype(str) + " " + s["gametime"].fillna("13:00").astype(str),
                                  errors="coerce")
    home = s[["season", "week", "home_team", "kickoff"]].rename(columns={"home_team": "team"})
    away = s[["season", "week", "away_team", "kickoff"]].rename(columns={"away_team": "team"})
    return pd.concat([home, away], ignore_index=True).dropna(subset=["kickoff"])


def previous_lines(keys: pd.DataFrame, history: pd.DataFrame, schedules: pd.DataFrame,
                   normalize) -> pd.Series:
    """keys: one row per prop with _k (normalized name), stat_name, team, season, week.
    Returns, aligned to keys' index, the player's closing line for that stat in his team's
    most recent game in the previous LOOKBACK weeks (last line Underdog logged before that
    kickoff, from data/raw/underdog_line_history.csv), or NaN."""
    out = pd.Series(np.nan, index=keys.index, dtype=float)
    if keys.empty or history is None or history.empty:
        return out
    h = history[(history["event"] != "pulled") & history["stat_name"].isin(list(STATS))].copy()
    h["t"] = pd.to_datetime(h["seen_at"], utc=True, format="mixed").dt.tz_convert("US/Eastern").dt.tz_localize(None)
    h["_k"] = h["full_name"].apply(normalize)
    h = h.dropna(subset=["t"]).sort_values("t")[["_k", "stat_name", "t", "line"]]
    ko = _kickoffs(schedules)
    k = keys[["_k", "stat_name", "team", "season", "week"]].copy()
    k["_row"] = keys.index
    k = k[k["stat_name"].isin(list(STATS))]
    found = []
    for back in range(1, LOOKBACK + 1):
        q = k.assign(pw=k["week"] - back).merge(
            ko.rename(columns={"week": "pw"}), on=["season", "pw", "team"], how="inner")
        if q.empty:
            continue
        q = pd.merge_asof(q.sort_values("kickoff"), h.rename(columns={"t": "seen"}).sort_values("seen"),
                          left_on="kickoff", right_on="seen", by=["_k", "stat_name"],
                          allow_exact_matches=False)
        q = q[q["line"].notna() & (q["seen"] > q["kickoff"] - pd.Timedelta(days=8))]
        found.append(q[["_row", "line"]].assign(back=back))
    if found:
        f = pd.concat(found).sort_values("back").drop_duplicates("_row")
        out.loc[f["_row"].to_numpy()] = f["line"].to_numpy()
    return out


def line_jumped(stat_name, line, last_line, picks_under) -> np.ndarray:
    """True where the pick is an Under on a volume stat whose line is JUMP+ above the
    player's previous-game line."""
    stat = pd.Series(stat_name).astype(str).to_numpy()
    line = np.asarray(line, float)
    last = np.asarray(last_line, float)
    with np.errstate(invalid="ignore"):
        jump = (line - last) / np.maximum(last, FLOOR)
    return np.isin(stat, list(STATS)) & np.asarray(picks_under, bool) & (np.nan_to_num(jump) >= JUMP)


def current_week(schedules: pd.DataFrame, now: pd.Timestamp):
    """(season, week) the board at `now` (US/Eastern, naive) is for, or None."""
    ko = _kickoffs(schedules)
    wk = ko.groupby(["season", "week"])["kickoff"].max().reset_index()
    up = wk[wk["kickoff"] + pd.Timedelta(days=1) > now].sort_values("kickoff")
    return None if up.empty else (int(up.iloc[0]["season"]), int(up.iloc[0]["week"]))
