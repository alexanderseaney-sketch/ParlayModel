"""
Per-stat track record against REAL Underdog closing lines, from the line-move log
(added 2026-10-20).

backtest_underdog_lines.py needs full board snapshots (data/raw/underdog_history/,
which only lives on the machine that pulled them and has gaps -- 2026 wk2-3 are
missing), so it graded just 2 weeks. data/raw/underdog_line_history.csv is committed
and records every line open/move since 2026-08-16, so it covers every week -- but
carries no prices. That's enough to answer the question the app's Picks screen needs:
for each stat, does the model pick the right side of the real closing line more often
than the dumb baseline (always taking whichever side hit more often)?

Same machinery as backtest_underdog_lines.py: closing line = last line seen before
the player's own kickoff, point-in-time predictions as of that week, the dashboard's
own gates (`gated`).

Writes backtesting/line_history_track_record.json (read by the Picks screen) and
backtesting/line_history_graded.csv.

Usage:  python backtesting/backtest_line_history.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_underdog_lines as B  # noqa: E402

OUT_CSV = os.path.join(B.ROOT, "backtesting", "line_history_graded.csv")
OUT_JSON = os.path.join(B.ROOT, "backtesting", "line_history_track_record.json")

# A stat is "trusted" when the model beats the always-take-the-commoner-side baseline
# by at least this much on at least MIN_N graded props; "avoid" when it is below a
# coin flip. Anything else is "unproven".
TRUST_MARGIN = 0.03
MIN_N = 30
# One side of a trusted stat can still lose money: assists Unders hit 53.5% and receptions
# Overs 54.5% while the stats as a whole were trusted (2026 wks 1-7), and the 10/29 TNF
# test lost on both. A side with at least SIDE_MIN_N graded picks that hits below a
# 3-pick entry's break-even (6x standard payout -> 6 ** (-1/3) = 55.0% a pick) is
# "avoid" on its own; a side with fewer picks follows the stat's verdict.
SIDE_MIN_N = 50
SIDE_BREAK_EVEN = 6 ** (-1 / 3)


def side_verdict(stat_verdict: str, n: int, accuracy) -> str:
    if stat_verdict == "trusted" and n >= SIDE_MIN_N and accuracy is not None and accuracy < SIDE_BREAK_EVEN:
        return "avoid"
    return stat_verdict


def closing_lines_from_history(weeks_played: list[int], stats=None) -> pd.DataFrame:
    h = pd.read_csv(os.path.join(B.RAW, "underdog_line_history.csv"))
    # A "pulled" row is the line coming OFF the board, not a line you could bet.
    h = h[h["stat_name"].isin(list(stats or B.ACTUALS.keys())) & (h["event"] != "pulled")].copy()
    h["snapshot_et"] = (pd.to_datetime(h["seen_at"], utc=True)
                        .dt.tz_convert("US/Eastern").dt.tz_localize(None))
    weeks = B._target_weeks(B.SCHEDULES)

    def target(ts):
        up = weeks[weeks["max"] + pd.Timedelta(days=1) > ts]
        if up.empty:
            return (np.nan, np.nan)
        t = up.iloc[0]
        if ts < t["min"] - pd.Timedelta(days=7):
            return (np.nan, np.nan)
        return (t["season"], t["week"])

    tgt = {ts: target(ts) for ts in h["snapshot_et"].drop_duplicates()}
    h["season"] = h["snapshot_et"].map(lambda t: tgt[t][0])
    h["week"] = h["snapshot_et"].map(lambda t: tgt[t][1])
    h = h.dropna(subset=["season"]).rename(columns={"line": "stat_value"})
    h[["season", "week"]] = h[["season", "week"]].astype(int)
    h = h[h["week"].isin(weeks_played)]
    # Prices aren't logged, so the market columns stay empty; grade() only needs a row
    # per side to score.
    sides = []
    for choice in ("over", "under"):
        s = h.copy()
        s["choice"] = choice
        sides.append(s)
    lines = pd.concat(sides, ignore_index=True)
    for c in ("decimal", "market_fair_prob", "market_fair_prob_over"):
        lines[c] = np.nan
    lines["snapshot"] = "line_history"
    return lines


def grade_extra(weeks_played: list[int]) -> pd.DataFrame:
    """Grade models/extra_prop_models.py (every prop type the trained models don't
    cover, plus its fallback for the ones they do) against the same closing lines.
    Point-in-time: each week's expected values use only earlier games, and the spreads
    are refitted on the games before that week, so nothing here was tuned on these
    lines. Same output columns as B.grade (gated is always True: the real line is used
    directly, no proxy to drift from)."""
    import extra_prop_models as X
    from utils import normalize_name

    stats = list(X.STATS)
    lines = closing_lines_from_history(weeks_played, stats)
    lines = lines[lines["choice"] == "over"]
    if lines.empty:
        return pd.DataFrame()
    logs = X.load_logs()
    logs["_k"] = logs["player_display_name"].apply(normalize_name)
    lines["_k"] = lines["full_name"].apply(normalize_name)
    ko = B._kickoffs(B.SCHEDULES)
    out = []
    for (season, week), wk in lines.groupby(["season", "week"]):
        dists = X.fit(logs, before=(season, week))
        f = X.form_as_of(season, week, logs)
        f["_k"] = f["player_display_name"].apply(normalize_name)
        act = logs[(logs["season"] == season) & (logs["week"] == week)].drop_duplicates("_k")
        act_long = act.melt(id_vars=["_k", "team"], value_vars=stats, var_name="stat_name", value_name="actual")
        b = wk.merge(f[["_k", "stat_name", "mu", "position"]], on=["_k", "stat_name"], how="inner")
        b = b.merge(act_long.rename(columns={"team": "_team"}), on=["_k", "stat_name"], how="inner")
        k = ko[(ko["season"] == season) & (ko["week"] == week)][["team", "kickoff"]]
        b = b.merge(k.rename(columns={"team": "_team"}), on="_team", how="left")
        b = b[b["snapshot_et"] < b["kickoff"]].sort_values("snapshot_et") \
            .drop_duplicates(["_k", "stat_name"], keep="last")
        if b.empty:
            continue
        b["model_prob_over"] = np.nan
        for s, x in b[b["stat_name"].isin(list(dists))].groupby("stat_name"):
            b.loc[x.index, "model_prob_over"] = X.prob_over(s, x["mu"].to_numpy(), x["stat_value"].to_numpy(), dists)
        out.append(b)
    if not out:
        return pd.DataFrame()
    g = pd.concat(out, ignore_index=True)
    g = g[g["actual"].notna() & (g["actual"] != g["stat_value"])].copy()
    g["went_over"] = (g["actual"] > g["stat_value"]).astype(int)
    g["gated"] = True
    g["real_line_used"] = True
    g["proxy_line"] = g["stat_value"]
    g["prop_type"] = "form_" + g["stat_name"]
    return g


def _model_label(prop_type: pd.Series) -> str:
    form = prop_type.astype(str).str.startswith("form_")
    return "form" if form.all() else "trained" if not form.any() else "trained+form"


def track_record(g: pd.DataFrame) -> dict:
    d = g[g["gated"] & (g["choice"] == "over") & g["model_prob_over"].notna()].copy()
    d["hit"] = (d["model_prob_over"] > 0.5) == (d["went_over"] == 1)
    out = {"generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
           "weeks": sorted(f"{int(s)}-wk{int(w)}" for s, w in d[["season", "week"]].drop_duplicates().values),
           "by_stat": {}}
    for stat, x in d.groupby("stat_name"):
        n = len(x)
        acc = float(x["hit"].mean())
        over_rate = float(x["went_over"].mean())
        baseline = max(over_rate, 1 - over_rate)
        if acc < 0.5:
            verdict = "avoid"
        elif n >= MIN_N and acc - baseline >= TRUST_MARGIN:
            verdict = "trusted"
        else:
            verdict = "unproven"
        picks_over = x["model_prob_over"] > 0.5
        over_acc = float(x.loc[picks_over, "hit"].mean()) if picks_over.any() else None
        under_acc = float(x.loc[~picks_over, "hit"].mean()) if (~picks_over).any() else None
        out["by_stat"][stat] = {"n": n, "accuracy": acc, "baseline": baseline,
                                "over_rate": over_rate, "verdict": verdict,
                                "model": _model_label(x["prop_type"]),
                                "picked_over": int(picks_over.sum()), "picked_under": int((~picks_over).sum()),
                                "over_pick_accuracy": over_acc, "under_pick_accuracy": under_acc,
                                "over_verdict": side_verdict(verdict, int(picks_over.sum()), over_acc),
                                "under_verdict": side_verdict(verdict, int((~picks_over).sum()), under_acc)}
    po = d["model_prob_over"] > 0.5
    out["overall"] = {"n": int(len(d)), "accuracy": float(d["hit"].mean()) if len(d) else None,
                      "picked_over": int(po.sum()), "picked_under": int((~po).sum()),
                      "over_pick_accuracy": float(d.loc[po, "hit"].mean()) if po.any() else None,
                      "under_pick_accuracy": float(d.loc[~po, "hit"].mean()) if (~po).any() else None}
    return out


def pick_rule_check(g: pd.DataFrame) -> dict:
    """Walk-forward check of models/pick_rules.py: each week's picks judged only with the
    track record of the weeks before it, for the proven-pick rule and the old stat-type
    verdict it replaced (2026-11-05). Period and longest-reception props are left out:
    Alex keeps them out of parlays unless near-certain.

    Also split out (2026-11-14): `model_only`, the picks proven on model confidence
    alone; `moved_your_way`, the ones only proven because the line was raised
    (models/line_moves.moved_your_way); and `workload_flux`, the ones only proven because
    the player's last game was disrupted (models/role_flux.py). The last was found on
    2026 wks 4-9 themselves, so read it on the weeks after those.

    Added 2026-11-22 (models/price_rules.py): `priced_out`, picks the rule had before
    that are dropped for a multiplier under 0.80x; `flat_lean`, picks added as Unders at
    1.00x that Underdog's price leans to; `before_prices`, the rule without either. Each
    carries `champions_value`, the mean of hit x 2 x multiplier x 0.82^(1/3) over picks
    with a known price (above 1.00 makes money in a 3-pick Champions entry). Prices exist
    from 2026 wk 4; both price paths were found on wks 4-10, so read them on wks 11+.
    2026-11-23: `new_rule` also drops tackle-type Unders at model 70%+ (pick_rules
    TACKLE_UNDER_MAX_PROB); `tackle_cap` is the picks that drops.
    2026-12-02: `line_jump`, the picks only proven because the line is 30%+ above the
    player's previous-game line (models/line_jump.py). workload_flux and flat_lean were
    retired from the rule that day; their rows now hold the picks each WOULD add if it
    were switched back on. `before_prices` is the rule without the 0.80x price floor."""
    import pick_rules as R
    d = g[g["gated"] & (g["choice"] == "over") & g["model_prob_over"].notna()].copy()
    d = d[~d["stat_name"].str.startswith("period_") & (d["stat_name"] != "receiving_long")]
    d["side"] = np.where(d["model_prob_over"] > 0.5, "over", "under")
    d["side_prob"] = np.where(d["side"] == "over", d["model_prob_over"], 1 - d["model_prob_over"])
    d["hit"] = (d["side"] == "over") == (d["went_over"] == 1)
    for c in ("moved_your_way", "workload_flux"):
        d[c] = d[c].fillna(False).astype(bool) if c in d.columns else False
    import price_rules as PX
    for c in ("over_mult", "under_mult", "fair_over"):
        if c not in d.columns:
            d[c] = np.nan
    over = d["side"] == "over"
    d["mult"] = np.where(over, d["over_mult"], d["under_mult"])
    d["fair"] = np.where(over, d["fair_over"], 1 - d["fair_over"])
    d["flat_lean"] = [PX.flat_price_lean(sd, m, f) for sd, m, f in zip(d["side"], d["mult"], d["fair"])]
    # Champions value per pick in a 3-pick entry (hit x 2 x multiplier x 0.82^(1/3));
    # over 1.00 makes money. Only where the price is known.
    d["value"] = d["hit"] * 2 * d["mult"] * PX.K3
    d["line_jump"] = _line_jump_flags(d)
    wk = d["season"] * 100 + d["week"]
    rules = ("new_rule", "old_rule", "model_only", "moved_your_way", "line_jump", "workload_flux", "priced_out",
             "flat_lean", "before_prices", "tackle_cap")
    out = {"weeks": [], **{k: {"n": 0, "hits": 0} for k in rules}}

    def proven(rec, x, moved=True, jump=True, flux=False, flat=False, prices=True, cap=True):
        old = R.USE_WORKLOAD_FLUX, R.USE_FLAT_LEAN
        R.USE_WORKLOAD_FLUX, R.USE_FLAT_LEAN = flux, flat
        try:
            return np.array([R.is_proven_pick(rec.get(s), sd, p, m and moved, f, mu if prices else None, fl,
                                              stat_name=s if cap else None, line_jump=j and jump)
                             for s, sd, p, m, f, mu, fl, j in zip(
                                 x["stat_name"], x["side"], x["side_prob"], x["moved_your_way"],
                                 x["workload_flux"], x["mult"], x["flat_lean"], x["line_jump"])], bool)
        finally:
            R.USE_WORKLOAD_FLUX, R.USE_FLAT_LEAN = old

    for w in sorted(wk.unique())[1:]:
        rec = track_record(g[(g["season"] * 100 + g["week"]) < w])["by_stat"]
        x = d[wk == w]
        new = proven(rec, x)
        base = proven(rec, x, moved=False, jump=False, prices=False, cap=False)
        no_moved = proven(rec, x, moved=False)
        no_jump = proven(rec, x, jump=False)
        with_flux = proven(rec, x, flux=True)
        with_flat = proven(rec, x, flat=True)
        no_prices = proven(rec, x, prices=False)
        uncapped = proven(rec, x, cap=False)
        old = np.array([rec.get(s, {}).get(f"{sd}_verdict") == "trusted"
                        for s, sd in zip(x["stat_name"], x["side"])], bool)
        row = {"week": f"{w // 100}-wk{w % 100}"}
        # workload_flux / flat_lean were retired 2026-12-02: their rows are the picks each
        # WOULD add, so they can be re-checked. priced_out = picks the 0.80x floor drops.
        for k, m in (("new_rule", new), ("old_rule", old), ("model_only", base & new),
                     ("moved_your_way", new & ~no_moved), ("line_jump", new & ~no_jump),
                     ("workload_flux", with_flux & ~new), ("priced_out", no_prices & ~new),
                     ("flat_lean", with_flat & ~new), ("before_prices", no_prices),
                     ("tackle_cap", uncapped & ~new)):
            n, h = int(m.sum()), int(x.loc[m, "hit"].sum())
            v = x.loc[m, "value"].dropna()
            row[k] = {"n": n, "accuracy": h / n if n else None,
                      "champions_value": float(v.mean()) if len(v) else None}
            out[k]["n"] += n
            out[k]["hits"] += h
            out[k]["value_sum"] = out[k].get("value_sum", 0.0) + float(v.sum())
            out[k]["priced"] = out[k].get("priced", 0) + len(v)
        out["weeks"].append(row)
    for k in rules:
        out[k]["accuracy"] = out[k]["hits"] / out[k]["n"] if out[k]["n"] else None
        vs, pr = out[k].pop("value_sum", 0.0), out[k].pop("priced", 0)
        out[k]["champions_value"] = vs / pr if pr else None
        out[k]["priced_n"] = pr
    return out


def _line_jump_flags(d: pd.DataFrame) -> np.ndarray:
    """models/line_jump.line_jumped for each graded pick (previous-game closing line from
    underdog_line_history.csv)."""
    import line_jump as LJ
    from utils import normalize_name
    path = os.path.join(B.RAW, "underdog_line_history.csv")
    if d.empty or not os.path.exists(path):
        return np.zeros(len(d), bool)
    keys = d.assign(_k=d["full_name"].apply(normalize_name)).rename(columns={"_team": "team"})
    last = LJ.previous_lines(keys, pd.read_csv(path), B.SCHEDULES, normalize_name)
    return LJ.line_jumped(d["stat_name"], d["stat_value"], last.to_numpy(), d["side"] == "under")


def refit_real_line_shift(g: pd.DataFrame) -> None:
    """Refit calibration.adjust_over_prob's logit shift for the trained models on every
    graded week (2026-10-20). It used to be fitted only by backtest_underdog_lines.py,
    on the two weeks of full snapshots it has, and at a time when receptions were still
    scored against the proxy line (the receiving_rec bug fixed in PR #1). That stale
    +0.19 shift pushed every pick toward the Over and cost the trusted stats 2-7
    points of accuracy on real lines. Fitted on the raw (unshifted) probabilities;
    each week's fit on the OTHER weeks is reported as the held-out check."""
    from calibration import REAL_LINE_ADJ_PATH, REAL_LINE_MAX_SHIFT, log_loss
    if not os.path.exists(os.path.join(B.RAW, "pbp.csv")):
        print("[real-line shift] no pbp.csv, so the TD models didn't grade -- not refitted.")
        return
    d = g[g["gated"] & (g["choice"] == "over") & g["model_prob_over"].notna()]
    if len(d) < 100:
        print("[real-line shift] fewer than 100 graded props -- not refitted.")
        return
    cs = np.linspace(-REAL_LINE_MAX_SHIFT, REAL_LINE_MAX_SHIFT, 101)

    def best(x):
        m = np.clip(x["model_prob_over"].to_numpy(float), 1e-4, 1 - 1e-4)
        z, y = np.log(m / (1 - m)), x["went_over"].to_numpy()
        return float(cs[int(np.argmin([log_loss(1 / (1 + np.exp(-(z + c))), y) for c in cs]))])

    wk = d["season"].astype(str) + "-wk" + d["week"].astype(str)
    held_out = {w: best(d[wk != w]) for w in sorted(wk.unique())}
    out = {"logit_shift": best(d), "n_props": int(len(d)), "fit_without_week": held_out,
           "raw_mean_p_over": float(d["model_prob_over"].mean()),
           "actual_over_rate": float(d["went_over"].mean()),
           "source": "backtesting/backtest_line_history.py",
           "fitted_at": pd.Timestamp.now(tz="UTC").isoformat()}
    with open(REAL_LINE_ADJ_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[real-line shift] {out['logit_shift']:+.3f} on {len(d)} props "
          f"(raw mean P(over) {out['raw_mean_p_over']:.3f} vs actual {out['actual_over_rate']:.3f})")


# 1st quarter / 1st half props the trained models price. Their lines are archived from
# 2026-10-20 on (data/archive_underdog_lines.py), so they grade as soon as weeks land.
PERIOD_ACTUALS = ["period_1_receiving_yds", "period_1_2_receiving_yds", "period_1_rushing_yds",
                  "period_1_2_rushing_yds", "period_1_passing_yds", "period_1_2_passing_yds",
                  "period_1_rush_rec_tds", "period_1_2_rush_rec_tds"]


def _add_period_actuals(weekly: pd.DataFrame) -> pd.DataFrame:
    import extra_prop_models as X
    if not os.path.exists(X.LOGS_PATH):
        return weekly
    logs = pd.read_csv(X.LOGS_PATH, usecols=lambda c: c in ["player_id", "season", "week"] + PERIOD_ACTUALS)
    weekly = weekly.merge(logs.drop_duplicates(["player_id", "season", "week"]),
                          on=["player_id", "season", "week"], how="left")
    for c in [c for c in PERIOD_ACTUALS if c in logs.columns]:
        B.ACTUALS.setdefault(c, lambda w, c=c: w[c])
    return weekly


def gate_line_moves(g: pd.DataFrame) -> pd.DataFrame:
    """Ungate the Under picks the app holds back because the line was already cut since
    it opened that week (models/line_moves.py), so the track record grades what Picks
    shows. Also adds open_line, moved_your_way (an Under on a line raised 10%+ since it
    opened) and workload_flux (a catch prop for a player whose last game was disrupted,
    models/role_flux.py), each as it stood before that week's games. pick_rules counts
    both as proven from 55%."""
    import line_moves
    import role_flux
    from utils import normalize_name
    hist = pd.read_csv(os.path.join(B.RAW, "underdog_line_history.csv"))
    snaps_path = os.path.join(B.RAW, "snap_counts.csv")
    snaps = pd.read_csv(snaps_path, low_memory=False) if os.path.exists(snaps_path) else None
    g = g.copy()
    g["_k"] = g["full_name"].apply(normalize_name)
    g["open_line"], g["moved_your_way"], g["workload_flux"] = np.nan, False, False
    for (season, week), x in g.groupby(["season", "week"]):
        opens = line_moves.week_open_lines(hist, B.SCHEDULES, int(season), int(week), normalize_name)
        m = x[["_k", "stat_name"]].merge(opens, on=["_k", "stat_name"], how="left")
        under = (x["model_prob_over"] < 0.5).to_numpy()
        held = line_moves.moved_to_under(x["stat_name"], x["stat_value"], m["open_line"], under)
        g.loc[x.index[held], "gated"] = False
        g.loc[x.index, "open_line"] = m["open_line"].to_numpy()
        g.loc[x.index, "moved_your_way"] = line_moves.moved_your_way(
            x["stat_name"], x["stat_value"], m["open_line"], under)
        g.loc[x.index, "workload_flux"] = role_flux.flag(
            x["stat_name"], x["_k"], role_flux.workload_flux(snaps, normalize_name, int(season), int(week)))
    return add_closing_prices(g)


def add_closing_prices(g: pd.DataFrame) -> pd.DataFrame:
    """over_mult / under_mult / fair_over: Underdog's last price for the closing line
    before the player's kickoff (data/raw/underdog_price_history.csv, from 2026 wk 4 on;
    NaN before that). price_rules uses them for the Champions rules (2026-11-22)."""
    import price_rules
    path = os.path.join(B.RAW, "underdog_price_history.csv")
    if not os.path.exists(path):
        return g.assign(over_mult=np.nan, under_mult=np.nan, fair_over=np.nan)
    ko = B._kickoffs(B.SCHEDULES).rename(columns={"team": "_team"})
    ko["kick"] = ko["kickoff"].dt.tz_localize("US/Eastern", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    x = g.drop(columns=[c for c in ("over_mult", "under_mult", "fair_over") if c in g.columns])
    x = x.merge(ko[["season", "week", "_team", "kick"]].drop_duplicates(["season", "week", "_team"]),
                on=["season", "week", "_team"], how="left")
    x = price_rules.closing_prices(pd.read_csv(path), x)
    x.index = g.index
    return x.drop(columns=["kick"])


def recheck():
    """Recompute only pick_rule_check from the committed graded CSV (seconds, not the
    hour a full regrade takes): `python backtesting/backtest_line_history.py --recheck`."""
    g = gate_line_moves(pd.read_csv(OUT_CSV))
    chk = pick_rule_check(g)
    for row in chk["weeks"]:
        print(row["week"], "  ".join(
            f"{k} {v['accuracy'] * 100:.0f}% ({v['n']})" for k, v in row.items() if k != "week" and v["n"]))
    for k, v in chk.items():
        if k != "weeks" and v["n"]:
            val = f", Champions value {v['champions_value']:.3f} on {v['priced_n']} priced" \
                if v.get("champions_value") is not None else ""
            print(f"  walk-forward {k}: {v['accuracy'] * 100:.1f}% on {v['n']} picks{val}")
    return chk


def main():
    weekly =_add_period_actuals(pd.read_csv(os.path.join(B.RAW, "weekly_stats.csv"), low_memory=False))
    season = int(weekly["season"].max())
    played = sorted(weekly.loc[weekly["season"] == season, "week"].unique().tolist())
    lines = closing_lines_from_history(played)
    if lines.empty:
        print("No line history for played weeks.")
        return
    g = B.grade(lines, weekly)
    if g.empty:
        print("Nothing gradable.")
        return
    refit_real_line_shift(g)
    # Grade what the app shows: the trained models' probabilities with that shift.
    from calibration import adjust_over_prob
    has = g["model_prob_over"].notna()
    g.loc[has, "model_prob_over"] = adjust_over_prob(g.loc[has, "model_prob_over"].astype(float))
    extra = grade_extra(played)
    if not extra.empty:
        extra["choice"] = "over"
        # Fallback stats: the form model's number only counts where the app shows it --
        # props the trained model left empty or didn't pass the Picks gate on
        # (utils.score_extra_props).
        import extra_prop_models as X
        from utils import normalize_name
        key = lambda d: d["season"].astype(str) + "|" + d["week"].astype(str) + "|" \
            + d["full_name"].apply(normalize_name) + "|" + d["stat_name"]  # noqa: E731
        shown = g[g["gated"] & (g["choice"] == "over") & g["model_prob_over"].notna()]
        taken = set(key(shown)) if not shown.empty else set()
        from utils import is_low_noise_line
        fb = extra["stat_name"].isin(list(X.FALLBACK_STATS))
        low = pd.Series([is_low_noise_line(s, v) for s, v in zip(extra["stat_name"], extra["stat_value"])],
                        index=extra.index)
        extra = extra[~(fb & (key(extra).isin(taken) | low))]
        g = pd.concat([g, extra], ignore_index=True)
    g = gate_line_moves(g)
    keep =["gated", "season", "week", "_team", "full_name", "stat_name", "stat_value", "choice",
            "model_prob_over", "real_line_used", "proxy_line", "prop_type", "actual", "went_over",
            "open_line", "moved_your_way", "workload_flux"]
    g[[c for c in keep if c in g.columns]].to_csv(OUT_CSV, index=False)
    rec = track_record(g)
    rec["pick_rule_check"] = pick_rule_check(g)
    with open(OUT_JSON, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"Weeks: {rec['weeks']}  |  graded props: {rec['overall']['n']}  "
          f"overall accuracy {rec['overall']['accuracy']*100:.1f}%")
    for stat, r in rec["by_stat"].items():
        print(f"  {stat:26} n={r['n']:>4}  model {r['accuracy']*100:5.1f}%  "
              f"baseline {r['baseline']*100:5.1f}%  overs hit {r['over_rate']*100:5.1f}%  -> {r['verdict']}")
    chk = rec["pick_rule_check"]
    for k, v in chk.items():
        if k != "weeks" and v["n"]:
            print(f"  walk-forward {k}: {v['accuracy'] * 100:.1f}% on {v['n']} picks")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    recheck() if "--recheck" in sys.argv else main()
