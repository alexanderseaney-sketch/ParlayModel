"""Which picks count as "proven" for Picks and "Build my parlay" (2026-11-05).

Until week 9 of 2026 a pick was proven when its STAT TYPE beat the always-take-the-
commoner-side baseline on real Underdog lines (backtesting/line_history_track_record.json).
Re-graded walk-forward (each week judged only with the track record of the weeks before
it, 2026 weeks 4-8, real closing lines), those picks hit 54.6% (n=1326), under the 55.0%
a pick a standard 3-pick entry needs. Alex's week 9 trackers saw the same: catch Unders
went 17/43 in the Recommended set while the "raw model edge" test set made money.

What held up every week was how sure the MODEL is on the side it picks, on any stat type
whose lines are close to a coin flip:

    rule (walk-forward, wks 4-8)                         picks   hit
    old: stat-type verdict "trusted"                      1326   54.6%
    model side prob >= 60%, balanced stat, side not avoid 1148   58.6%
    ... and that side has hit 55%+ when it has 50+ picks   654   61.2%  (worst week 53%)
    model side prob < 53% on any balanced stat            2772   51.3%

The last rule is the one used here. Period (1Q/1H) and longest-reception props are left
out of those numbers because Alex keeps them out of parlays unless near-certain.

Added 2026-11-14, two more ways to be proven, both from 55% model confidence instead of
60% (walk-forward on wks 4-9, the 781 picks at 62.5% above become 1215 at 62.9%):

  line moved your way  an Under whose line Underdog RAISED 10%+ since it opened
                       (models/line_moves.moved_your_way): adds 304 picks at 62.2%.
  workload in flux     a catch pick, either side, for a player coming off a snap dip or
                       a missed game (models/role_flux.py): adds 130 picks at 66.9%.

Tested the same day and NOT used, because Underdog's lines already carry them: injury
tags and practice status, teammates out and who replaces them, QB changes, line and
defender injuries, rest, weather, news volume, Overs after a line cut, indoor games, a
player's own record against his lines, depth-chart changes, and negative-binomial
pricing for the trained count models.

Added 2026-11-22, Champions prices (models/price_rules.py, walk-forward wks 5-10 judged
by what Champions pays): a pick priced under 0.80x is never proven (66% hit, needs 70%+),
and an Under paying 1.00x that Underdog's own price leans to (devigged 51%+) is proven
whenever the model is on the Under. Walk-forward wks 4-10: 1455 picks at 61.9% ->
1547 at 61.7%, Champions value per pick (hit x 2 x multiplier x 0.82^(1/3)) 1.053 ->
1.082, ahead in 5 of 7 weeks; drops 119 picks at 65.5% (value 0.91), adds 211 at 63.0%
(value 1.18).

Added 2026-11-23 (Sunday 11/22 post-mortem): a tackle / tackles+assists / assists Under
the model puts at 70%+ is never proven. The form model's tail is overconfident there:
walk-forward wks 5-11 those picks hit 45% (n=40, Champions value 0.79), 43% on wks 5-9
(n=21) where the pattern was first visible and 47% on wks 10-11 (n=19) after it. Dropping
them moves the rule from 1710 picks at 61.3% (value 1.072) to 1670 at 61.7% (1.079).
Tackle Unders under 70% stay proven (62%).

Changed 2026-12-02 (weeks 10-12 review, real closing lines):
  added    line jumped   an Under on a volume stat whose line is 30%+ above the player's
                         line in his previous game (models/line_jump.py) is proven whenever
                         the model is on the Under. Underdog overshoots big weekly resets:
                         those props went Over 37% against a 46% price, every week 5-12.
  retired  workload flux and flat-price lean. Both were found on weeks 4-9/4-10 and both
           failed the kill bar set when they were added, on the weeks after: flux-only
           picks hit 43% / 47% / 45% in weeks 10-12 (bar: 57%), flat-lean picks had
           Champions value 0.90 / 0.82 / 0.66 (bar: 1.00). They are still graded on their
           own in pick_rule_check (`workload_flux`, `flat_lean`) but no longer prove a pick.
  Walk-forward weeks 4-12: 1863 picks at 60.5% (Champions value 1.056) -> 1759 at 61.4%
  (1.060); weeks 10-12 only, the weeks neither retired path was found on: 592 at 55.2%
  (0.96) -> 557 at 59.2% (1.02). Weeks 4-9 look a little worse only because the two
  retired paths were found on those weeks.
"""
from price_rules import flat_price_lean, priced_out  # noqa: E402

CONFIDENT_SIDE_PROB = 0.60   # model's own chance for the side it picks
BALANCED = (0.30, 0.70)      # stat's real-line over rate: skip near-certain TD/sack Unders etc.
SIDE_MIN_N = 50
SIDE_MIN_ACC = 6 ** (-1 / 3)  # 55.0%, a standard 3-pick entry's break-even per pick
MOVED_YOUR_WAY_SIDE_PROB = 0.55  # bar for an Under whose line was raised 10%+ since open
WORKLOAD_FLUX_SIDE_PROB = 0.55   # bar for a catch pick on a player off a snap dip / missed game
TACKLE_STATS = ("tackles", "tackles_and_assists", "assists")
TACKLE_UNDER_MAX_PROB = 0.70     # tackle Unders the model puts at 70%+ hit 45% (2026-11-23)
# Retired 2026-12-02 (failed their kill bars on weeks 10-12); kept switchable so the track
# record can keep grading them.
USE_WORKLOAD_FLUX = False
USE_FLAT_LEAN = False


def side_of(choice) -> str:
    return "over" if str(choice).lower() in ("over", "higher") else "under"


def is_proven_pick(rec_row: dict | None, side: str, model_side_prob, moved_your_way: bool = False,
                   workload_flux: bool = False, payout_multiplier=None, flat_lean: bool = False,
                   stat_name: str | None = None, line_jump: bool = False) -> bool:
    """rec_row: the stat's entry in the track record's by_stat (None if never graded).
    moved_your_way: line_moves.moved_your_way for this pick (an Under on a raised line).
    workload_flux: role_flux.flag for this pick (a catch prop, player's last game disrupted).
    payout_multiplier: this side's Underdog multiplier; under 0.80x it is never proven
    (price_rules.priced_out). flat_lean: price_rules.flat_price_lean for this pick (an
    Under at 1.00x that Underdog's own price leans to); proven when the model is on it.
    stat_name: when given, a tackle-type Under at TACKLE_UNDER_MAX_PROB+ is never proven.
    line_jump: line_jump.line_jumped for this pick (an Under on a line 30%+ above the
    player's previous-game line); proven when the model is on it (2026-12-02).
    workload_flux / flat_lean only count while USE_WORKLOAD_FLUX / USE_FLAT_LEAN are on."""
    if not rec_row or model_side_prob is None:
        return False
    try:
        p = float(model_side_prob)
    except (TypeError, ValueError):
        return False
    if rec_row.get(f"{side}_verdict", rec_row.get("verdict")) == "avoid":
        return False
    if priced_out(payout_multiplier):
        return False
    if side == "under" and stat_name in TACKLE_STATS and p >= TACKLE_UNDER_MAX_PROB:
        return False
    if line_jump and side == "under" and p > 0.5:
        return True
    if USE_FLAT_LEAN and flat_lean and side == "under" and p > 0.5:
        return True
    if moved_your_way and side == "under" and p >= MOVED_YOUR_WAY_SIDE_PROB:
        return True
    if USE_WORKLOAD_FLUX and workload_flux and p >= WORKLOAD_FLUX_SIDE_PROB:
        return True
    if not p >= CONFIDENT_SIDE_PROB:
        return False
    over_rate = rec_row.get("over_rate")
    if over_rate is None or not BALANCED[0] < over_rate < BALANCED[1]:
        return False
    n = rec_row.get(f"picked_{side}") or 0
    acc = rec_row.get(f"{side}_pick_accuracy")
    return n < SIDE_MIN_N or (acc is not None and acc >= SIDE_MIN_ACC)


# Alex's rule (2026-11-05, and 2026-10-22 for longest reception): quarter and half lines
# and longest-reception lines stay off Picks and out of every auto-built parlay unless the
# model is near-certain. Week 9's trackers leaned on 1Q/1H legs and they hit ~50-54%.
NEAR_CERTAIN = 0.80
NEAR_CERTAIN_ONLY_STATS = ("receiving_long",)


def near_certain_only(stat_name: str) -> bool:
    s = str(stat_name)
    return s.startswith("period_") or s in NEAR_CERTAIN_ONLY_STATS


def annotate(c, by_stat: dict, chance_col: str = "blend_prob"):
    """Adds verdict / record / skip_unless_sure to a candidates frame (ev_finder.
    build_candidates columns: stat_name, choice, model_prob, plus chance_col), so every
    screen and script that picks legs applies the same rules:

      verdict "trusted"  = proven pick (is_proven_pick: model 60%+ on a balanced stat whose
                           side has held up on real lines; or, from 55%, an Under whose
                           line was raised 10%+ since it opened: column moved_your_way,
                           when the frame has it)
                           Also proven: an Under the model is on whose line is 30%+ above
                           the player's previous-game line (column line_jump). Never
                           proven: a pick priced under 0.80x (priced_out). workload_flux
                           and flat_lean are still computed but retired (2026-12-02).
      verdict "avoid"    = the side (or stat) loses on real lines (PR #15: assists Unders,
                           receptions Overs, ...)
      skip_unless_sure   = quarter / half / longest-catch line under NEAR_CERTAIN.
    """
    import numpy as np
    c = c.copy()

    def side_verdict(stat, choice):
        r = by_stat.get(stat, {})
        return r.get(f"{side_of(choice)}_verdict", r.get("verdict", "unproven"))

    def record(stat, choice):
        r = by_stat.get(stat, {})
        s = side_of(choice)
        acc = r.get(f"{s}_pick_accuracy")
        return acc if acc is not None and (r.get(f"picked_{s}") or 0) >= 30 else r.get("accuracy")

    raw = [side_verdict(s, ch) for s, ch in zip(c["stat_name"], c["choice"])]
    moved = c["moved_your_way"] if "moved_your_way" in c.columns else [False] * len(c)
    flux = c["workload_flux"] if "workload_flux" in c.columns else [False] * len(c)
    jumped = c["line_jump"] if "line_jump" in c.columns else [False] * len(c)
    mult = c["payout_multiplier"] if "payout_multiplier" in c.columns else [None] * len(c)
    fair = c["market_prob"] if "market_prob" in c.columns else [None] * len(c)
    c["priced_out"] = [priced_out(m) for m in mult]
    c["flat_lean"] = [flat_price_lean(ch, m, f) for ch, m, f in zip(c["choice"], mult, fair)]
    proven = [is_proven_pick(by_stat.get(s), side_of(ch), p, bool(m), bool(f), mu, bool(fl), stat_name=s,
                             line_jump=bool(j))
              for s, ch, p, m, f, mu, fl, j in zip(c["stat_name"], c["choice"], c["model_prob"], moved, flux,
                                                  mult, c["flat_lean"], jumped)]
    c["verdict"] = np.where(proven, "trusted", np.where(np.array(raw) == "avoid", "avoid", "unproven"))
    c["record"] = [record(s, ch) for s, ch in zip(c["stat_name"], c["choice"])]
    c["skip_unless_sure"] = c["stat_name"].map(near_certain_only) & (c[chance_col].astype(float) < NEAR_CERTAIN)
    return c


# "One story per entry" (week 8 review, 2026-10-26): a QB's passing Over next to his own
# pass catchers' Unders (or the reverse) bets on two different games at once. Those
# entries went 1/16 in week 8.
_QB_PASS_STATS = ("passing_yds", "passing_tds", "passing_comps", "passing_att", "passing_and_rushing_yds")
_CATCH_STATS = ("receiving_yds", "receiving_rec", "receiving_tgts", "rush_rec_yds")


def clashing_stories(legs: list[dict]) -> bool:
    for a in legs:
        if a.get("stat_name") not in _QB_PASS_STATS:
            continue
        for b in legs:
            if b is a or b.get("stat_name") not in _CATCH_STATS or not a.get("team") or a.get("team") != b.get("team"):
                continue
            if side_of(a.get("choice")) != side_of(b.get("choice")):
                return True
    return False
