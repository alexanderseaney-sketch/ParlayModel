"""
ParlayModel Dashboard — local UI for managing parlays and project data.

Run with:
    streamlit run dashboard/app.py
"""
import os
import re
import sys
import uuid
from datetime import datetime, date, timezone

import pandas as pd
import streamlit as st


def _purge_stale_project_modules() -> None:
    """Streamlit re-executes this file on every rerun, but modules it imports
    (utils, models/*) stay cached in sys.modules. After a code deploy (git
    pull on Streamlit Cloud, or a local edit) the new app.py then runs against OLD
    copies of them -- 2026-10-04 the hosted app died with an ImportError because the
    new app.py imported load_underdog_props from a utils.py loaded before it existed.
    So: the first time this process runs the app, and whenever any project .py file
    has changed since, drop every project module so they re-import together."""
    import sys as _sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    project = {
        name: mod.__file__ for name, mod in list(_sys.modules.items())
        if name != "__main__" and getattr(mod, "__file__", None)
        and os.path.abspath(mod.__file__).startswith(root)
        and "site-packages" not in mod.__file__ and ".venv" not in mod.__file__
    }
    import time as _time
    last_check = getattr(_sys, "_parlaymodel_last_module_check", None)
    now = _time.time()
    if last_check is None or any(
            os.path.exists(p) and os.path.getmtime(p) > last_check for p in project.values()):
        for name in project:
            _sys.modules.pop(name, None)
    _sys._parlaymodel_last_module_check = now


_purge_stale_project_modules()

from utils import (  # noqa: E402
    EXPECTED_FILES, PULL_SCRIPTS, BET_LOG_PATH,
    file_status, load_csv_if_exists, load_bet_log, append_bet, append_bets, run_pull_script,
    find_column, load_current_predictions, normalize_name, get_player_detail,
    load_player_photos, load_player_jersey_numbers, get_player_news,
    correlation_adjusted_parlay_probability, data_freshness_check, run_all_pulls,
    pretty_stat_name, load_line_movement,
    estimate_player_stat_std, recompute_probability_for_real_line,
    score_underdog_board, is_low_noise_line,
    load_underdog_props, underdog_freshness_bar, save_bet_results, bet_log_location,
    delete_bet_rows, clear_bet_log,
)

# abspath first: Streamlit can hand this module a relative __file__, which would
# make dirname("") -> "" and the models path resolve against the wrong directory.
_MODELS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
if _MODELS_DIR not in sys.path:  # Streamlit re-executes this file on every rerun
    sys.path.insert(0, _MODELS_DIR)
from generate_weekly_bet_slip import (  # noqa: E402
    load_matched_props, build_entry_candidates, allocate_budget,
)

st.set_page_config(page_title="ParlayModel", page_icon="🏈", layout="wide")

# Applied on every page (including the password gate itself) rather than per-page --
# a consistent look shouldn't depend on which page happened to inject it first.
#
# Design direction lives in dashboard/theme.py: the Nocturne design system -- a quiet,
# compact dark interface on a near-neutral blue-grey ground, Inter at weight 500,
# JetBrains Mono for anything numeric (odds, confidence, stakes, tables), outlined
# actions instead of filled ones, and a single blurple accent used as a line and a
# glow rather than a flood. All the .pm-* class names this file emits are still
# defined there, so no page markup changes.
from theme import inject_theme, stat_band  # noqa: E402
from compare import page_compare  # noqa: E402
from team_hub import page_team_hub  # noqa: E402
from ev_finder import page_ev_finder  # noqa: E402
from model_performance import page_model_performance  # noqa: E402
from injuries import page_injuries  # noqa: E402
from game_center import page_game_center  # noqa: E402
from player_page import page_player  # noqa: E402
from usage import page_usage  # noqa: E402
from matchups import page_matchups  # noqa: E402
from bankroll import page_bankroll  # noqa: E402
from home import page_home  # noqa: E402
from simple_pages import page_picks, page_build, page_my_bets  # noqa: E402
import nav_registry  # noqa: E402
from bet_entries import (  # noqa: E402
    _with_entries, _entry_payout, _payout_multiple, _RESULT_TO_STATUS, _STATUS_TO_RESULT,
)

inject_theme()


def yard_divider(label: str):
    """The signature section divider -- a flush-left label followed by a rule that
    fades to transparent at its end, instead of Streamlit's plain st.divider().
    Use between major sections."""
    st.markdown(f'<div class="pm-yard-divider"><span>{label}</span></div>', unsafe_allow_html=True)


def check_password() -> bool:
    """Simple password gate for hosted deployment. Locally (no secrets.toml file at
    all), this is skipped entirely — auth only matters once this is reachable from the
    open internet via Streamlit Community Cloud."""
    try:
        has_secret = "dashboard_password" in st.secrets
    except Exception:
        has_secret = False  # no secrets.toml file present at all — local dev, skip the gate

    if not has_secret:
        return True

    if st.session_state.get("authenticated"):
        return True

    st.title("ParlayModel")
    pw = st.text_input("Password", type="password")
    if st.button("Enter"):
        if pw == st.secrets["dashboard_password"]:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Wrong password.")
    return False


if not check_password():
    st.stop()


def show_freshness_banner():
    """Checks data freshness on every load and surfaces it -- instead of silently
    rendering pages against empty or day(s)-old data. Matters most right after a fresh
    Streamlit Community Cloud deploy: data/raw/ is gitignored on purpose (it's
    regenerated data, not source code), so it starts completely empty and never ships
    with the deployment itself -- nothing in it until something actually runs a pull."""
    freshness = data_freshness_check()
    total = len(freshness["missing"]) + len(freshness["stale"]) + len(freshness["ok"])

    if total > 0 and len(freshness["missing"]) == total:
        st.error(
            "No data has been pulled yet in this deployment — everything below will be "
            "empty until you pull it. Takes a minute or two."
        )
        if st.button("🔄 Pull all data now", type="primary"):
            with st.spinner("Pulling all data sources — this can take a couple minutes..."):
                results = run_all_pulls()
            failed = [label for label, success, _ in results if not success]
            if failed:
                st.warning(f"Some pulls had issues: {', '.join(failed)}. See Research → Data for details.")
            else:
                st.success("All data pulled.")
            st.cache_data.clear()
            st.rerun()
        st.stop()

    elif freshness["missing"] or freshness["stale"]:
        parts = []
        if freshness["missing"]:
            parts.append(f"{len(freshness['missing'])} source(s) never pulled")
        if freshness["stale"]:
            oldest = max(freshness["stale"], key=lambda x: x[1])
            parts.append(f"{len(freshness['stale'])} source(s) stale (oldest: {oldest[0]}, {oldest[1]:.0f}h old)")
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            c1.warning(f"⚠️ Data freshness: {' · '.join(parts)}. Predictions/props may be out of date.")
            if c2.button("🔄 Refresh"):
                with st.spinner("Refreshing all data sources..."):
                    run_all_pulls()
                st.cache_data.clear()
                st.rerun()


show_freshness_banner()

if "slip" not in st.session_state:
    st.session_state.slip = []


def _confidence_badge(model_prob: float, conf: float):
    """One consistent visual language for model confidence, used everywhere a
    prediction is shown instead of ad hoc emoji-in-text strings."""
    pct = f"{model_prob*100:.0f}%"
    if conf >= 0.4:
        st.badge(f"{pct} confident", icon="🟢", color="green")
    elif conf >= 0.2:
        st.badge(f"{pct} confident", icon="🟡", color="orange")
    else:
        st.badge(f"{pct} confident", icon="⚪", color="gray")


def _side_tier(side_prob: float) -> None:
    """Parlay Builder side card: confidence tier label + thin probability bar (design
    handoff). Tier by distance from a coinflip, conf = |p - 0.5| * 2: HIGH >= 0.6,
    SOLID >= 0.4, LEAN >= 0.2, else COINFLIP."""
    conf = abs(side_prob - 0.5) * 2
    tier = "HIGH" if conf >= 0.6 else "SOLID" if conf >= 0.4 else "LEAN" if conf >= 0.2 else "COINFLIP"
    color = {"HIGH": "#d2cefd", "SOLID": "#b5abfc", "LEAN": "#9397ab", "COINFLIP": "#75798c"}[tier]
    st.markdown(
        f"<div style='display:flex;flex-direction:column;gap:4px;margin:2px 0 4px'>"
        f"<span style='font-family:'JetBrains Mono',monospace;font-size:9.5px;letter-spacing:.14em;color:{color}'>"
        f"{tier}</span><div style='height:3px;border-radius:2px;background:#292b31'>"
        f"<div style='width:{side_prob * 100:.0f}%;height:3px;border-radius:2px;background:#9184d9'></div></div></div>",
        unsafe_allow_html=True)


_pretty_stat = pretty_stat_name  # local alias -- shared with generate_weekly_bet_slip.py, see utils.pretty_stat_name


def _pretty_col(col: str) -> str:
    """Same idea as _pretty_stat but for raw dataframe column names shown on the
    NFL Stats page's "show all columns" fallback -- season_type -> Season Type.
    Not meant to be as polished as the curated DATASET_DISPLAY_COLUMNS labels,
    just less raw than a bare snake_case column header."""
    return col.replace("_", " ").title()


# The raw nflverse files carry 40-50+ columns each -- internal IDs, cross-reference
# keys to other data providers (pfr/pff/espn/ftn/gsis), and advanced metrics few
# would recognize by name on sight (pacr, dakota, racr, wopr). Dumping the whole
# dataframe made this page unreadable. Each entry here is the subset of columns a
# human actually scans for, in the order they'd expect to read them, with a plain
# label instead of the raw column name. "Show all columns" on the page falls back
# to the complete raw dataframe for anyone who wants the rest.
DATASET_DISPLAY_COLUMNS = {
    "schedules.csv": [
        ("season", "Season"), ("week", "Week"), ("game_type", "Type"), ("gameday", "Date"),
        ("away_team", "Away"), ("away_score", "Away Score"), ("home_team", "Home"), ("home_score", "Home Score"),
        ("spread_line", "Spread"), ("total_line", "O/U Total"), ("roof", "Roof"), ("temp", "Temp"), ("wind", "Wind"),
    ],
    "weekly_stats.csv": [
        ("player_display_name", "Player"), ("position", "Pos"), ("recent_team", "Team"), ("season", "Season"),
        ("week", "Week"), ("opponent_team", "Opp"), ("completions", "Comp"), ("attempts", "Att"),
        ("passing_yards", "Pass Yds"), ("passing_tds", "Pass TD"), ("interceptions", "INT"),
        ("carries", "Carries"), ("rushing_yards", "Rush Yds"), ("rushing_tds", "Rush TD"),
        ("receptions", "Rec"), ("targets", "Tgt"), ("receiving_yards", "Rec Yds"), ("receiving_tds", "Rec TD"),
        ("fantasy_points_ppr", "Fantasy Pts (PPR)"),
    ],
    "ngs_passing.csv": [
        ("player_display_name", "Player"), ("team_abbr", "Team"), ("season", "Season"), ("week", "Week"),
        ("attempts", "Att"), ("completions", "Comp"), ("pass_yards", "Pass Yds"), ("pass_touchdowns", "Pass TD"),
        ("interceptions", "INT"), ("passer_rating", "Rating"), ("avg_time_to_throw", "Avg Time to Throw"),
        ("avg_intended_air_yards", "Avg Air Yds"), ("completion_percentage_above_expectation", "CPOE"),
    ],
    "ngs_rushing.csv": [
        ("player_display_name", "Player"), ("team_abbr", "Team"), ("season", "Season"), ("week", "Week"),
        ("rush_attempts", "Carries"), ("rush_yards", "Rush Yds"), ("avg_rush_yards", "Yds/Carry"),
        ("rush_touchdowns", "Rush TD"), ("efficiency", "Efficiency"),
        ("rush_yards_over_expected", "Yds Over Expected"),
    ],
    "ngs_receiving.csv": [
        ("player_display_name", "Player"), ("team_abbr", "Team"), ("season", "Season"), ("week", "Week"),
        ("targets", "Tgt"), ("receptions", "Rec"), ("yards", "Rec Yds"), ("rec_touchdowns", "Rec TD"),
        ("catch_percentage", "Catch %"), ("avg_separation", "Avg Separation"), ("avg_cushion", "Avg Cushion"),
        ("avg_yac_above_expectation", "YAC Over Expected"),
    ],
    "injuries.csv": [
        ("full_name", "Player"), ("position", "Pos"), ("team", "Team"), ("season", "Season"), ("week", "Week"),
        ("report_status", "Status"), ("report_primary_injury", "Injury"), ("practice_status", "Practice Status"),
    ],
    "snap_counts.csv": [
        ("player", "Player"), ("position", "Pos"), ("team", "Team"), ("opponent", "Opp"),
        ("season", "Season"), ("week", "Week"),
        ("offense_snaps", "Off Snaps"), ("offense_pct", "Off %"),
        ("defense_snaps", "Def Snaps"), ("defense_pct", "Def %"),
        ("st_snaps", "ST Snaps"), ("st_pct", "ST %"),
    ],
}

DATASET_LABELS = {
    "schedules.csv": "Schedules",
    "weekly_stats.csv": "Weekly Player Stats",
    "ngs_passing.csv": "Next Gen Stats — Passing",
    "ngs_rushing.csv": "Next Gen Stats — Rushing",
    "ngs_receiving.csv": "Next Gen Stats — Receiving",
    "injuries.csv": "Injury Reports",
    "snap_counts.csv": "Snap Counts",
}


def _team_next_week_lookup(schedules: pd.DataFrame) -> dict:
    """team abbreviation -> that team's next unplayed game's week number. Computed
    independently of model predictions (same idea as models/current_predictions.py's
    _next_game_lookup, duplicated in miniature here) so a week filter can cover EVERY
    prop card, not just the ones that happened to match a trained model -- Underdog
    posts plenty of props for players/stat types nothing here predicts yet, and those
    shouldn't just disappear from a week filter."""
    home = schedules[["season", "week", "home_team", "away_team", "home_score"]].rename(
        columns={"home_team": "team", "away_team": "opponent"})
    away = schedules[["season", "week", "home_team", "away_team", "home_score"]].rename(
        columns={"away_team": "team", "home_team": "opponent"})
    all_games = pd.concat([home, away], ignore_index=True)
    unplayed = all_games[all_games["home_score"].isna()].sort_values(["team", "season", "week"])
    next_game = unplayed.groupby("team").head(1)
    return next_game.set_index("team")["week"].to_dict()


def _team_next_gameday_lookup(schedules: pd.DataFrame) -> dict:
    """team abbreviation -> that team's next unplayed game's date, as "DD/MM" (Alex's
    requested format, day before month). Same next-unplayed-game logic as
    _team_next_week_lookup, kept as a separate small pass rather than folded into
    that function's return value -- lower risk of disturbing the week filter's
    already-working int-keyed dict than restructuring it to carry two fields."""
    home = schedules[["season", "week", "home_team", "away_team", "home_score", "gameday"]].rename(
        columns={"home_team": "team", "away_team": "opponent"})
    away = schedules[["season", "week", "home_team", "away_team", "home_score", "gameday"]].rename(
        columns={"away_team": "team", "home_team": "opponent"})
    all_games = pd.concat([home, away], ignore_index=True)
    unplayed = all_games[all_games["home_score"].isna()].sort_values(["team", "season", "week"])
    next_game = unplayed.groupby("team").head(1).copy()
    next_game["_date_fmt"] = pd.to_datetime(next_game["gameday"], errors="coerce").dt.strftime("%d/%m")
    return next_game.set_index("team")["_date_fmt"].to_dict()


def _leg_photo(player_name: str, photo_map: dict):
    """The player photo (or initials placeholder) used on every leg/bet card --
    Weekly Bet Slip, Parlay Builder, Bet Log -- reusing the exact same .pm-photo /
    .pm-photo-placeholder visual language already established on the Depth Charts
    formation cards rather than inventing a second style."""
    if not isinstance(player_name, str) or not player_name.strip():
        st.markdown('<div class="pm-photo-placeholder">?</div>', unsafe_allow_html=True)
        return
    key = normalize_name(player_name)
    photo_url = photo_map.get(key)
    if isinstance(photo_url, str) and photo_url:
        st.markdown(f'<img src="{photo_url}" class="pm-photo">', unsafe_allow_html=True)
    else:
        initials = "".join(p[0] for p in player_name.split()[:2] if p).upper()
        st.markdown(f'<div class="pm-photo-placeholder">{initials}</div>', unsafe_allow_html=True)


def _add_leg_details_to_slip(leg_details: list[dict]) -> None:
    """Shared by the Weekly Bet Slip 'Add to Parlay Builder' buttons and anything
    else that wants to push a suggestion into the slip -- one leg or a whole
    correlated pair at once, using the exact structure the Parlay Builder already
    reads (so its existing correlation math picks up multi-leg additions for free)."""
    for ld in leg_details:
        st.session_state.slip.append({
            "player": ld["player"], "stat": ld["stat"], "choice": ld["choice"], "line": ld["line"],
            "underdog_multiplier": ld["decimal_price"], "my_prob": ld["my_prob"],
            "team": ld["team"], "position_prop": ld["position_prop"],
        })


# ==================================================================== Betting

def page_weekly_bet_slip():
    st.title("🎯 Weekly Bet Slip")
    st.caption(
        "Generates real, sized bet suggestions from live model predictions and current "
        "Underdog prices, on demand — run it whenever you're actually about to bet. "
        "You place every bet yourself; this only suggests and sizes."
    )
    with st.expander("How this works, and what to trust"):
        st.write(
            "Each pick's probability is the model's estimate for Underdog's **real** line, "
            "corrected for the model's measured under-lean and blended 35/65 with the "
            "de-vigged market price — the combination that has scored best against real "
            "Underdog closing lines so far (see **Picks → Track record**; "
            "still only a few graded weeks). Picks must also clear the model's own "
            "confidence bar and a line-divergence check, so a prediction is never used "
            "against a materially different number than it was computed for.\n\n"
            "Every suggestion is an entry Underdog will actually take: 2–3 picks, one per "
            "player, from at least 2 teams — the same rules and correlation-adjusted odds "
            "as the Advanced builder and +EV Finder. No suggested entries share a player. "
            "Stakes are Kelly-fraction sized against the entry's real payout. Every pick "
            "in an entry has to hit, so each one multiplies the error — most entries lose "
            "even when the picks are good. Only wager what you can afford to lose."
        )

    underdog_freshness_bar(load_underdog_props(), key="slip")
    if "wbs_budget" not in st.session_state:
        st.session_state["wbs_budget"] = 10.0

    def _preset():
        pick = st.session_state.get("wbs_budget_preset")
        if pick:
            st.session_state["wbs_budget"] = float(pick.strip("$"))

    b1, b2 = st.columns([3, 2])
    b1.pills("Budget", ["$5", "$10", "$25", "$50"], key="wbs_budget_preset", on_change=_preset)
    budget = b2.number_input("Weekly budget ($)", min_value=1.0, step=1.0, key="wbs_budget")

    if st.button("Generate this week's bets", type="primary", width="content"):
        try:
            with st.spinner("Pulling live predictions and current Underdog prices..."):
                # Same proven-pick pool as Picks / My parlay (pick_rules.annotate).
                from simple_pages import get_picks
                from generate_weekly_bet_slip import pool_from_picks
                picks, _ = get_picks()
                matched = pool_from_picks(picks) if not picks.empty else pd.DataFrame()
                candidates = build_entry_candidates(None, pool=matched)
                allocated = allocate_budget(candidates, budget)
            st.session_state["bet_slip_result"] = {
                "matched_count": len(matched), "candidate_count": len(candidates),
                "allocated": allocated, "budget": budget,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
        except FileNotFoundError as e:
            st.error(f"Missing data: {e}. Run the data pulls first from **Research → Data**.")

    result = st.session_state.get("bet_slip_result")
    if not result:
        return
    changed_at = st.session_state.get("underdog_lines_changed_at")
    if changed_at and result.get("generated_at") and changed_at > result["generated_at"]:
        st.warning("Underdog lines have moved since these bets were generated — click "
                   "**Generate this week's bets** again before entering any of them.", icon="🔄")

    yard_divider("MATCHED PROPS")
    st.caption(
        f"{result['matched_count']} proven picks on the board (same rules as Picks) · "
        f"{result['candidate_count']} valid Underdog entries +EV at real prices."
    )

    if not result["allocated"]:
        st.info("No valid +EV entries clear the bar right now. Suggestion: skip this week rather than force a weak bet.")
        return

    for i, c in enumerate(result["allocated"]):
        edge = c["model_prob"] * c["decimal_odds"] - 1
        with st.container(border=True):
            head, badge_col, action = st.columns([5, 1, 1])
            with head:
                st.markdown(f"**${c['suggested_stake']:.2f}** — {c['description']}")
                st.caption(f"{c['type']} · all hit {c['model_prob']*100:.1f}% · payout {c['decimal_odds']:.2f}x")
            with badge_col:
                st.badge(f"{edge*100:+.1f}% edge", color="green" if edge > 0 else "red")
            with action:
                if st.button("➕ Add to slip", key=f"wbs_add_{i}", width="stretch"):
                    _add_leg_details_to_slip(c["leg_details"])
                    st.toast(f"Added to the Advanced builder ({len(c['leg_details'])} leg(s))", icon="✅")

    total = sum(c["suggested_stake"] for c in result["allocated"])
    # The one saturated field the design system allows per page -- these three
    # numbers are the page's answer, so they get it rather than a metric row.
    stat_band([
        ("Total suggested", f"${total:.2f}"),
        ("Of budget", f"${result['budget']:.2f}"),
        ("Legs in your slip now", str(len(st.session_state.slip))),
    ])
    if total < result["budget"] - 0.01:
        st.caption(f"${result['budget'] - total:.2f} intentionally unallocated — not enough qualifying "
                   "+EV opportunities to use the full budget this week. That's fine; forcing it isn't.")

    if st.session_state.slip and st.button("Go build/review your parlay →", type="secondary"):
        nav_registry.go("parlay_builder")


def page_parlay_builder():
    st.title("🧩 Advanced builder")
    st.caption(
        "Add legs, filter by real model confidence, and see combined parlay math "
        "before anything gets placed."
    )

    df = load_csv_if_exists("underdog_props.csv")
    predictions = load_current_predictions()

    if df is None:
        st.warning("`underdog_props.csv` hasn't been pulled yet. Run it from **Research → Data** first.")
        st.stop()
    underdog_freshness_bar(df, key="builder")

    if predictions is not None:
        predictions = predictions.copy()
        predictions["_match_key"] = predictions["player_display_name"].apply(normalize_name)
        # "Freshest available" rather than a hardcoded season -- stays correct as new
        # data gets pulled without needing to update this each year.
        freshest_season = predictions["stats_as_of_season"].max()
    else:
        st.info(
            "No model predictions found yet — run `python3 models/current_predictions.py` "
            "to generate them (covers receiving yards, rushing yards, passing yards, and "
            "receptions). No props can be added as legs until predictions exist — every "
            "leg here needs a real model behind it, not a manual guess."
        )

    # Live depth-chart status (Q/PUP/IR/SUS/NFI/O), refreshed daily -- separate from
    # the trained models (no historical archive exists to validate it as a feature
    # yet, see README), but genuinely useful as a live warning next to a prediction
    # since it updates same-day, unlike the official injury report it supplements.
    depth = load_csv_if_exists("footballguys_depth.csv")
    if depth is not None:
        depth_status = (
            depth[depth["status"].notna()]
            .assign(_match_key=lambda d: d["player_name"].apply(normalize_name))
            .drop_duplicates(subset="_match_key")
            .set_index("_match_key")["status"]
        )
        # Current team, from the same live pull -- NOT predictions' own recent_team,
        # which comes from weekly_stats.csv and is only as fresh as that player's most
        # recent GAME (currently frozen at 2024, see utils._default_pull_years -- real
        # bug found 2026-08-16: a since-traded player still showed his old team,
        # because the prediction was generated from his last known game stats, not
        # his current roster spot). Footballguys' depth chart is pulled fresh and
        # reflects actual current rosters regardless of how stale weekly_stats is.
        # Footballguys' "LAR" vs. nflverse's "LA" for the Rams -- confirmed 2026-08-22
        # by diffing footballguys_depth.csv's team_abbr set against schedules.csv's
        # (the only live mismatch found; OAK/SD/STL only appear in old historical
        # schedule rows for since-relocated franchises, not a current-data problem).
        # Normalized here, not at every place a team code gets compared against
        # nflverse-sourced data, since this is a fresh Series built just for this
        # name->team lookup -- doesn't touch the Depth Charts page's own separate
        # read of the same raw file.
        TEAM_ABBR_TO_NFLVERSE = {"LAR": "LA"}
        depth_team = (
            depth.assign(_match_key=lambda d: d["player_name"].apply(normalize_name))
            .drop_duplicates(subset="_match_key")
            .set_index("_match_key")["team_abbr"]
            .replace(TEAM_ABBR_TO_NFLVERSE)
        )
    else:
        depth_status = None
        depth_team = None

    schedules_df = load_csv_if_exists("schedules.csv")
    team_next_week = _team_next_week_lookup(schedules_df) if schedules_df is not None else None
    team_next_gameday = _team_next_gameday_lookup(schedules_df) if schedules_df is not None else None

    photo_map = load_player_photos()
    tab_slip, tab_add = st.tabs([f"📋 Current slip ({len(st.session_state.slip)})", "➕ Add legs"])

    with tab_add:
        # Everything addable here IS a prop Underdog is offering right now --
        # score_underdog_board() below starts from underdog_props.csv, not from the
        # model's full prediction grid (which covers ~3300 player/stat combos
        # Underdog isn't even offering this week). Each row gets the model's
        # probability recomputed against the REAL Underdog line where a continuous
        # weekly stat exists to estimate variance from, otherwise its stored
        # proxy-line probability.
        st.subheader("Confidence filter")
        # The old "~78% accurate at 0.4" claim came from the outcome-selected training
        # population (fixed 2026-10-02) -- it isn't achievable live, so it's gone.
        st.caption(
            "Confidence is how far the model's probability for Underdog's real line sits from a "
            "coin flip (0 = 50/50, 1 = certain). Higher is the model's stronger opinion, not a "
            "guaranteed hit rate — see Picks → Track record for how picks have "
            "actually done against real Underdog lines."
        )
        # A range, not just a floor -- a floor-only filter can't isolate a middle
        # band (e.g. "show me the 0.4-0.7 picks, not the >0.7 ones I've already
        # bet"). Defaults to [0.4, 1.0].
        min_confidence, max_confidence = st.slider(
            "Confidence range to show", 0.0, 1.0, (0.4, 1.0), 0.05,
            help="0 = coinflips included. Drag both ends to isolate a band instead of just a floor.",
        )
        opt_a, opt_b, opt_c = st.columns([2, 2, 3])
        with opt_a:
            scope_choice = st.segmented_control(
                "Prop scope", ["Game", "Period", "Season", "All"], default="Game",
                help="Season-long and quarter/half props are a different bet shape "
                     "and price very differently -- default is single-game legs.",
            ) or "Game"
        with opt_b:
            model_only = st.toggle(
                "Model-backed only", value=True,
                help="On: only Underdog props a trained model covers. Off: also show "
                     "the rest of Underdog's board (receiving_long, tackles, "
                     "passing_att, ...) with no confidence.",
            )
        with opt_c:
            meaningful_only = st.toggle(
                "Meaningful lines only", value=True,
                help="Hide game props with a trivially low line (rushing < 24.5, "
                     "receiving < 19.5, receptions < 2.5, ...) -- those are "
                     "'does this benchwarmer touch the ball' questions where the "
                     "model's 99%-confident is noise and the payout is tiny.",
            )

        weekly_stats_for_std = load_csv_if_exists("weekly_stats.csv")

        name_col = find_column(df, ["full_name", "player_name", "name"])
        stat_col = find_column(df, ["stat_name", "stat"])
        line_col = find_column(df, ["stat_value", "line", "value"])
        choice_col = find_column(df, ["choice"])
        # decimal_price first, not payout_multiplier -- a real bug found 2026-08-16:
        # payout_multiplier is Underdog's own internal boost ratio (hovers around
        # 1.00, e.g. 1.06/0.86 for a boosted/reduced leg), not the actual payout.
        # decimal_price is the real "multiply your stake by this" number (1.90x,
        # 2.08x, etc.) and is what the rest of this codebase already treats as the
        # real price (see generate_weekly_bet_slip.py). Priority-list matching had
        # been silently preferring the wrong one since payout_multiplier happens to
        # exist in the pulled data and was listed first.
        mult_col = find_column(df, ["decimal_price", "payout_multiplier", "multiplier", "odds", "american_price"])

        if not name_col or not stat_col:
            st.error(
                "Couldn't find the expected player/stat columns in underdog_props.csv. "
                f"Actual columns: {list(df.columns)}"
            )
        else:
            # Team comes from the live depth-chart pull (see depth_team above), not
            # from underdog_props.csv itself -- that file has no plain team-abbrev
            # column, only an internal team_id UUID. Computed here (not just at
            # render time) so the team filter's own option list and the actual
            # filtering both use the same source.
            df = df.copy()
            if depth_team is not None:
                df["_team"] = df[name_col].apply(normalize_name).map(depth_team)
            else:
                df["_team"] = None
            # Week comes from each player's TEAM's next unplayed game (see
            # _team_next_week_lookup) rather than predictions' own next_week --
            # that column only exists for props that matched a trained model, and a
            # week filter should cover every card, matched or not.
            df["_week"] = df["_team"].map(team_next_week) if team_next_week is not None else None

            search_col, type_col, team_col_ui, week_col_ui = st.columns([2, 2, 1, 1])
            with search_col:
                search = st.text_input("Search player", placeholder="Type a name and press Enter…")
            with type_col:
                prop_type_options = sorted(df[stat_col].dropna().unique())
                prop_type_filter = st.multiselect(
                    "Parlay type", options=prop_type_options, format_func=_pretty_stat,
                    placeholder="All types",
                )
            with team_col_ui:
                if depth_team is not None:
                    team_options = sorted(df["_team"].dropna().unique())
                    team_filter = st.multiselect("Team", options=team_options, placeholder="All teams")
                else:
                    team_filter = []
                    st.caption("Team filter needs Footballguys depth chart data.")
            with week_col_ui:
                if team_next_week is not None:
                    week_options = sorted(int(w) for w in df["_week"].dropna().unique())
                    week_filter = st.multiselect("Week", options=week_options, placeholder="All weeks")
                else:
                    week_filter = []
                    st.caption("Week filter needs schedules.csv.")

            # THE Underdog board, one row per offered prop option, with the model
            # attached and its probability recomputed against the real line where a
            # weekly stat exists to estimate variance from. This is the source of
            # truth for what's biddable -- no more phantom props from the model's
            # full prediction grid that Underdog isn't offering.
            board = score_underdog_board(df, predictions, weekly_stats_for_std)
            n_props = board.drop_duplicates([name_col, stat_col, line_col]).shape[0]
            n_modeled = board[board["has_model"]].drop_duplicates([name_col, stat_col, line_col]).shape[0]
            st.metric("Underdog props on the board", f"{n_props}  ·  {n_modeled} model-backed")

            options_df = board[board[name_col].astype(str).str.contains(search, case=False, na=False)] if search else board
            if scope_choice != "All":
                options_df = options_df[options_df["scope"] == scope_choice.lower()]
            if prop_type_filter:
                options_df = options_df[options_df[stat_col].isin(prop_type_filter)]
            if team_filter:
                options_df = options_df[options_df["_team"].isin(team_filter)]
            if week_filter:
                options_df = options_df[options_df["_week"].isin(week_filter)]
            narrowed = bool(search) or bool(prop_type_filter) or bool(team_filter) or bool(week_filter)

            options_df = options_df.copy()
            # One-sided markets (anytime-TD style): Underdog only offers OVER, so a
            # high symmetric confidence can just mean "very sure this WON'T happen" --
            # not biddable. Drop rows whose only offered side is the one the model
            # dislikes. Read from the data, not a hardcoded stat-type list.
            both_sides = options_df.groupby([name_col, stat_col, line_col])[choice_col].transform(
                lambda s: set(s.astype(str).str.lower()) >= {"over", "under"}
            ).astype(bool)
            has_model = options_df["has_model"].astype(bool)
            unbettable = ~both_sides & has_model & (options_df["side_prob"].fillna(1.0) < 0.5)
            in_range = options_df["confidence"].between(min_confidence, max_confidence)
            low_line = options_df.apply(
                lambda r: is_low_noise_line(r[stat_col], r[line_col]), axis=1
            ) if len(options_df) else pd.Series(dtype=bool)

            n_out_range = int((has_model & ~in_range & ~unbettable & ~low_line).sum())
            n_no_model = int((~has_model & ~low_line).sum())
            n_low = int(low_line.sum()) if meaningful_only else 0

            keep = ~unbettable
            if model_only:
                keep = keep & has_model
            if meaningful_only:
                keep = keep & ~low_line
            keep = keep & (in_range | ~has_model | narrowed)
            options_df = options_df[keep]

            if not narrowed:
                parts = []
                if n_out_range:
                    parts.append(f"{n_out_range} outside the confidence range")
                if n_low:
                    parts.append(f"{n_low} with a trivially low line")
                if n_no_model and model_only:
                    parts.append(f"{n_no_model} with no model (toggle **Model-backed only** off to show)")
                if parts:
                    st.caption("Hidden: " + " · ".join(parts) + ".")

            options_df = options_df.sort_values("confidence", ascending=False, na_position="last")

            if not narrowed:
                options_df = options_df.head(50)

            if not mult_col:
                st.info(
                    "Note: no obvious odds/payout column found in the pulled data yet — "
                    "re-check this once `pull_underdog.py` has run against live data."
                )

            # One card per (player, stat, line) -- Underdog's own data has separate
            # rows per side (over/under), which used to mean two near-identical rows
            # with no way to compare them. The whole point of pulling live prices is
            # to show what the model thinks EACH side is worth, so both sides render
            # together: their real (possibly asymmetric -- confirmed 2026-08-16 some
            # props price over/under differently, e.g. 2.08x/1.75x) decimal_price
            # multiplier and the model's predicted hit probability for that specific
            # side, side by side.
            group_cols = [name_col, stat_col, line_col]
            for (player_name, stat_name, line_value), group in options_df.groupby(group_cols, dropna=False, sort=False):
                over_rows = group[group[choice_col].astype(str).str.lower() == "over"]
                under_rows = group[group[choice_col].astype(str).str.lower() == "under"]
                over_row = over_rows.iloc[0] if not over_rows.empty else None
                under_row = under_rows.iloc[0] if not under_rows.empty else None
                any_row = over_row if over_row is not None else under_row

                # score_underdog_board() already did the model match + real-line
                # recompute per row -- model_prob_over is P(over the REAL Underdog
                # line) where a weekly stat exists to estimate variance from, else
                # the model's stored proxy-line probability. real_line_used says
                # which. has_model rows with model_only off still render, just
                # without a confidence.
                recomputed_prob_over = any_row.get("model_prob_over")
                has_model = bool(any_row.get("has_model")) and pd.notna(recomputed_prob_over)
                real_line_used = bool(any_row.get("real_line_used"))

                fbg_status = depth_status.get(normalize_name(player_name)) if depth_status is not None else None

                with st.container(border=True):
                    photo_col, info_col = st.columns([1, 5])
                    with photo_col:
                        _leg_photo(player_name, photo_map)
                    with info_col:
                        # Current team from the live depth chart, not predictions'
                        # own (currently 2024-frozen) recent_team -- see depth_team
                        # comment above. Shown regardless of has_model now, since it's
                        # an independent source: a player with no model match can
                        # still show their real current team.
                        team = depth_team.get(normalize_name(player_name)) if depth_team is not None else None
                        position = any_row.get("position") if has_model else None
                        # Which game this prop is actually FOR -- previously only used
                        # internally to build the Week filter's options, never shown on
                        # the card itself, so there was no way to tell at a glance which
                        # week/date a prop belonged to without opening the filter.
                        week_num = team_next_week.get(team) if team_next_week is not None and team else None
                        game_date = team_next_gameday.get(team) if team_next_gameday is not None and team else None
                        when = f"Wk {int(week_num)} · {game_date}" if pd.notna(week_num) and game_date else None
                        meta = " · ".join(str(b) for b in [team, position, when] if pd.notna(b) and b)
                        # Same player-profile dialog as Depth Charts, not a second
                        # one -- name_col/stat_col/line_col already make this key
                        # unique per card the same way the Add buttons below are keyed.
                        if st.button(player_name, key=f"pname_{player_name}_{stat_name}_{line_value}", type="tertiary"):
                            _player_detail_dialog({
                                "player_name": player_name,
                                "team_abbr": team,
                                "position": position,
                                "status": fbg_status,
                            })
                        if meta:
                            st.caption(meta)
                        st.markdown(f"{_pretty_stat(stat_name)} — **{line_value}**")
                        badges = st.columns(3)
                        b_i = 0
                        if has_model:
                            stats_season = any_row.get("stats_as_of_season")
                            if pd.notna(stats_season):
                                stats_week = int(any_row["stats_as_of_week"])
                                if stats_season < freshest_season:
                                    with badges[b_i]:
                                        st.badge(f"stale: {int(stats_season)} wk{stats_week}", icon="⚠️", color="red")
                                    b_i += 1
                        if fbg_status:
                            with badges[b_i]:
                                st.badge(fbg_status, icon="🚑", color="red", help="Footballguys depth chart status, pulled today")
                            b_i += 1
                        if has_model and not real_line_used and b_i < 3:
                            with badges[b_i]:
                                st.badge("vs proxy line", color="gray",
                                         help="No continuous weekly stat to estimate variance for this "
                                              "prop type — confidence is the model's proxy-line probability, "
                                              "not recomputed against the real Underdog number.")
                            b_i += 1

                    _p = recomputed_prob_over if pd.notna(recomputed_prob_over) else None
                    side_specs = [
                        ("OVER", "over", over_row, _p),
                        ("UNDER", "under", under_row, (1 - _p) if _p is not None else None),
                    ]
                    side_cols = st.columns(2)
                    for side_col, (label, choice, side_row, side_prob) in zip(side_cols, side_specs):
                        with side_col:
                            if side_row is None:
                                st.caption(f"{label} not offered")
                                continue
                            st.markdown(f"**{label}**")
                            if has_model and side_prob is not None:
                                # Confidence recomputed from the real-line probability
                                # itself (distance from a coinflip), not the model's
                                # stored proxy-based confidence value -- that number
                                # answered a different question (proxy line) than the
                                # one now being displayed (real Underdog line).
                                _confidence_badge(side_prob, abs(side_prob - 0.5) * 2)
                                _side_tier(side_prob)
                            else:
                                st.caption("No model prediction")
                            price = side_row.get(mult_col) if mult_col else None
                            st.caption(f"Pays {float(price):.2f}x" if pd.notna(price) else "Price unknown")
                            if st.button(f"➕ Add {label}", key=f"add_{player_name}_{stat_name}_{line_value}_{choice}", width="stretch"):
                                position_prop = None
                                if has_model and pd.notna(any_row.get("position")) and pd.notna(any_row.get("prop_type")):
                                    position_prop = f"{any_row['position']} {any_row['prop_type']}"
                                st.session_state.slip.append({
                                    "player": player_name,
                                    "stat": stat_name,
                                    "choice": choice,
                                    "line": line_value,
                                    "underdog_multiplier": float(price) if pd.notna(price) else None,
                                    "my_prob": float(side_prob) if (has_model and side_prob is not None) else 0.55,
                                    # Whether my_prob above is a real recomputed
                                    # probability (against the real Underdog line) or
                                    # just the 0.55 placeholder for a leg with no
                                    # model match at all -- the slip display needs to
                                    # know this so it never shows a placeholder as if
                                    # it were a real, fixed, computed number.
                                    "has_model": bool(has_model and side_prob is not None),
                                    # Live depth-chart team, not predictions' stale
                                    # recent_team -- this feeds the slip's same-team
                                    # correlation detection, so a wrong team here
                                    # doesn't just mislabel a card, it can silently
                                    # miss or misapply a real correlation adjustment.
                                    "team": team,
                                    "position_prop": position_prop,
                                })
                                st.rerun()

    with tab_slip:
        if not st.session_state.slip:
            st.info("No legs added yet — head to the **➕ Add legs** tab, or generate suggestions on the **Weekly Bet Slip** page and send them here.")
            return

        # Real Underdog platform rules, confirmed directly against their own site
        # (underdogsports.com/games/pickem) and cross-checked against multiple
        # independent guides, not assumed: entries need 2-8 total picks, AND at
        # least 2 different real-world teams -- an entry built entirely from
        # players on one team is rejected outright, regardless of how good the
        # picks are. This tool had no check for that at all before now; you could
        # build and "price" a same-team slip here that Underdog would never accept.
        n_legs = len(st.session_state.slip)
        slip_teams = {leg.get("team") for leg in st.session_state.slip if leg.get("team")}
        n_teams_known = len(slip_teams)
        n_legs_missing_team = sum(1 for leg in st.session_state.slip if not leg.get("team"))

        if n_legs < 2:
            st.warning(f"⚠️ Underdog entries need at least 2 picks — you have {n_legs}. Add another leg before this is a real, submittable entry.")
        elif n_legs > 8:
            st.warning(f"⚠️ Underdog entries max out at 8 picks — you have {n_legs}. Remove {n_legs - 8} to make this submittable.")
        elif n_legs_missing_team:
            st.info(f"ℹ️ Team unknown for {n_legs_missing_team} leg(s) (no live depth-chart match) — can't fully verify the 2-team rule below for this slip.")
        elif n_teams_known < 2:
            st.error(
                f"🚫 **This entry wouldn't be accepted on Underdog** — all {n_legs} picks are from "
                f"{next(iter(slip_teams)) if slip_teams else 'the same team'}. Underdog requires "
                f"players from at least 2 different teams in every entry. Add a leg from another team."
            )
        else:
            st.success(f"✅ {n_teams_known} teams, {n_legs} picks — meets Underdog's entry requirements.")

        for i, leg in enumerate(st.session_state.slip):
            with st.container(border=True):
                photo_col, info_col, prob_col, action_col = st.columns([1, 3, 2, 1])
                with photo_col:
                    _leg_photo(leg["player"], photo_map)
                with info_col:
                    st.markdown(f"**{leg['player']}**")
                    st.markdown(f"{_pretty_stat(leg['stat'])} — **{str(leg['choice']).upper()} {leg['line']}**")
                with prob_col:
                    # Fixed display, not an editable slider anymore -- Alex doesn't
                    # want this changeable, it should show the model's real computed
                    # probability that the actual Underdog line hits (recomputed
                    # against the real line, see recompute_probability_for_real_line
                    # in utils.py), not an arbitrary user-adjustable guess.
                    if leg.get("has_model"):
                        st.caption("Model win probability (real Underdog line)")
                        _confidence_badge(leg["my_prob"], abs(leg["my_prob"] - 0.5) * 2)
                        fair_mult = 1 / leg["my_prob"] if leg["my_prob"] > 0 else float("inf")
                        ud_mult = leg["underdog_multiplier"]
                        if ud_mult:
                            st.caption(f"Underdog pays: {ud_mult}x (fixed)")
                            st.caption(f"Fair odds at this probability: {fair_mult:.2f}x")
                            if fair_mult < float(ud_mult):
                                st.badge("+EV", color="green")
                            else:
                                st.badge("-EV", color="red")
                        else:
                            st.caption(f"Fair odds: {fair_mult:.2f}x (Underdog odds unknown)")
                    else:
                        # No real model prediction exists for this leg -- shown
                        # honestly rather than displaying the 0.55 placeholder as if
                        # it were a real, fixed, computed probability. Also excluded
                        # from the combined-slip probability math below.
                        st.caption("⚪ No model prediction for this leg")
                        ud_mult = leg["underdog_multiplier"]
                        if ud_mult:
                            st.caption(f"Underdog pays: {ud_mult}x (fixed)")
                if action_col.button("🗑️", key=f"rm_{i}", help="Remove this leg", width="stretch"):
                    st.session_state.slip.pop(i)
                    st.rerun()

        yard_divider("CORRELATION CHECK")

        # Only legs with a real, model-backed probability go into the combined math
        # -- including the 0.55 placeholder for a no-model leg would silently
        # corrupt the "real" combined probability with a made-up number.
        model_backed_legs = [leg for leg in st.session_state.slip if leg.get("has_model")]
        n_no_model = len(st.session_state.slip) - len(model_backed_legs)
        if n_no_model:
            st.warning(
                f"⚠️ {n_no_model} leg(s) in this slip have no real model prediction and are "
                f"EXCLUDED from the combined probability below (a placeholder number would "
                f"otherwise silently corrupt it). Remove them or wait for a model match."
            )

        # Safe defaults so the Stake/Send-to-Bet-Log/Clear-slip actions below still
        # work on the FULL slip (including no-model legs) regardless of whether
        # there's anything to combine -- those aren't "combined probability"
        # actions, they operate on individual logged bets.
        adjustments, naive_prob, adjusted_prob, combined_fair_mult, weak_legs = [], 0.0, 0.0, float("inf"), []

        if not model_backed_legs:
            st.info("No legs with a real model prediction yet — nothing to combine.")
        else:
            legs_for_corr = [
                {"team": leg.get("team"), "position_prop": leg.get("position_prop"), "prob": leg["my_prob"],
                 "choice": leg.get("choice")}
                for leg in model_backed_legs
            ]
            corr_result = correlation_adjusted_parlay_probability(legs_for_corr)
            naive_prob = corr_result["naive_prob"]
            adjusted_prob = corr_result["adjusted_prob"]
            adjustments = corr_result["adjustments"]
            combined_fair_mult = 1 / adjusted_prob if adjusted_prob > 0 else float("inf")
            weak_legs = [leg for leg in model_backed_legs if leg["underdog_multiplier"] and 1 / leg["my_prob"] >= float(leg["underdog_multiplier"])]

            if adjustments:
                st.info(
                    f"⚠️ **{len(adjustments)} correlated leg pair(s) detected** (same team, same "
                    "game) — the naive independence math would be wrong for this slip. Using "
                    "real measured correlations instead:"
                )
                for pos_prop_a, pos_prop_b, phi in adjustments:
                    direction = "raises" if phi > 0 else "lowers"
                    st.caption(f"　　{pos_prop_a} + {pos_prop_b}: correlation {phi:+.2f} — {direction} the true combined hit rate vs. treating them as independent")
                col1, col2, col3 = st.columns(3)
                col1.metric("Naive (independent) probability", f"{naive_prob * 100:.1f}%")
                col2.metric("Correlation-adjusted probability", f"{adjusted_prob * 100:.1f}%",
                            delta=f"{(adjusted_prob - naive_prob) * 100:+.1f}pt")
                col3.metric("Legs without individual edge", len(weak_legs))
            else:
                col1, col2, col3 = st.columns(3)
                col1.metric("Combined true probability", f"{adjusted_prob * 100:.1f}%")
                col2.metric("Your fair combined payout", f"{combined_fair_mult:.2f}x")
                col3.metric("Legs without individual edge", len(weak_legs))

            if weak_legs:
                st.warning(
                    f"{len(weak_legs)} leg(s) don't show positive edge on their own. Parlays "
                    "should only combine legs that are already independently +EV."
                )
            else:
                st.success("Every leg shows positive edge individually, based on the probabilities above.")

        stake = st.number_input("Stake ($)", min_value=0.0, value=10.0, step=1.0)
        if model_backed_legs:
            st.write(f"Potential payout at your fair (correlation-adjusted) odds: **${stake * combined_fair_mult:.2f}**")

        yard_divider("STAKE")
        st.caption(
            "Placement isn't automated yet (Phase 5 — Claude in Chrome, home only, "
            "human-approved each time). For now this gives you a clean slip to place manually."
        )
        b1, b2 = st.columns(2)
        if b1.button("📒 Send slip to My bets (as pending)", width="stretch"):
            rows, entry_id, now = [], uuid.uuid4().hex[:10], datetime.now().isoformat()
            for leg in st.session_state.slip:
                rows.append({
                    "date": date.today().isoformat(),
                    "sport": "NFL",
                    "player": leg["player"],
                    "stat": leg["stat"],
                    "choice": leg["choice"],
                    "line": leg["line"],
                    "multiplier_or_odds": leg["underdog_multiplier"],
                    "stake": stake,  # the ENTRY's stake, same on every leg of entry_id
                    "result": "pending",
                    "notes": "Sent from Parlay Builder slip",
                    "logged_at": now,
                    "entry_id": entry_id,
                    "entry_payout": "",
                })
            err = append_bets(rows)
            if err:
                st.error(err)
            else:
                st.success(f"Logged {len(rows)} leg(s) as pending bets.")
        if b2.button("Clear slip", width="stretch"):
            st.session_state.slip = []
            st.rerun()


_STATE_BADGE = {"won": ("WON", "green"), "lost": ("LOST", "red"), "push": ("PUSH", "gray"),
                "live": ("LIVE", "blue"), "pending": ("PENDING", "orange")}
# Nocturne badge colours (bg, fg, border) per entry state, and progress-bar colour per pick status.
_STATE_STYLE = {"won": ("#2b2741", "#d2cefd", "#5d5294"), "lost": ("#3d2530", "#d1798a", "#a8566a"),
                "push": ("#292b31", "#b2b6ca", "#3f424d"), "live": ("#3d2530", "#d1798a", "#d1798a"),
                "pending": ("#292b31", "#9397ab", "#3f424d")}
_BAR_COLOR = {"hit": "#9184d9", "alive": "#5d5294", "miss": "#a8566a", "push": "#75798c"}


def _save_results(edited: pd.DataFrame) -> None:
    try:
        save_bet_results(edited)
        st.rerun(scope="app")
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't save the result change: {e}")


def _render_entry(entry_id: str, legs: pd.DataFrame, bets: pd.DataFrame, track: bool,
                  selectable: bool = False) -> None:
    """One card per entry: header (size, stake, payout, status, x/n hit) and one compact
    row per pick with its live value vs line."""
    from live_tracker import track_leg, entry_status, ICON
    tracked = []
    for idx, leg in legs.iterrows():
        stored = str(leg["result"])
        t = (track_leg(leg["player"], leg["stat"], leg["choice"], leg["line"], leg.get("date"))
             if track and stored == "pending" else None)
        status = t["status"] if t is not None else _RESULT_TO_STATUS.get(stored, "pending")
        tracked.append((idx, leg, t, status))
    state = entry_status([s for *_, s in tracked])
    n = len(tracked)
    n_hit = sum(s == "hit" for *_, s in tracked)
    stake = pd.to_numeric(legs["stake"], errors="coerce").max()
    payout = _entry_payout(legs)

    with st.container(border=True):
        import ui
        bits = [str(legs["date"].iloc[0])]
        if pd.notna(stake):
            bits.append(f"${stake:,.2f}")
        if payout:
            bits.append(f"{payout:g}x" + (f" → ${stake * payout:,.2f}" if pd.notna(stake) else ""))
        label = _STATE_BADGE[state][0]
        bg, fg, bd = _STATE_STYLE[state]
        header = (f"<div style='display:flex;align-items:center;gap:10px'>"
                  f"<span style='flex:1;min-width:0;font-size:12.5px;color:{ui.N3}'>"
                  f"<span style='font-size:13.5px;font-weight:500;color:{ui.TEXT}'>"
                  f"{'Single pick' if n == 1 else f'{n}-pick entry'}</span> · "
                  f"<span style='font-family:{ui.MONO}'>{ui.esc(' · '.join(bits))}</span></span>"
                  + ui.badge(f"{label} · {n_hit}/{n} hit" if n > 1 else label, bg, fg, bd) + "</div>")
        rows = []
        for idx, leg, t, status in tracked:
            pick = f"{str(leg['choice']).upper()} {leg['line']} {_pretty_stat(leg['stat'])}"
            bar = ""
            if t is not None and t["value"] is not None:
                value = f"{t['value']:g} / {leg['line']}" + (f" · pace {t['pace']:g}" if t.get("pace") else "")
                line_val = pd.to_numeric(leg["line"], errors="coerce")
                if pd.notna(line_val) and line_val > 0:
                    pct = min(float(t["value"]) / float(line_val), 1.0) * 100
                    bar = (f"<div style='height:3px;border-radius:2px;background:{ui.EDGE}'><div style='height:3px;"
                           f"border-radius:2px;background:{_BAR_COLOR.get(status, ui.N4)};width:{pct:.0f}%'></div></div>")
                sub = t["text"]
            elif t is not None:
                value, sub = (t["text"] or "—"), ""
            else:
                value, sub = f"result: {leg['result']}", ""
            game = " · ".join(x for x in (sub if t is not None and t["value"] is not None else "",
                                          t["game"] if t is not None else "") if x)
            rows.append(
                f"<div style='display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2.2fr) minmax(0,2fr);"
                f"align-items:center;gap:12px;padding:8px 0;border-top:1px solid rgba(233,233,237,.06)'>"
                f"<div style='display:flex;align-items:center;gap:9px;min-width:0'><span style='flex:none'>{ICON[status]}"
                f"</span><div style='display:flex;flex-direction:column;gap:1px;min-width:0'>"
                f"<span style='font-size:12.5px;font-weight:500'>{ui.esc(leg['player'])}</span>"
                f"<span style='font-size:11px;color:{ui.N3}'>{ui.esc(pick)}</span></div></div>"
                f"<div style='display:flex;flex-direction:column;gap:4px'><span style='font-size:12px;color:{ui.N1};"
                f"font-family:{ui.MONO}'>{ui.esc(value)}</span>{bar}</div>"
                f"<span style='font-size:10.5px;color:{ui.N4};font-family:{ui.MONO}'>{ui.esc(game)}</span></div>")
        html = header + "<div style='display:flex;flex-direction:column;gap:2px;margin-top:10px'>" + "".join(rows) + "</div>"
        if selectable:
            h0, h1 = st.columns([0.35, 9.65], vertical_alignment="top")
            h0.checkbox("Select entry", key=f"sel_{entry_id}", label_visibility="collapsed")
            h1.html(html)
        else:
            st.html(html)

        live_legs = [(idx, t) for idx, _, t, _ in tracked if t is not None]
        if live_legs and all(t["state"] == "final" for _, t in live_legs):
            if st.button("✔ Save final results", key=f"apply_{entry_id}",
                         help="Write each finished pick's hit / miss into the log"):
                edited = bets.copy()
                for idx, t in live_legs:
                    edited.at[idx, "result"] = _STATUS_TO_RESULT.get(t["status"], "pending")
                _save_results(edited)

        with st.expander("Edit results"):
            edited, changed = bets.copy(), False
            options = ["pending", "won", "lost", "push"]
            for idx, leg, _, _ in tracked:
                cur = leg["result"] if leg["result"] in options else "pending"
                new = st.selectbox(f"{leg['player']} — {str(leg['choice']).upper()} {leg['line']} "
                                   f"{_pretty_stat(leg['stat'])}", options, index=options.index(cur),
                                   key=f"res_{entry_id}_{idx}")
                if new != cur:
                    edited.at[idx, "result"] = new
                    changed = True
            if changed:
                _save_results(edited)


def _render_entries(bets: pd.DataFrame, show: str, track: bool, selectable: bool = False) -> None:
    order = (bets.assign(_t=bets["logged_at"].astype(str)).groupby("entry_id")["_t"].max()
             .sort_values(ascending=False).index)
    shown = 0
    for eid in order:
        legs = bets[bets["entry_id"] == eid]
        is_open = (legs["result"] == "pending").any()
        if (show == "Open" and not is_open) or (show == "Settled" and is_open):
            continue
        _render_entry(str(eid), legs, bets, track, selectable)
        shown += 1
    if not shown:
        st.info("No entries in this view.")


@st.fragment(run_every=60)
def _render_entries_live(bets: pd.DataFrame, show: str) -> None:
    st.caption(f"🔴 Live tracking from ESPN box scores · updated {datetime.now().strftime('%I:%M:%S %p')} · "
               "refreshes every 60 s")
    _render_entries(bets, show, track=True)


def _delete_toolbar(bets: pd.DataFrame) -> None:
    """Delete the entries ticked on their cards (in 'Select to delete' mode), or clear the
    whole log -- each behind a confirm step. Deleting an entry removes every pick in it.
    The selection is snapshotted into session_state when Delete is clicked: checkbox
    state alone doesn't survive the reruns between that click and the confirm."""
    if st.session_state.pop("_bl_manage_off", False):
        st.session_state["bl_manage"] = False
    entry_ids = list(dict.fromkeys(bets["entry_id"].astype(str)))
    selected = [e for e in entry_ids if st.session_state.get(f"sel_{e}")]

    d0, d1, d2 = st.columns([2, 2, 1.4])
    d0.toggle("Select to delete", key="bl_manage",
              help="Shows a checkbox on each entry (live tracking pauses while this is on).")
    if d1.button(f"🗑 Delete selected ({len(selected)})", disabled=not selected, key="bl_del_sel"):
        st.session_state["bl_confirm"] = "selected"
        st.session_state["bl_to_delete"] = selected
    if d2.button("Clear all", key="bl_clear_all"):
        st.session_state["bl_confirm"] = "all"

    confirm = st.session_state.get("bl_confirm")
    targets = [e for e in st.session_state.get("bl_to_delete", []) if e in entry_ids]
    if confirm == "selected" and targets:
        n_picks = int(bets["entry_id"].astype(str).isin(targets).sum())
        st.warning(f"Delete {len(targets)} entr{'y' if len(targets) == 1 else 'ies'} "
                   f"({n_picks} pick{'s' if n_picks != 1 else ''})? This can't be undone from the app.")
    elif confirm == "all":
        st.warning(f"Delete ALL {len(entry_ids)} entr{'y' if len(entry_ids) == 1 else 'ies'} "
                   f"({len(bets)} picks) from the bet log? This can't be undone from the app.")
    else:
        st.session_state.pop("bl_confirm", None)
        return

    c1, c2, _ = st.columns([1.4, 1, 3.6])
    if c1.button("Yes, delete", type="primary", key="bl_confirm_yes"):
        err = (clear_bet_log() if confirm == "all"
               else delete_bet_rows(bets[bets["entry_id"].astype(str).isin(targets)]))
        for e in entry_ids:
            st.session_state.pop(f"sel_{e}", None)
        for k in ("bl_confirm", "bl_to_delete"):
            st.session_state.pop(k, None)
        st.session_state["_bl_manage_off"] = True  # applied before the toggle renders next run
        if err:
            st.error(err)
        else:
            st.toast("Deleted." if confirm == "selected" else "Bet log cleared.")
            st.rerun()
    if c2.button("Cancel", key="bl_confirm_no"):
        for k in ("bl_confirm", "bl_to_delete"):
            st.session_state.pop(k, None)
        st.rerun()


def page_bet_log():
    st.title("📒 Full bet log")
    st.caption(bet_log_location())

    props_df = load_csv_if_exists("underdog_props.csv")
    if props_df is not None and "stat_name" in props_df.columns:
        stat_options = sorted(props_df["stat_name"].dropna().unique())
    else:
        preds_df = load_current_predictions()
        stat_options = sorted(preds_df["stat_name"].dropna().unique()) if preds_df is not None else []

    with st.expander("➕ Log an entry", expanded=False):
        n_picks = st.number_input("Picks in this entry", min_value=1, max_value=8, value=2, step=1,
                                  key="bl_npicks")
        with st.form("new_entry_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            bet_date = c1.date_input("Date", value=date.today())
            stake = c2.number_input("Entry stake ($)", min_value=0.0, step=1.0)
            payout = c3.text_input("Payout multiple", placeholder="e.g. 6 or 3.2x")
            legs = []
            for j in range(int(n_picks)):
                p1, p2, p3, p4 = st.columns([3, 3, 1.4, 1.4])
                player = p1.text_input(f"Pick {j + 1} · player", key=f"bl_player_{j}")
                if stat_options:
                    stat = p2.selectbox("Stat", stat_options, format_func=_pretty_stat, key=f"bl_stat_{j}",
                                        index=stat_options.index("receiving_yds") if "receiving_yds" in stat_options else 0)
                else:
                    stat = p2.text_input("Stat (e.g. receiving_yds)", key=f"bl_stat_{j}")
                choice = p3.selectbox("Side", ["over", "under"], key=f"bl_choice_{j}")
                line = p4.number_input("Line", step=0.5, key=f"bl_line_{j}")
                legs.append((player, stat, choice, line))
            notes = st.text_input("Notes")
            if st.form_submit_button("Save entry"):
                if any(not p.strip() for p, *_ in legs):
                    st.error("Every pick needs a player name.")
                else:
                    entry_id, now = uuid.uuid4().hex[:10], datetime.now().isoformat()
                    err = append_bets([{
                        "date": bet_date.isoformat(), "sport": "NFL", "player": p.strip(), "stat": s,
                        "choice": c, "line": ln, "multiplier_or_odds": "", "stake": stake,
                        "result": "pending", "notes": notes, "logged_at": now,
                        "entry_id": entry_id, "entry_payout": payout.strip(),
                    } for p, s, c, ln in legs])
                    if err:
                        st.error(err)
                    else:
                        st.success(f"Logged a {len(legs)}-pick entry." if len(legs) > 1 else "Logged a single pick.")
                        st.rerun()

    try:
        bets = load_bet_log()
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't load the bet log: {e}")
        return
    if bets.empty:
        st.info("No bets logged yet.")
        return
    bets = _with_entries(bets)

    # Entry-level summary: an entry is won only when every non-push pick won.
    from bet_entries import settle_entry
    per_entry = pd.DataFrame([{
        "stake": pd.to_numeric(g["stake"], errors="coerce").max(),
        "payout": settle[1], "state": settle[0],
    } for _, g in bets.groupby("entry_id") for settle in [settle_entry(g)]])
    settled = per_entry[per_entry["state"].isin(["won", "lost", "push"])]
    profit = sum(
        (r.stake * (r.payout - 1) if r.state == "won" else -r.stake if r.state == "lost" else 0.0)
        for r in settled.itertuples()
        if pd.notna(r.stake) and (r.state != "won" or (r.payout is not None and pd.notna(r.payout))))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Open entries", int((~per_entry["state"].isin(["won", "lost", "push"])).sum()))
    c2.metric("Won", int((per_entry["state"] == "won").sum()))
    c3.metric("Lost", int((per_entry["state"] == "lost").sum()))
    c4.metric("Staked", f"${per_entry['stake'].sum():,.0f}")
    c5.metric("Profit", f"{'-' if profit < 0 else '+'}${abs(profit):,.2f}",
              help="Settled entries only. Won entries count only when a payout multiple was logged.")

    _delete_toolbar(bets)

    f1, f2 = st.columns([3, 2])
    show = f1.segmented_control("Show", ["Open", "Settled", "All"], default="Open", key="bl_show") or "Open"
    live = f2.toggle("Live tracking", value=True, key="bl_live",
                     help="Pull each open pick's current stat from ESPN box scores every 60 s.")
    if st.session_state.get("bl_manage"):
        _render_entries(bets, show, track=False, selectable=True)
    elif live and show != "Settled":
        _render_entries_live(bets, show)
    else:
        _render_entries(bets, show, track=False)


# ==================================================================== Research

def page_overview():
    st.title("🗂️ Data Status")
    st.caption("What's been pulled, when, and how much of it there is.")

    rows = []
    for filename, source in EXPECTED_FILES.items():
        status = file_status(filename)
        if status["exists"]:
            rows.append({
                "File": filename,
                "Status": "✅ pulled",
                "Rows": f"{status['rows']:,}" if status["rows"] is not None else "?",
                "Size": f"{status['size_kb']:.0f} KB",
                "Last pulled": status["modified"].strftime("%Y-%m-%d %H:%M"),
                "Source script": source,
            })
        else:
            rows.append({
                "File": filename,
                "Status": "⬜ not pulled",
                "Rows": "—",
                "Size": "—",
                "Last pulled": "—",
                "Source script": source,
            })

    import ui
    pulled = sum(r["Status"].startswith("✅") for r in rows)
    yard_divider(f"{pulled} of {len(rows)} files pulled")
    cards = []
    for r in rows:
        ok = r["Status"].startswith("✅")
        cards.append(
            f"<div style='display:flex;align-items:center;gap:16px;padding:10px 16px;border-radius:8px;"
            f"background:{ui.ROW};box-shadow:0 0 0 1px {ui.EDGE};margin-bottom:6px'>"
            f"<span title='{'pulled' if ok else 'not pulled'}' style='width:6px;height:6px;border-radius:50%;flex:none;"
            f"background:{ui.ACCENT if ok else ui.ROSE}'></span>"
            f"<span style='flex:1;min-width:0;display:flex;flex-direction:column;gap:1px'>"
            f"<span style='font-size:12.5px;font-family:{ui.MONO};color:{ui.N1}'>{ui.esc(r['File'])}</span>"
            f"<span style='font-size:10.5px;color:{ui.N5}'>{ui.esc(r['Source script'])}</span></span>"
            f"<span style='font-size:11.5px;color:{ui.N4};font-family:{ui.MONO};width:90px;text-align:right'>"
            f"{ui.esc(r['Rows'])}{' rows' if ok else ''}</span>"
            f"<span style='font-size:11.5px;color:{ui.N4};font-family:{ui.MONO};width:80px;text-align:right'>"
            f"{ui.esc(r['Size'])}</span>"
            f"<span style='font-size:11.5px;color:{ui.N3};font-family:{ui.MONO};width:130px;text-align:right'>"
            f"{ui.esc(r['Last pulled'])}</span></div>")
    st.html("<div style='max-width:900px'>" + "".join(cards) + "</div>")
    with st.expander("As a table"):
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

    n_missing = sum(1 for r in rows if r["Status"].startswith("⬜"))
    if n_missing:
        st.info(f"{n_missing} file(s) not pulled yet — head to **Research → Data** to fetch them.")
    else:
        st.success("All expected data files are present.")


def page_nfl_stats():
    st.title("📊 NFL Stats (nflverse)")
    st.caption("Browse the raw nflverse tables the models are built on.")

    filters = st.container(border=True)
    dataset_files = list(DATASET_DISPLAY_COLUMNS.keys())
    dataset = filters.selectbox("Dataset", dataset_files, format_func=lambda f: DATASET_LABELS.get(f, f))
    df = load_csv_if_exists(dataset)

    if df is None:
        st.warning(f"**{DATASET_LABELS.get(dataset, dataset)}** hasn't been pulled yet. Run it from **Research → Data**.")
    else:
        col1, col2, col3 = filters.columns(3)
        with col1:
            if "season" in df.columns:
                seasons = sorted(df["season"].dropna().unique(), reverse=True)
                season_filter = st.multiselect("Season", seasons, default=seasons[:1] if seasons else [])
            else:
                season_filter = None
        with col2:
            team_col = next((c for c in ["team", "recent_team", "home_team", "club_code"] if c in df.columns), None)
            if team_col:
                teams = sorted(df[team_col].dropna().unique())
                team_filter = st.multiselect("Team", teams)
            else:
                team_filter = None
                team_col = None
        with col3:
            search = st.text_input("Search (any column, text match)")

        filtered = df.copy()
        if season_filter:
            filtered = filtered[filtered["season"].isin(season_filter)]
        if team_filter and team_col:
            filtered = filtered[filtered[team_col].isin(team_filter)]
        if search:
            mask = filtered.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
            filtered = filtered[mask]

        show_all = filters.checkbox(
            "Show all columns", help="Every raw column from the source file, including internal IDs and "
                                      "cross-reference keys most people never need.")

        yard_divider(f"{DATASET_LABELS.get(dataset, dataset)} · {len(filtered):,} of {len(df):,} rows")

        if show_all:
            display_df = filtered.rename(columns=_pretty_col)
        else:
            wanted = DATASET_DISPLAY_COLUMNS.get(dataset, [])
            present = [(raw, label) for raw, label in wanted if raw in filtered.columns]
            display_df = filtered[[raw for raw, _ in present]].rename(columns=dict(present))

        st.dataframe(display_df, width='stretch', height=500, hide_index=True)


STATUS_LABELS = {
    "Q": ("Questionable", "orange"),
    "O": ("Out", "red"),
    "IR": ("Injured Reserve", "red"),
    "PUP": ("PUP", "gray"),
    "SUS": ("Suspended", "violet"),
    "NFI": ("Non-Football Injury", "gray"),
}

# The offensive line + TE render as one straight "line of scrimmage" row -- deliberately
# a superset of what any one team carries (e.g. most teams have no listed Center in this
# data source, a known upstream gap -- see pull_footballguys_depth.py) so a team only
# shows the slots it actually has a starter for.
OFFENSE_LINE_ORDER = ["LT", "LG", "C", "RG", "RT", "TE"]

# Canonical left-to-right order within each defensive/special-teams group -- a superset
# of any one team's actual scheme (e.g. a 4-3 team has LDT/RDT, a 3-4 team has NT
# instead) so both render correctly: a team only shows the codes it actually has data
# for, in this order, rather than every team being forced into one scheme's slots. This
# is also *why* the front row genuinely reflects each team's real looks: a 3-4 team's
# data only ever has an NT entry, never LDT/RDT, so its line row is 3 players wide
# instead of 4 -- driven by their real depth chart, not a guessed formation.
DEFENSE_GROUPS = [
    ("Line", ["LDE", "LDT", "NT", "RDT", "RDE"]),
    ("Linebackers", ["LOLB", "LILB", "MLB", "RILB", "ROLB", "WLB", "SLB"]),
    ("Secondary", ["LCB", "RCB", "SCB", "FS", "SS"]),
]
SPECIAL_TEAMS_GROUPS = [
    ("Specialists", ["PK", "P", "LS", "H"]),
    ("Return Game", ["KR", "PR"]),
]
POSITION_GROUPS = {"defense": DEFENSE_GROUPS, "special_teams": SPECIAL_TEAMS_GROUPS}

def _status_badge(status):
    if not isinstance(status, str) or not status.strip():
        return
    label, color = STATUS_LABELS.get(status, (status, "gray"))
    st.badge(label, color=color)


@st.dialog("Player", width="large")
def _player_detail_dialog(row: dict):
    """row only strictly needs "player_name" -- everything else is optional so this
    same dialog works from both Depth Charts (full depth-chart context: position,
    depth_rank, team_name, status) and Parlay Builder (a prop leg, which has no
    depth-chart slot at all -- just whatever team/position happen to be known)."""
    player_name = row["player_name"]
    name_key = normalize_name(player_name)
    photo_url = load_player_photos().get(name_key)
    jersey = load_player_jersey_numbers().get(name_key)

    header_cols = st.columns([1, 3])
    with header_cols[0]:
        if isinstance(photo_url, str) and photo_url:
            st.markdown(f'<img src="{photo_url}" class="pm-dialog-photo">', unsafe_allow_html=True)
        else:
            initials = "".join(p[0] for p in player_name.split()[:2] if p).upper()
            st.markdown(f'<div class="pm-dialog-photo-placeholder">{initials}</div>', unsafe_allow_html=True)
    with header_cols[1]:
        st.subheader(player_name)
        depth_rank = row.get("depth_rank")
        meta_bits = [
            row.get("team_name") or row.get("team_abbr"),
            f"#{int(jersey)}" if jersey else None,
            row.get("position"),
            f"Depth #{int(depth_rank)}" if depth_rank is not None else None,
        ]
        st.caption(" · ".join(str(b) for b in meta_bits if b))
        _status_badge(row.get("status"))

    detail = get_player_detail(player_name)

    if "injury_report" in detail:
        inj = detail["injury_report"]
        with st.container(border=True):
            st.markdown(f"**Latest injury report** — Week {int(inj['week'])}, {int(inj['season'])}")
            status_val = inj.get("report_status")
            st.write(status_val if isinstance(status_val, str) and status_val.strip() else "No designation")
            primary = inj.get("report_primary_injury")
            if isinstance(primary, str) and primary.strip():
                st.caption(primary)

    predictions = detail.get("predictions")
    props = detail.get("props")
    if predictions is not None or props is not None:
        with st.container(border=True):
            st.markdown(
                "**Model predictions vs. Underdog lines** (our proxy line vs. "
                "today's actual market line, side by side)"
            )
            predicted_stats = set(predictions["stat_name"]) if predictions is not None else set()
            weekly_stats_for_std = load_csv_if_exists("weekly_stats.csv") if predictions is not None else None

            # Main case: a stat we have a model prediction for. Row-based (not a
            # single st.dataframe) specifically to keep the colored confidence
            # badge -- that's a real widget, not text, so it can't live in a
            # dataframe cell.
            if predictions is not None:
                for _, p in predictions.iterrows():
                    stat_name = p["stat_name"]
                    side = "over" if p["predicted_prob_over"] >= 0.5 else "under"
                    prob = p["predicted_prob_over"] if side == "over" else 1 - p["predicted_prob_over"]

                    matching_prop = None
                    if props is not None:
                        match = props[(props["stat_name"] == stat_name) & (props["choice"] == side)]
                        if not match.empty:
                            matching_prop = match.iloc[0]

                    # The actual fix Alex asked for: confidence based on the REAL
                    # Underdog line, not our proxy line. When a live line is
                    # matched, recompute probability against IT instead of just
                    # showing the model's raw proxy-based number -- see
                    # recompute_probability_for_real_line()'s docstring for the
                    # full reasoning (no historical archive of real past lines
                    # exists yet to retrain against, so this reuses the existing
                    # trained model's real signal and re-targets it at serving time).
                    display_prob, display_conf = prob, p["confidence"]
                    real_line_used = False
                    if matching_prop is not None and weekly_stats_for_std is not None:
                        std = estimate_player_stat_std(
                            p["player_id"], stat_name, weekly_stats_for_std, position=p["position"],
                        )
                        new_prob_over = recompute_probability_for_real_line(
                            p["predicted_prob_over"], p["proxy_line"], matching_prop["stat_value"], std,
                        )
                        if new_prob_over is not None:
                            side = "over" if new_prob_over >= 0.5 else "under"
                            display_prob = new_prob_over if side == "over" else 1 - new_prob_over
                            display_conf = abs(new_prob_over - 0.5) * 2
                            real_line_used = True

                    c1, c2, c3 = st.columns([3, 1.3, 2])
                    with c1:
                        line_shown = matching_prop["stat_value"] if real_line_used else p["proxy_line"]
                        label = "" if real_line_used else " (proxy)"
                        st.write(f"{_pretty_stat(stat_name)} {side} {line_shown}{label}")
                    with c2:
                        _confidence_badge(display_prob, display_conf)
                    with c3:
                        if matching_prop is not None:
                            price = matching_prop.get("american_price")
                            price_str = f" ({price})" if pd.notna(price) else ""
                            st.write(f"✅ UD: {matching_prop['stat_value']}{price_str}")
                        else:
                            st.caption("No live line yet — showing proxy-based confidence")

            # Secondary case: an Underdog line exists with no model prediction at
            # all -- still worth showing (nothing should just disappear), demoted
            # below the predicted rows since there's no model opinion to act on.
            if props is not None:
                unpredicted = props[~props["stat_name"].isin(predicted_stats)]
                if not unpredicted.empty:
                    st.caption("No model prediction yet for:")
                    cols = [c for c in ["stat_name", "choice", "stat_value", "american_price"] if c in unpredicted.columns]
                    extra_df = unpredicted[cols].sort_values("stat_name").copy()
                    extra_df["stat_name"] = extra_df["stat_name"].map(_pretty_stat)
                    extra_df["choice"] = extra_df["choice"].str.title()
                    extra_df = extra_df.rename(columns={"stat_name": "Stat", "choice": "Side",
                                                          "stat_value": "Line", "american_price": "Price"})
                    st.dataframe(extra_df, hide_index=True, width="stretch")

    selected_season = None
    if "recent_games" in detail or "snap_trend" in detail:
        # One season picker drives the combined table below. weekly_stats.csv goes
        # back to 2014, but the dialog used to just show the last 5 rows regardless
        # of season with no way to see anything older -- Alex asked to pick the
        # season directly instead. Also: requires an explicit choice now (a "Select a
        # season..." placeholder, not defaulting to the most recent one) -- the table
        # doesn't render at all until a real season is picked, rather than always
        # showing something immediately.
        seasons = set()
        if "recent_games" in detail:
            seasons |= set(detail["recent_games"]["season"].unique())
        if "snap_trend" in detail:
            seasons |= set(detail["snap_trend"]["season"].unique())
        # Cast to plain Python int, not numpy.int64 -- keeps it out of the display
        # strings below and avoids numpy types leaking into widget options generally.
        season_options = ["Select a season..."] + sorted((int(s) for s in seasons), reverse=True)
        picked = st.selectbox("Season", season_options, key=f"season_{name_key}")
        selected_season = picked if picked != "Select a season..." else None

    if selected_season is not None and ("recent_games" in detail or "snap_trend" in detail):
        with st.container(border=True):
            st.markdown(f"**Games — {selected_season}**")
            games = detail.get("recent_games")
            games = games[games["season"] == selected_season] if games is not None else pd.DataFrame()

            snaps = detail.get("snap_trend")
            snaps = snaps[snaps["season"] == selected_season] if snaps is not None else pd.DataFrame()

            if games.empty and snaps.empty:
                st.caption(f"No {selected_season} data for this player.")
            else:
                # Snap share merged in as columns on the same table, rather than a
                # separate section -- it's the same season/week grain as the game
                # stats, so splitting it into its own table just made you cross-
                # reference two tables for one week instead of reading one row.
                pct_cols = [c for c in ["offense_pct", "defense_pct", "st_pct"]
                            if snaps is not None and c in snaps.columns and snaps[c].fillna(0).ne(0).any()]
                if not games.empty:
                    combined = games
                    if not snaps.empty and pct_cols:
                        combined = combined.merge(
                            snaps[["week"] + pct_cols], on="week", how="left",
                        )
                elif not snaps.empty:
                    combined = snaps
                else:
                    combined = pd.DataFrame()

                stat_cols = ["passing_yards", "rushing_yards", "receptions", "receiving_yards",
                             "passing_tds", "rushing_tds", "receiving_tds", "fantasy_points_ppr"]
                opponent_col = "opponent_team" if "opponent_team" in combined.columns else "opponent"
                cols = (["week"] + ([opponent_col] if opponent_col in combined.columns else [])
                        + [c for c in stat_cols if c in combined.columns and combined[c].fillna(0).ne(0).any()]
                        + [c for c in pct_cols if c in combined.columns])
                st.dataframe(combined[cols].rename(columns=_pretty_col), hide_index=True, width="stretch")

    if not detail:
        st.caption("No model/stats/market data matched for this player yet.")

    with st.container(border=True):
        st.markdown("**Recent news**")
        # name_key alone is enough to be unique per player; position/depth_rank are
        # appended when present (Depth Charts) purely so the same real player showing
        # up at two depth-chart slots (e.g. a WR who's also the punt returner) gets
        # separate cached results per slot, matching how their card buttons are keyed.
        news_key = f"news_{name_key}_{row.get('position', '')}_{depth_rank if depth_rank is not None else ''}"
        if st.button("📰 Pull recent news", key=f"pull_{news_key}"):
            with st.spinner("Searching Google News..."):
                st.session_state[news_key] = get_player_news(player_name)
        if news_key in st.session_state:
            news_items = st.session_state[news_key]
            if not news_items:
                st.caption("No recent news found.")
            for n in news_items:
                headline = n.get("headline") or "(untitled)"
                st.markdown(f"[{headline}]({n['link']})" if n.get("link") else headline)
                meta = " · ".join(str(b) for b in [n.get("source"), n.get("published")] if b)
                if meta:
                    st.caption(meta)


def _card_button(p: pd.Series, is_starter_card: bool):
    label = p["player_name"] if is_starter_card else f"{p['depth_rank']}. {p['player_name']}"
    if isinstance(p.get("status"), str) and p["status"].strip():
        label += f"  ({p['status']})"
    # team_abbr+position+depth_rank, not footballguys_player_id -- the same real player
    # often appears twice in the source data (e.g. a WR who's also the punt returner
    # shows up under both WR and PR), which makes their player_id a legitimate
    # duplicate here even though each occurrence needs its own widget key.
    key = f"depth_card_{p['team_abbr']}_{p['position']}_{p['depth_rank']}"
    if st.button(label, key=key, type="primary" if is_starter_card else "tertiary", width="stretch"):
        _player_detail_dialog(p.to_dict())


def _player_card(starter: pd.Series, cat_df: pd.DataFrame, photo_map: dict, show_backups: bool = True):
    """One formation slot: starter's photo (or an initials placeholder when they have
    no Underdog prop to source a photo from -- common for non-skill positions), then
    up to 2 backups inline and any deeper depth in a '+N more' expander, so real depth
    stays reachable without the starter row turning into a wall of names.

    show_backups=False for every starter at a position except the deepest-ranked one
    (see _formation_row) -- a position can have more than one starter (every current
    team starts 3 WRs), and those co-starters aren't "backups" of each other, so only
    the last one in the group should list who's actually behind them on the depth
    chart."""
    with st.container(border=True):
        key = normalize_name(starter["player_name"])
        photo_url = photo_map.get(key)
        if isinstance(photo_url, str) and photo_url:
            st.markdown(f'<img src="{photo_url}" class="pm-photo">', unsafe_allow_html=True)
        else:
            initials = "".join(p[0] for p in starter["player_name"].split()[:2] if p).upper()
            st.markdown(f'<div class="pm-photo-placeholder">{initials}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="pm-pos-pill">{starter["position"]}</div>', unsafe_allow_html=True)

        _card_button(starter, is_starter_card=True)

        if not show_backups:
            return
        same_position = cat_df[cat_df["position"] == starter["position"]].sort_values("depth_rank")
        backups = same_position[same_position["depth_rank"] > starter["depth_rank"]]
        for _, b in backups.head(2).iterrows():
            _card_button(b, is_starter_card=False)
        rest = backups.iloc[2:]
        if len(rest):
            with st.expander(f"+{len(rest)} more"):
                for _, b in rest.iterrows():
                    _card_button(b, is_starter_card=False)


def _formation_row(starters: list[pd.Series], cat_df: pd.DataFrame, photo_map: dict):
    if not starters:
        return
    max_rank_by_position: dict[str, int] = {}
    for s in starters:
        pos = s["position"]
        max_rank_by_position[pos] = max(max_rank_by_position.get(pos, -1), s["depth_rank"])

    cols = st.columns(len(starters))
    for col, starter in zip(cols, starters):
        show_backups = starter["depth_rank"] == max_rank_by_position[starter["position"]]
        with col:
            _player_card(starter, cat_df, photo_map, show_backups=show_backups)


def _offense_formation(cat_df: pd.DataFrame, photo_map: dict):
    starters = cat_df[cat_df["is_starter"] == True]  # noqa: E712

    st.markdown("##### Offensive Line")
    line = [starters[starters["position"] == p].iloc[0] for p in OFFENSE_LINE_ORDER
            if p in starters["position"].values]
    _formation_row(line, cat_df, photo_map)

    # Skill positions arranged like a real backfield/receiver split rather than a
    # generic list: RB and FB (if the team carries one -- plenty don't anymore) flank
    # the QB, WRs at the outside edges. This uses each team's REAL starters, not a
    # fixed template -- e.g. every current team happens to start 3 WRs, but a team
    # that only started 2 would only show 2, because "starter" here comes straight
    # from Footballguys' own depth chart rather than an assumed personnel package.
    st.markdown("##### Skill Positions")
    wrs = starters[starters["position"] == "WR"].sort_values("depth_rank")
    rbs = starters[starters["position"] == "RB"].sort_values("depth_rank")
    qbs = starters[starters["position"] == "QB"]
    fbs = starters[starters["position"] == "FB"]
    skill = []
    if len(wrs) >= 1:
        skill.append(wrs.iloc[0])
    if len(rbs) >= 1:
        skill.append(rbs.iloc[0])
    if len(qbs) >= 1:
        skill.append(qbs.iloc[0])
    if len(fbs) >= 1:
        skill.append(fbs.iloc[0])
    if len(wrs) >= 2:
        skill.append(wrs.iloc[1])
    if len(wrs) >= 3:
        skill.append(wrs.iloc[2])
    _formation_row(skill, cat_df, photo_map)


def _grouped_formation(cat_df: pd.DataFrame, groups: list, photo_map: dict):
    starters = cat_df[cat_df["is_starter"] == True]  # noqa: E712
    present = set(cat_df["position"].unique())
    covered = {p for _, ps in groups for p in ps}
    uncovered = sorted(present - covered)
    for group_name, canonical_positions in groups + [("Other", uncovered)]:
        positions_here = [p for p in canonical_positions
                           if p in present and p in starters["position"].values]
        if not positions_here:
            continue
        st.markdown(f"##### {group_name}")
        row = [starters[starters["position"] == p].iloc[0] for p in positions_here]
        _formation_row(row, cat_df, photo_map)


# footballguys_depth.csv is the only file in the project that abbreviates the Rams
# "LAR"; pbp / rosters / coaching_staff / scheme_tendencies all use "LA". The Depth
# Charts team picker is driven by footballguys, so normalize before joining the rest.
_DEPTH_ABBR_ALIASES = {"LAR": "LA"}

STAFF_GROUP_ORDER = [
    ("head_coach", "Head Coach"),
    ("offense", "Offensive Staff"),
    ("defense", "Defensive Staff"),
    ("special_teams", "Special Teams"),
    ("strength", "Strength & Conditioning"),
    ("front_office", "Football Front Office"),
    ("other", "Other"),
]


def _identity_metric(row: pd.Series, col: str, suffix: str = "%", digits: int = 0) -> str:
    v = row.get(col)
    if v is None or pd.isna(v):
        return "—"
    return f"{v:.{digits}f}{suffix}"


def _render_team_identity(team_abbr: str):
    """Current HC/OC/DC (from the coaching-staff pull) + a scheme descriptor and
    the tendencies it's built from (play-by-play)."""
    ident = load_csv_if_exists("team_scheme_tendencies.csv")
    if ident is None or team_abbr not in set(ident["team_abbr"]):
        st.caption(
            "Scheme tendencies not built yet — run **Team scheme tendencies (from pbp)** "
            "on the Research → Data view (needs `pbp.csv`)."
        )
        return
    row = ident[ident["team_abbr"] == team_abbr].iloc[0]
    hc, oc, dc = (row.get(k) or "" for k in ("hc_name", "oc_name", "dc_name"))
    if hc:
        st.markdown(f"**Head coach:** {hc}")

    off_col, def_col = st.columns(2)
    with off_col:
        if oc:
            st.markdown(f"**Offense** &nbsp;·&nbsp; OC: {oc}")
        st.caption(row.get("off_identity") or "—")
        c = st.columns(2)
        c[0].metric("Neutral pass rate", _identity_metric(row, "off_pass_rate_neutral"))
        c[1].metric("Pass over expected", _identity_metric(row, "off_proe", suffix="", digits=1))
        c = st.columns(3)
        c[0].metric("11 personnel", _identity_metric(row, "off_11_pct"))
        c[1].metric("12 personnel", _identity_metric(row, "off_12_pct"))
        c[2].metric("21 personnel", _identity_metric(row, "off_21_pct"))
        c = st.columns(3)
        c[0].metric("Shotgun", _identity_metric(row, "off_shotgun_pct"))
        c[1].metric("Under center", _identity_metric(row, "off_under_center_pct"))
        c[2].metric("Pistol", _identity_metric(row, "off_pistol_pct"))
    with def_col:
        if dc:
            st.markdown(f"**Defense** &nbsp;·&nbsp; DC: {dc}")
        st.caption(row.get("def_identity") or "—")
        c = st.columns(2)
        c[0].metric("Blitz rate", _identity_metric(row, "def_blitz_pct"))
        c[1].metric("Box avg", _identity_metric(row, "def_box_avg", suffix="", digits=1))
        c = st.columns(3)
        c[0].metric("Base (4 DB)", _identity_metric(row, "def_base_pct"))
        c[1].metric("Nickel", _identity_metric(row, "def_nickel_pct"))
        c[2].metric("Dime+", _identity_metric(row, "def_dime_pct"))
        c = st.columns(2)
        c[0].metric("Man coverage", _identity_metric(row, "def_man_pct"))
        c[1].metric("Most-used coverage", row.get("def_top_coverage") or "—")

    st.caption(
        f"HC/OC/DC from the coaching-staff pull. Tendencies + the one-line scheme "
        f"read are computed from {row['derived_from_seasons']} regular-season "
        f"play-by-play (personnel ~90% charted, coverage ~45%)."
    )


def _render_coaching_staff(team_abbr: str):
    staff = load_csv_if_exists("coaching_staff.csv")
    if staff is None or team_abbr not in set(staff["team_abbr"]):
        st.caption(
            "Coaching staff not pulled yet — run **Coaching staff (Wikipedia)** on the "
            "Research → Data view."
        )
        return
    team_staff = staff[staff["team_abbr"] == team_abbr]
    for key, label in STAFF_GROUP_ORDER:
        grp = team_staff[team_staff["group"] == key]
        if grp.empty:
            continue
        st.markdown(f"**{label}**")
        st.dataframe(
            grp[["title", "name"]].rename(columns={"title": "Title", "name": "Name"}),
            hide_index=True, use_container_width=True,
        )


_SPOTRAC_STATUS = {"IR": "Injured Reserve", "PUP": "Reserve/PUP", "NFI": "Reserve/NFI",
                   "SUS": "Suspended", "NR": "Reserve/Did not report", "RET": "Reserve/Retired",
                   "EXE": "Commissioner exempt"}


def _render_contracts(team_abbr: str):
    """Team salary-cap sheet from Spotrac: active roster by cap hit, plus reserve
    lists with the injury/reason and their dead-cap exposure."""
    sc = load_csv_if_exists("spotrac_contracts.csv")
    if sc is None or team_abbr not in set(sc["team_abbr"]):
        st.caption("Contracts not pulled yet — run **Spotrac contracts + IR** on the "
                   "Research → Data view.")
        return
    t = sc[sc["team_abbr"] == team_abbr].copy()

    def money(v):
        return "—" if pd.isna(v) else f"${v / 1e6:.1f}M"

    active = t[t["roster_status"] == "Active"].sort_values("cap_hit", ascending=False)
    top = st.columns(3)
    top[0].metric("Players (Spotrac active)", len(active))
    top[1].metric("Top-51 cap hit", money(active["cap_hit"].nlargest(51).sum()))
    top[2].metric("Biggest cap hit", f"{active.iloc[0]['player']} · {money(active.iloc[0]['cap_hit'])}"
                  if len(active) else "—")
    if len(active) > 60:
        st.caption("⚠️ Spotrac hasn't trimmed this team to the 53 yet — active list still shows "
                   "the offseason roster.")

    show = active[["player", "position", "age", "cap_hit", "cap_pct", "cash_total", "fa_year"]].copy()
    for c in ("cap_hit", "cash_total"):
        show[c] = show[c].map(money)
    show["cap_pct"] = show["cap_pct"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}%")
    show["fa_year"] = show["fa_year"].map(lambda v: "—" if pd.isna(v) else str(int(v)))
    show.columns = ["Player", "Pos", "Age", "Cap hit", "% of cap", "Cash total", "Free agent"]
    st.dataframe(show, hide_index=True, width="stretch", height=460)

    reserve = t[t["roster_status"] != "Active"]
    for status in sorted(reserve["roster_status"].unique()):
        grp = reserve[reserve["roster_status"] == status]
        st.markdown(f"**{_SPOTRAC_STATUS.get(status, status)}** ({len(grp)})")
        r = grp[["player", "position", "reason", "cap_hit", "dead_cap"]].copy()
        r["cap_hit"] = r["cap_hit"].map(money)
        r["dead_cap"] = r["dead_cap"].map(money)
        r.columns = ["Player", "Pos", "Reason", "Cap hit", "Dead cap"]
        st.dataframe(r, hide_index=True, width="stretch")
    st.caption("Source: Spotrac. Cap % is share of the league salary cap. Dead cap is what "
               "stays on the books if the player is released.")


def _render_reserve_lists(team_abbr: str):
    """Practice squad + every reserve designation (IR, PUP, NFI, suspended, ...),
    straight from the club team-site roster pull. The formation tabs only show the
    Active 53; this is everyone else who's technically on the team."""
    ros = load_csv_if_exists("nfl_rosters.csv")
    if ros is None or team_abbr not in set(ros["team_abbr"]):
        st.caption(
            "Team-site roster not pulled yet — run **Official team-site rosters** on the "
            "Research → Data view."
        )
        return
    team_ros = ros[ros["team_abbr"] == team_abbr]
    non_active = team_ros[~team_ros["roster_status"].fillna("").str.startswith("Active")]
    if non_active.empty:
        st.caption(
            "No practice squad or reserve players listed yet — the practice squad forms "
            "after the waiver period, usually the day after final cutdowns."
        )
        return

    def _status_sort(s: str):
        return (0, s) if str(s).startswith("Practice Squad") else (1, str(s))

    cols = [c for c in ["player", "pos", "jersey", "experience", "college"] if c in non_active.columns]
    rename = {"player": "Player", "pos": "Pos", "jersey": "#", "experience": "Exp", "college": "College"}
    for status in sorted(non_active["roster_status"].dropna().unique(), key=_status_sort):
        grp = non_active[non_active["roster_status"] == status]
        st.markdown(f"**{status}** ({len(grp)})")
        st.dataframe(grp[cols].rename(columns=rename), hide_index=True, use_container_width=True)


def page_depth_charts():
    st.title("🏈 Team Depth Charts")
    st.caption(
        "Each team's real starters, laid out like a formation rather than a flat "
        "table -- a 3-4 team's line is 3 wide because that's what's actually on "
        "their depth chart, not a template. Click any player for their injury "
        "status, model predictions, current Underdog lines, and recent games."
    )
    st.caption(
        "Sources — starters/backups: Footballguys (status tags Q/PUP/IR/SUS/NFI/O) · practice "
        "squad & reserve: club team sites · contracts & IR reasons: Spotrac · "
        "coaching staff: Wikipedia · scheme tendencies: play-by-play."
    )
    df = load_csv_if_exists("footballguys_depth.csv")

    if df is None:
        st.warning("`footballguys_depth.csv` hasn't been pulled yet. Run it from **Research → Data**.")
        return

    photo_map = load_player_photos()

    team_names = df.drop_duplicates("team_abbr").set_index("team_name")["team_abbr"].sort_index()
    with st.container(border=True):
        chosen_team_name = st.selectbox("Team", team_names.index)
        team_abbr = team_names[chosen_team_name]
        team_df = df[df["team_abbr"] == team_abbr]
        team_abbr_std = _DEPTH_ABBR_ALIASES.get(team_abbr, team_abbr)

        with st.expander("Team identity — scheme & personnel", expanded=False):
            _render_team_identity(team_abbr_std)

    yard_divider(f"{chosen_team_name} depth chart")
    tabs = st.tabs(["Offense", "Defense", "Special Teams", "Practice Squad & Reserve",
                    "Contracts", "Coaching Staff"])
    with tabs[0]:
        cat_df = team_df[team_df["category"] == "offense"]
        if cat_df.empty:
            st.caption("No data pulled for this unit.")
        else:
            _offense_formation(cat_df, photo_map)
    with tabs[1]:
        cat_df = team_df[team_df["category"] == "defense"]
        if cat_df.empty:
            st.caption("No data pulled for this unit.")
        else:
            _grouped_formation(cat_df, DEFENSE_GROUPS, photo_map)
    with tabs[2]:
        cat_df = team_df[team_df["category"] == "special_teams"]
        if cat_df.empty:
            st.caption("No data pulled for this unit.")
        else:
            _grouped_formation(cat_df, SPECIAL_TEAMS_GROUPS, photo_map)
    with tabs[3]:
        _render_reserve_lists(team_abbr_std)
    with tabs[4]:
        _render_contracts(team_abbr_std)
    with tabs[5]:
        _render_coaching_staff(team_abbr_std)


UNDERDOG_DISPLAY_COLUMNS = [
    ("full_name", "Player"), ("position_display_name", "Position"), ("stat_name", "Stat"),
    ("choice", "Side"), ("stat_value", "Line"), ("american_price", "Price"),
]


def page_underdog_props():
    st.title("💰 Underdog board")
    df = load_csv_if_exists("underdog_props.csv")
    underdog_freshness_bar(df, key="props")

    if df is None:
        st.warning("`underdog_props.csv` hasn't been pulled yet. Run it from **Research → Data**.")
    else:
        import game_filter
        df = df.copy()
        df["_team"] = game_filter.teams_for_names(df["full_name"]) if "full_name" in df.columns else None
        if "match_id" in df.columns:
            # Fill players missing from the rosters file from a teammate/opponent in the same game.
            known = df.dropna(subset=["_team", "match_id"]).drop_duplicates("match_id").set_index("match_id")["_team"]
            df["_team"] = df["_team"].fillna(df["match_id"].map(known))
        sel_game = game_filter.game_filter(df["_team"], key="board")
        col1, col2 = st.columns(2)
        with col1:
            stat_col = "stat_name" if "stat_name" in df.columns else None
            stats = sorted(df[stat_col].dropna().unique()) if stat_col else []
            stat_filter = st.multiselect("Stat type", stats, format_func=_pretty_stat)
        with col2:
            search = st.text_input("Search player name")

        filtered = df.copy()
        if sel_game:
            filtered = filtered[filtered["_team"].map(game_filter.game_key) == sel_game]
        if stat_filter and stat_col:
            filtered = filtered[filtered[stat_col].isin(stat_filter)]
        if search and "full_name" in filtered.columns:
            filtered = filtered[filtered["full_name"].astype(str).str.contains(search, case=False, na=False)]

        st.caption(f"{len(filtered):,} of {len(df):,} prop options")

        # Line movement since first seen -- from the timestamped snapshot archive
        # pull_underdog.py has been saving on every run, not a new pull. Merged in
        # BEFORE the display-column selection below since it needs the raw
        # (unprettified) stat_name/choice to match the snapshot archive's own columns.
        movement = load_line_movement()
        if not movement.empty:
            filtered = filtered.merge(
                movement[["full_name", "stat_name", "choice", "line_movement"]],
                on=["full_name", "stat_name", "choice"], how="left")
        else:
            filtered["line_movement"] = pd.NA

        # underdog_props.csv carries ~65 raw API-internal columns (hex color codes,
        # request-building IDs, a literal stringified dict in "over_under") on top of
        # the handful that mean anything to a person browsing props -- unlike NFL
        # Stats, there's no "show all" toggle here, since none of those extra columns
        # are something a bettor would ever want to see.
        present = [(raw, label) for raw, label in UNDERDOG_DISPLAY_COLUMNS if raw in filtered.columns]
        display_df = filtered[[raw for raw, _ in present] + ["line_movement"]].copy()
        display_df.insert(min(1, len(present)), "Game", filtered["_team"].map(game_filter.game_label))
        if "stat_name" in [raw for raw, _ in present]:
            display_df["stat_name"] = display_df["stat_name"].map(_pretty_stat)
        if "choice" in display_df.columns:
            display_df["choice"] = display_df["choice"].str.title()
        display_df = display_df.rename(columns=dict(present))
        # Blank rather than "0.0" or "nan" for the common case (no movement yet, or
        # this prop's never appeared in an earlier snapshot) -- only a real, nonzero
        # shift is worth a bettor's attention.
        display_df["Movement"] = display_df["line_movement"].apply(
            lambda v: f"{v:+g}" if pd.notna(v) and v != 0 else "")
        display_df = display_df.drop(columns=["line_movement"])
        if {"full_name", "stat_name", "stat_value", "choice"} <= set(filtered.columns):
            import recent_form
            last5, hits5 = recent_form.table_columns(filtered["full_name"], filtered["stat_name"],
                                                     filtered["stat_value"], filtered["choice"])
            display_df["Last 5"], display_df["Hit L5"] = last5, hits5

        st.dataframe(display_df, width='stretch', height=500, hide_index=True, column_config={
            "Last 5": st.column_config.BarChartColumn(help="His last 5 games for this stat, oldest first", y_min=0),
            "Hit L5": st.column_config.TextColumn(help="How many of his last 5 games went this side's way"),
        })


def _news_page(title: str, icon: str, caption: str, filename: str, group_col: str, group_label: str,
                caption_cols: tuple[str, ...] = ("author", "published")):
    """Shared layout for the news feed pages -- same filter/card pattern, only the
    source file, the column used to group by (team vs. feed), and which extra
    columns are meaningful to show in each card's caption differ."""
    st.title(f"{icon} {title}")
    st.caption(caption)
    df = load_csv_if_exists(filename)

    if df is None:
        st.warning(f"`{filename}` hasn't been pulled yet. Run it from **Research → Data**.")
        return

    col1, col2 = st.container(border=True).columns(2)
    with col1:
        groups = sorted(df[group_col].dropna().unique()) if group_col in df.columns else []
        group_filter = st.multiselect(group_label, groups)
    with col2:
        search = st.text_input("Search headlines/summary", key=f"search_{filename}")

    filtered = df.copy()
    if group_filter:
        filtered = filtered[filtered[group_col].isin(group_filter)]
    if search:
        text_cols = [c for c in ("headline", "description", "summary") if c in filtered.columns]
        mask = pd.Series(False, index=filtered.index)
        for c in text_cols:
            mask |= filtered[c].astype(str).str.contains(search, case=False, na=False)
        filtered = filtered[mask]

    if "published" in filtered.columns:
        filtered = filtered.sort_values("published", ascending=False)
    yard_divider(f"{len(filtered):,} of {len(df):,} items")
    import ui
    # Thousands of cards at once froze the browser; show the newest first, more on tap.
    n_key = f"news_shown_{filename}"
    shown = st.session_state.get(n_key, 50)
    for _, row in filtered.head(shown).iterrows():
        with st.container(border=True):
            st.markdown(f"**{row.get('headline', '(no headline)')}**")
            group = row.get(group_col) if group_col in row.index and pd.notna(row.get(group_col)) else None
            parts = [str(row[c]) for c in caption_cols if c in row.index and pd.notna(row.get(c))]
            parts = [p for p in dict.fromkeys(parts) if p != str(group)]  # dedupe while preserving order
            st.markdown((ui.badge(str(group)) + "&nbsp; " if group is not None else "")
                        + ui.mono(" · ".join(parts), size="11px"), unsafe_allow_html=True)
            body = row.get("summary") if pd.notna(row.get("summary")) else row.get("description")
            if pd.notna(body):
                st.write(body)
            if pd.notna(row.get("athletes_tagged")) and row.get("athletes_tagged"):
                st.caption(f"Athletes: {row['athletes_tagged']}")
            if pd.notna(row.get("link")):
                st.markdown(f"[Read more]({row['link']})")
    if len(filtered) > shown and st.button(f"Show more ({len(filtered) - shown:,} left)", key=f"more_{filename}"):
        st.session_state[n_key] = shown + 50
        st.rerun()


def page_sbnation_news():
    _news_page("SB Nation Team News", "📰",
               "Daily pull from all 32 teams' SB Nation blogs — per-team breakdown ESPN's feed doesn't provide.",
               "sbnation_news.csv", "team", "Team", caption_cols=("author", "published"))


def page_nbc_news():
    _news_page(
        "NBC Sports / ProFootballTalk Rumor Mill", "📰",
        "Short, atomic insider-sourced roster/injury items (Mike Florio, Charean "
        "Williams, etc.) -- different in kind from SB Nation's longer team recaps, "
        "closer to \"ahead of the official injury report.\" Only ~4 items per feed per "
        "pull, so this accumulates over time rather than being a deep archive.",
        "nbcsports_news.csv", "feed", "Feed",
    )


# ==================================================================== Admin

def page_run_pulls():
    st.title("🔄 Run Data Pulls")
    st.caption("Runs the actual pull scripts. Output streams below once finished (can take a minute).")

    with st.container(border=True):
        st.markdown(f"**Everything** · runs all {len(PULL_SCRIPTS)} pulls below, one after another")
        run_all = st.button("▶️ Run All", type="primary", width="stretch")
    if run_all:
        n = len(PULL_SCRIPTS)
        progress = st.progress(0.0, text="Starting...")
        results = []
        for i, (label, cmd) in enumerate(PULL_SCRIPTS.items()):
            progress.progress(i / n, text=f"Running {label}... ({i + 1}/{n})")
            success, output = run_pull_script(cmd)
            results.append((label, success, output))
        progress.progress(1.0, text="Done.")

        n_ok = sum(1 for _, success, _ in results if success)
        if n_ok == n:
            st.success(f"All {n} pulls completed.")
        else:
            st.warning(f"{n_ok} of {n} pulls completed; {n - n_ok} had errors.")
        for label, success, output in results:
            with st.expander(f"{'✅' if success else '❌'} {label}"):
                st.code(output or "(no output)")

    yard_divider("MANUAL PULLS")

    clicked = None
    with st.container(border=True):
        cols = st.columns(3)
        for i, label in enumerate(PULL_SCRIPTS):
            if cols[i % 3].button(f"Run: {label}", width="stretch"):
                clicked = label
    if clicked is not None:
        with st.spinner(f"Running {clicked}..."):
            success, output = run_pull_script(PULL_SCRIPTS[clicked])
        if success:
            st.success(f"{clicked} completed.")
        else:
            st.error(f"{clicked} failed or had errors.")
        st.code(output or "(no output)")


# ==================================================================== Navigation
# Five tabs (2026-10-20 cleanup). Each older page is now a view inside one of them,
# picked from the pills at the top of the tab -- nothing was removed, only regrouped.
# nav_registry.LINKS maps the old page keys to their new home for go() links.

def _data_view():
    page_overview()
    yard_divider("RUN DATA PULLS")
    page_run_pulls()


TABS = {
    "picks": {"Top picks": page_picks, "+EV Finder": page_ev_finder,
              "Underdog board": page_underdog_props, "Track record": page_model_performance},
    "build": {"My parlay": page_build, "Weekly slip": page_weekly_bet_slip,
              "Advanced builder": page_parlay_builder},
    "my_bets": {"My bets": page_my_bets, "Full log": page_bet_log, "Bankroll": page_bankroll},
    "research": {"Players": page_player, "Compare": page_compare, "Team hub": page_team_hub,
                 "Games": page_game_center,
                 "Depth charts": page_depth_charts, "Matchups": page_matchups, "Usage": page_usage,
                 "NFL stats": page_nfl_stats, "Data": _data_view},
    "news": {"This week": page_home, "Injuries": page_injuries,
             "SB Nation": page_sbnation_news, "NBC/PFT": page_nbc_news},
}
nav_registry.HUBS.update({k: list(v) for k, v in TABS.items()})


def _tab(key: str):
    def run():
        nav_registry.show_hub(key, TABS[key])
    run.__name__ = f"tab_{key}"  # st.Page derives the default url path from this
    return run


PAGE_PICKS = st.Page(_tab("picks"), title="Picks", icon=":material/star:", default=True)
PAGE_BUILD = st.Page(_tab("build"), title="My parlay", icon=":material/playlist_add_check:", url_path="build")
PAGE_MY_BETS = st.Page(_tab("my_bets"), title="My bets", icon=":material/receipt_long:", url_path="my_bets")
PAGE_RESEARCH = st.Page(_tab("research"), title="Research", icon=":material/query_stats:", url_path="research")
PAGE_NEWS = st.Page(_tab("news"), title="News", icon=":material/newspaper:", url_path="news")

nav_registry.PAGES.update({
    "picks": PAGE_PICKS, "build": PAGE_BUILD, "my_bets": PAGE_MY_BETS,
    "research": PAGE_RESEARCH, "news": PAGE_NEWS,
})

nav = st.navigation([PAGE_PICKS, PAGE_BUILD, PAGE_MY_BETS, PAGE_RESEARCH, PAGE_NEWS], position="top")

nav.run()
