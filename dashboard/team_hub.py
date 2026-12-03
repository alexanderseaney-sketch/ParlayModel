"""
Team hub: pick your team, then line it up against any other team -- this season's
results, side-by-side numbers, stat leaders, injuries and the latest team-blog
headlines. Free data only (nflverse schedules / weekly stats / injuries and the
SB Nation headline pull); no AI, no API key.

Grew out of the SB Nation assistant demo (2026-12-03): the same "my team vs any
team" idea, built into the app instead of on someone else's site.
"""
import html

import pandas as pd
import streamlit as st

import ui
from utils import load_csv_if_exists

# (full name, primary colour, secondary colour). Colours only -- no logos.
TEAMS = {
    "ARI": ("Arizona Cardinals", "#97233F", "#FFB612"), "ATL": ("Atlanta Falcons", "#A71930", "#A5ACAF"),
    "BAL": ("Baltimore Ravens", "#241773", "#9E7C0C"), "BUF": ("Buffalo Bills", "#00338D", "#C60C30"),
    "CAR": ("Carolina Panthers", "#0085CA", "#BFC0BF"), "CHI": ("Chicago Bears", "#0B162A", "#C83803"),
    "CIN": ("Cincinnati Bengals", "#FB4F14", "#4A4A4A"), "CLE": ("Cleveland Browns", "#311D00", "#FF3C00"),
    "DAL": ("Dallas Cowboys", "#003594", "#869397"), "DEN": ("Denver Broncos", "#FB4F14", "#002244"),
    "DET": ("Detroit Lions", "#0076B6", "#B0B7BC"), "GB": ("Green Bay Packers", "#203731", "#FFB612"),
    "HOU": ("Houston Texans", "#03202F", "#A71930"), "IND": ("Indianapolis Colts", "#002C5F", "#A2AAAD"),
    "JAX": ("Jacksonville Jaguars", "#006778", "#D7A22A"), "KC": ("Kansas City Chiefs", "#E31837", "#FFB81C"),
    "LV": ("Las Vegas Raiders", "#000000", "#A5ACAF"), "LAC": ("Los Angeles Chargers", "#0080C6", "#FFC20E"),
    "LA": ("Los Angeles Rams", "#003594", "#FFA300"), "MIA": ("Miami Dolphins", "#008E97", "#FC4C02"),
    "MIN": ("Minnesota Vikings", "#4F2683", "#FFC62F"), "NE": ("New England Patriots", "#002244", "#C60C30"),
    "NO": ("New Orleans Saints", "#101820", "#D3BC8D"), "NYG": ("New York Giants", "#0B2265", "#A71930"),
    "NYJ": ("New York Jets", "#125740", "#8A8D8F"), "PHI": ("Philadelphia Eagles", "#004C54", "#A5ACAF"),
    "PIT": ("Pittsburgh Steelers", "#101820", "#FFB612"), "SF": ("San Francisco 49ers", "#AA0000", "#B3995D"),
    "SEA": ("Seattle Seahawks", "#002244", "#69BE28"), "TB": ("Tampa Bay Buccaneers", "#D50A0A", "#34302B"),
    "TEN": ("Tennessee Titans", "#0C2340", "#4B92DB"), "WAS": ("Washington Commanders", "#5A1414", "#FFB612"),
}
WIN, LOSS, TIE = "#2e8b57", "#5c6070", "#b8962e"


def _kickoff(gameday, gametime) -> str:
    """nflverse kickoffs are US/Eastern; show Pacific as MM/DD HH:MM AM (Alex's format)."""
    try:
        ts = pd.Timestamp(f"{gameday} {gametime}").tz_localize("America/New_York").tz_convert("America/Los_Angeles")
        return ts.strftime("%m/%d %I:%M %p")
    except Exception:
        return str(gameday)[5:].replace("-", "/")


def _games(schedules: pd.DataFrame, season: int) -> pd.DataFrame:
    s = schedules[(schedules.season == season) & (schedules.game_type == "REG")]
    rows = []
    for _, r in s.iterrows():
        for home in (True, False):
            t, o = (r.home_team, r.away_team) if home else (r.away_team, r.home_team)
            pf = r.home_score if home else r.away_score
            pa = r.away_score if home else r.home_score
            res = None if pd.isna(pf) else ("W" if pf > pa else "L" if pf < pa else "T")
            rows.append({"team": t, "opp": o, "home": home, "week": int(r.week), "res": res,
                         "pf": pf, "pa": pa, "kick": _kickoff(r.gameday, r.gametime)})
    return pd.DataFrame(rows).sort_values("week")


def _record(g: pd.DataFrame) -> str:
    w, l, t = (g.res == "W").sum(), (g.res == "L").sum(), (g.res == "T").sum()
    return f"{w}-{l}" + (f"-{t}" if t else "")


def _banner(abbr: str, g: pd.DataFrame) -> str:
    name, c1, c2 = TEAMS.get(abbr, (abbr, ui.ACCENT, ui.A_TEXT))
    done, left = g[g.res.notna()], g[g.res.isna()]
    nxt = ""
    if not left.empty:
        n = left.iloc[0]
        nxt = f"Next: Wk {n.week} {'vs' if n.home else '@'} {ui.esc(n.opp)} · {ui.esc(n.kick)}"
    pf = done.pf.mean() if len(done) else 0
    pa = done.pa.mean() if len(done) else 0
    cells = "".join(
        f"<div title='Week {r.week}' style='border-radius:5px;padding:4px 2px;text-align:center;"
        f"font-size:10.5px;line-height:1.25;background:{ {'W': WIN, 'L': LOSS, 'T': TIE}.get(r.res, ui.EDGE) if isinstance(r.res, str) else ui.EDGE};"
        f"color:{'#fff' if isinstance(r.res, str) else ui.N3}'><b style='font-size:11px'>{'' if r.home else '@'}{ui.esc(r.opp)}</b><br>"
        + (f"{int(r.pf)}-{int(r.pa)}" if isinstance(r.res, str) else f"Wk {r.week}") + "</div>"
        for r in g.itertuples())
    return (f"<div style='border-radius:12px;overflow:hidden;box-shadow:0 0 0 1px {ui.EDGE};margin-bottom:12px'>"
            f"<div style='background:{c1};border-bottom:4px solid {c2};padding:12px 16px;color:#fff'>"
            f"<div style='font-size:13px;opacity:.85'>{ui.esc(name)}</div>"
            f"<div style='display:flex;align-items:baseline;gap:14px;flex-wrap:wrap'>"
            f"<span style='font-size:34px;font-weight:700;line-height:1.1'>{_record(done)}</span>"
            f"<span style='font-size:12.5px'>{pf:.1f} scored · {pa:.1f} allowed per game</span></div>"
            f"<div style='font-size:12px;opacity:.9'>{nxt}</div></div>"
            f"<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(40px,1fr));gap:3px;padding:8px;background:{ui.TABLE_ROW}'>{cells}</div></div>")


def _team_numbers(abbr: str, g: pd.DataFrame, wk: pd.DataFrame) -> dict:
    done = g[g.res.notna()]
    n = len(done)
    w = wk[wk.recent_team == abbr]
    games_with_stats = max(w.week.nunique(), 1)
    last3 = " ".join(f"{r.res}{int(r.pf)}-{int(r.pa)}" for r in done.tail(3).itertuples())
    return {
        "Record": _record(done),
        "Points scored / game": f"{done.pf.mean():.1f}" if n else "—",
        "Points allowed / game": f"{done.pa.mean():.1f}" if n else "—",
        "Point diff / game": f"{(done.pf - done.pa).mean():+.1f}" if n else "—",
        "Pass yds / game": f"{w.passing_yards.sum() / games_with_stats:.0f}" if len(w) else "—",
        "Rush yds / game": f"{w.rushing_yards.sum() / games_with_stats:.0f}" if len(w) else "—",
        "Sacks taken / game": f"{w.sacks.sum() / games_with_stats:.1f}" if len(w) else "—",
        "Turnovers / game": (f"{(w.interceptions.sum() + w.sack_fumbles_lost.sum() + w.rushing_fumbles_lost.sum() + w.receiving_fumbles_lost.sum()) / games_with_stats:.1f}"
                             if len(w) else "—"),
        "Last 3": last3 or "—",
    }


def _leaders(abbr: str, wk: pd.DataFrame) -> list[list[str]]:
    w = wk[wk.recent_team == abbr]
    if w.empty:
        return []
    agg = w.groupby(["player_display_name", "position"]).agg(
        g=("week", "nunique"), att=("attempts", "sum"), cmp=("completions", "sum"),
        py=("passing_yards", "sum"), ptd=("passing_tds", "sum"), ints=("interceptions", "sum"),
        car=("carries", "sum"), ry=("rushing_yards", "sum"), rtd=("rushing_tds", "sum"),
        tgt=("targets", "sum"), rec=("receptions", "sum"), recy=("receiving_yards", "sum"),
        rectd=("receiving_tds", "sum")).reset_index()
    last = w.sort_values("week").groupby("player_display_name").tail(3)
    rows = []

    def add(r, line, l3col):
        l3 = last[last.player_display_name == r.player_display_name][l3col].astype(int).tolist()
        rows.append([f"<b>{ui.esc(r.player_display_name)}</b> " + ui.mono(r.position, size="10.5px"),
                     ui.esc(line), ui.mono(" / ".join(map(str, l3)), color=ui.N2, size="11px")])

    for r in agg[agg.att > 0].nlargest(1, "att").itertuples():
        add(r, f"{int(r.cmp)}/{int(r.att)}, {int(r.py)} yds, {int(r.ptd)} TD, {int(r.ints)} INT", "passing_yards")
    for r in agg[agg.car > 0].nlargest(2, "car").itertuples():
        add(r, f"{int(r.car)} car, {int(r.ry)} yds, {int(r.rtd)} TD", "rushing_yards")
    for r in agg[agg.tgt > 0].nlargest(3, "tgt").itertuples():
        add(r, f"{int(r.rec)}/{int(r.tgt)} tgt, {int(r.recy)} yds, {int(r.rectd)} TD", "receiving_yards")
    return rows


def _injuries(abbr: str, inj: pd.DataFrame | None, season: int) -> str:
    if inj is None:
        return ui.mono("injuries.csv not pulled yet")
    i = inj[(inj.team == abbr) & (inj.season == season)]
    if i.empty:
        return ui.mono("No report yet")
    wk = int(i.week.max())
    i = i[i.week == wk]
    out = []
    for r in i.itertuples():
        why = r.practice_primary_injury if isinstance(r.practice_primary_injury, str) else r.report_primary_injury
        prac = r.practice_status if isinstance(r.practice_status, str) else ""
        status = r.report_status if isinstance(r.report_status, str) else ""
        if (isinstance(why, str) and "Not injury" in why) or not (status or "Did Not" in prac or "Limited" in prac):
            continue
        tag = status or ("DNP" if "Did Not" in prac else "LP")
        bg, fg = ui.INJ_BADGE.get({"Out": "O", "Doubtful": "D", "Questionable": "Q"}.get(tag, ""), (ui.EDGE, ui.N2))
        if tag == "DNP":
            bg, fg = ui.ROSE_FILL, ui.ROSE
        out.append(ui.row_card(f"{ui.esc(r.full_name)} " + ui.mono(r.position, size="10.5px"),
                               ui.esc(why if isinstance(why, str) else "undisclosed"),
                               ui.badge(tag, bg=bg, fg=fg)))
    head = ui.mono(f"Week {wk} report", size="11px")
    return head + ("".join(out[:10]) if out else "<br>" + ui.mono("Nobody limited or out"))


def _headlines(abbr: str, news: pd.DataFrame | None) -> str:
    if news is None:
        return ui.mono("sbnation_news.csv not pulled yet")
    n = news[news.team == TEAMS[abbr][0]].sort_values("published", ascending=False).head(5)
    if n.empty:
        return ui.mono("No headlines yet")
    # Headline + link only: the feed terms allow showing headlines that link back to the article.
    return "".join(
        f"<div style='padding:6px 0;border-top:1px solid {ui.EDGE};font-size:13px'>"
        f"<a href='{ui.esc(r.link)}' target='_blank' style='color:{ui.A_TEXT};text-decoration:none'>{ui.esc(html.unescape(str(r.headline)))}</a>"
        f"<br>{ui.mono(str(r.published)[:10], size='10.5px')}</div>"
        for r in n.itertuples() if str(r.link).startswith("https://"))


def page_team_hub():
    st.title("🏈 Team hub")
    st.caption("Your team's season at a glance, side by side with any other team. "
               "Free nflverse stats, injury reports and team-blog headlines.")
    schedules = load_csv_if_exists("schedules.csv")
    weekly = load_csv_if_exists("weekly_stats.csv")
    if schedules is None or weekly is None:
        st.warning("`schedules.csv` / `weekly_stats.csv` haven't been pulled yet — run **Research → Data**.")
        return
    played = schedules[(schedules.game_type == "REG") & schedules.home_score.notna()]
    season = int(played.season.max())
    games = _games(schedules, season)
    wk = weekly[(weekly.season == season) & (weekly.season_type == "REG")]
    inj = load_csv_if_exists("injuries.csv")
    news = load_csv_if_exists("sbnation_news.csv")

    abbrs = sorted(TEAMS, key=lambda a: TEAMS[a][0])
    label = lambda a: TEAMS[a][0]
    pick = st.columns(2)
    st.session_state.setdefault("hub_team", "NYG")
    mine = pick[0].selectbox("My team", abbrs, format_func=label, key="hub_team")
    mg = games[games.team == mine]
    upcoming = mg[mg.res.isna()]
    default_opp = upcoming.iloc[0].opp if not upcoming.empty else abbrs[0]
    if st.session_state.get("hub_for") != mine:  # new team -> default the compare box to its next opponent
        st.session_state["hub_for"] = mine
        st.session_state["hub_opp"] = default_opp
    others = [a for a in abbrs if a != mine]
    if st.session_state.get("hub_opp") not in others:
        st.session_state["hub_opp"] = others[0]
    opp = pick[1].selectbox("Compare with", others, format_func=label, key="hub_opp",
                            help="Defaults to your next opponent. Pick any team.")

    cols = st.columns(2)
    for c, t in ((cols[0], mine), (cols[1], opp)):
        c.markdown(_banner(t, games[games.team == t]), unsafe_allow_html=True)

    ui.section(f"{season} side by side")
    a, b = _team_numbers(mine, games[games.team == mine], wk), _team_numbers(opp, games[games.team == opp], wk)
    rows = [[ui.esc(k), f"<b>{ui.esc(a[k])}</b>", f"<b>{ui.esc(b[k])}</b>"] for k in a]
    h2h = mg[(mg.opp == opp) & mg.res.notna()]
    if not h2h.empty:
        rows.append(["This season's meeting" + ("s" if len(h2h) > 1 else ""),
                     ui.esc(", ".join(f"Wk {r.week}: {r.res} {int(r.pf)}-{int(r.pa)}" for r in h2h.itertuples())), ""])
    ui.table(["", TEAMS[mine][0].upper(), TEAMS[opp][0].upper()], rows, ["1.2fr", "1fr", "1fr"], min_width=480)

    ui.section("Stat leaders (season · last 3 games)")
    cols = st.columns(2)
    for c, t in ((cols[0], mine), (cols[1], opp)):
        with c:
            st.markdown(f"**{TEAMS[t][0]}**")
            ui.table(["PLAYER", "SEASON", "LAST 3 (YDS)"], _leaders(t, wk), ["1.3fr", "1.6fr", "1fr"], min_width=420)

    ui.section("Injury report")
    cols = st.columns(2)
    for c, t in ((cols[0], mine), (cols[1], opp)):
        c.markdown(f"**{TEAMS[t][0]}**<br>" + _injuries(t, inj, season), unsafe_allow_html=True)

    ui.section("Latest team-blog headlines")
    cols = st.columns(2)
    for c, t in ((cols[0], mine), (cols[1], opp)):
        c.markdown(f"**{TEAMS[t][0]}**" + _headlines(t, news), unsafe_allow_html=True)
    st.caption(f"Stats through Week {int(wk.week.max()) if len(wk) else '—'} of {season}. Kickoffs in Pacific time.")
