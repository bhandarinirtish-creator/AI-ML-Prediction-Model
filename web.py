"""Clickable web page: search a league, pick a match, see the analysis.

Set your free football-data.org key in FOOTBALL_DATA_KEY, then:  streamlit run web.py
"""
import difflib
import html
import json
import os
import re
import threading
import unicodedata
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

import app

# name shown: (fixture code at football-data.org, history code at football-data.co.uk)
LEAGUES = {
    "Premier League (England)": ("PL", "E0"), "Championship (England)": ("ELC", "E1"),
    "La Liga (Spain)": ("PD", "SP1"), "Serie A (Italy)": ("SA", "I1"),
    "Bundesliga (Germany)": ("BL1", "D1"), "Ligue 1 (France)": ("FL1", "F1"),
    "Eredivisie (Netherlands)": ("DED", "N1"), "Primeira Liga (Portugal)": ("PPL", "P1"),
    # fixtures only: no matching history yet, so no analysis
    "Champions League": ("CL", None), "Brasileirão (Brazil)": ("BSA", None),
    "World Cup": ("WC", None), "European Championship": ("EC", None),
}

# names the two websites spell differently
ALIASES = {
    "manchester united": "Man United", "manchester city": "Man City",
    "nottingham forest": "Nott'm Forest", "wolverhampton wanderers": "Wolves",
    "atletico de madrid": "Ath Madrid", "club atletico de madrid": "Ath Madrid",
    "athletic": "Ath Bilbao", "athletic bilbao": "Ath Bilbao", "real sociedad": "Sociedad",
    "real betis balompie": "Betis", "rcd espanyol de barcelona": "Espanol",
    "rayo vallecano de madrid": "Vallecano", "borussia dortmund": "Dortmund",
    "borussia monchengladbach": "M'gladbach", "eintracht frankfurt": "Ein Frankfurt",
    "bayern munchen": "Bayern Munich", "koln": "FC Koln", "paris saint germain": "Paris SG",
    "internazionale milano": "Inter", "sporting clube de portugal": "Sp Lisbon",
    "sporting cp": "Sp Lisbon", "sporting clube de braga": "Sp Braga",
    "nec": "Nijmegen", "pec zwolle": "Zwolle", "fortuna sittard": "For Sittard",
}
EXTRA_WORDS = {"fc", "afc", "cf", "sc", "ac", "ssc", "as", "ss", "us", "1"}
NEPAL = timezone(timedelta(hours=5, minutes=45))
LOCK = threading.Lock()   # one analysis at a time, because they share cache files


def clean(name):
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = re.sub(r"[^a-z0-9]+", " ", plain).split()
    return " ".join(w for w in words if w not in EXTRA_WORDS)


def match_team(names, teams):
    """Find the history spelling of a team. Returns None rather than guess wildly."""
    lookup = {clean(t): t for t in teams}
    for name in map(clean, names):
        if name in lookup:
            return lookup[name]
        if ALIASES.get(name) in teams:
            return ALIASES[name]
    for name in map(clean, names):
        inside = [k for k in lookup if set(k.split()) <= set(name.split())]
        if len(inside) == 1:
            return lookup[inside[0]]
        close = difflib.get_close_matches(name, lookup, n=1, cutoff=0.85)
        if close:
            return lookup[close[0]]
    return None


@st.cache_data(ttl=60)
def fixtures(code, key):
    today = datetime.now(timezone.utc).date()
    url = (f"https://api.football-data.org/v4/competitions/{code}/matches"
           f"?dateFrom={today - timedelta(days=1)}&dateTo={today + timedelta(days=9)}")
    request = urllib.request.Request(url, headers={"X-Auth-Token": key})
    with urllib.request.urlopen(request, timeout=30) as reply:
        matches = json.load(reply)["matches"]
    return [m for m in matches if m["status"] in ("SCHEDULED", "TIMED", "IN_PLAY", "PAUSED")]


def analyse(history_code, match):
    date = pd.Timestamp(match["utcDate"][:10])
    with LOCK:
        data = app.fetch(history_code, date)
        recent = data[data["when"] > date - pd.Timedelta(days=400)]
        teams = set(recent["HomeTeam"]) | set(recent["AwayTeam"])
        sides = []
        for side in ("homeTeam", "awayTeam"):
            names = [n for n in (match[side].get("shortName"), match[side].get("name")) if n]
            found = match_team(names, teams) if names else None
            if not found:
                st.error("No history found for one of these teams. It may be newly promoted.")
                return
            sides.append(found)
        home, away = sides
        goals = app.expected(data, home, away, "FTHG", "FTAG", date)
        grid = app.score_grid(*goals)
        stats = app.outcomes(grid)
        learned = app.ml_chances(data, history_code, home, away, date, None)

    h, d, a = ((stats[k] + learned.get(k, 0)) / 2 for k in "HDA")
    show(f"""<div class="card"><h3>Who takes it?</h3>
    <div class="rope"><i style="width:{h:.1%}"></i><i style="width:{d:.1%}"></i><i style="width:{a:.1%}"></i></div>
    <div class="odds"><div><b>{h:.0%}</b>{esc(home)} win</div><div><b>{d:.0%}</b>Draw</div>
    <div><b>{a:.0%}</b>{esc(away)} win</div></div></div>""")

    total = np.add.outer(np.arange(11), np.arange(11))
    rows = [("Double chance", f"{home} or draw {h + d:.0%}, {away} or draw {a + d:.0%}"),
            ("Expected goals", f"{goals[0]:.1f} - {goals[1]:.1f}")]
    rows += [(f"Over {n} goals", f"{grid[total > n].sum():.0%}") for n in (1.5, 2.5, 3.5)]
    top = np.argsort(grid, axis=None)[::-1][:3]
    rows += [("Both teams score", f"{grid[1:, 1:].sum():.0%}"),
             ("Clean sheet", f"{home} {grid[:, 0].sum():.0%}, {away} {grid[0, :].sum():.0%}"),
             ("Likeliest scores", ", ".join(f"{i}-{j} ({grid[i, j]:.0%})"
              for i, j in zip(*np.unravel_index(top, grid.shape))))]
    extras = []
    if {"HTHG", "HTAG"} <= set(data.columns):
        share = (data["HTHG"] + data["HTAG"]).sum() / (data["FTHG"] + data["FTAG"]).sum()
        half = app.outcomes(app.score_grid(goals[0] * share, goals[1] * share))
        extras.append(("Half-time", f"{home} {half['H']:.0%}, draw {half['D']:.0%}, {away} {half['A']:.0%}"))
    for label, h_col, a_col in (("corners", "HC", "AC"), ("yellow cards", "HY", "AY")):
        if {h_col, a_col} <= set(data.columns):
            x, y = app.expected(data, home, away, h_col, a_col, date)
            extras.append((f"Expected {label}", f"{home} {x:.1f}, {away} {y:.1f}"))
    for tab, items in zip(st.tabs(["Goals and scores", "Match extras"]), (rows, extras)):
        with tab:
            show('<div class="card">' + "".join(
                f'<p class="row"><span>{k}</span><b>{esc(v)}</b></p>' for k, v in items) + "</div>")
    st.caption(f"Newest result used: {data['when'].max().date()}. Chances, not certainties.")


def esc(text):
    return html.escape(str(text))


def show(markup):
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def season_so_far(history_code):
    today = pd.Timestamp.today().normalize()
    with LOCK:
        data = app.fetch(history_code, today + pd.Timedelta(days=1))
    year = today.year if today.month >= 7 else today.year - 1
    return data[data["when"] >= pd.Timestamp(year, 7, 1)].sort_values("when")


def standings(data):
    table = {}   # team: [played, goal difference, points]
    for m in data.itertuples():
        for team, scored, conceded in ((m.HomeTeam, m.FTHG, m.FTAG), (m.AwayTeam, m.FTAG, m.FTHG)):
            row = table.setdefault(team, [0, 0, 0])
            row[0] += 1
            row[1] += int(scored - conceded)
            row[2] += 3 if scored > conceded else 1 if scored == conceded else 0
    order = sorted(table.items(), key=lambda t: (t[1][2], t[1][1]), reverse=True)
    body = "".join(f"<tr><td>{n}</td><td>{esc(t)}</td><td>{p}</td><td>{gd:+d}</td><td><b>{pts}</b></td></tr>"
                   for n, (t, (p, gd, pts)) in enumerate(order, 1))
    show(f'<div class="card"><table><tr><th></th><th>Team</th><th>P</th><th>GD</th><th>Pts</th></tr>{body}</table></div>')


def last_games(data, match):
    names = set(data["HomeTeam"]) | set(data["AwayTeam"])
    for side in ("homeTeam", "awayTeam"):
        team = match_team([n for n in (match[side].get("shortName"), match[side].get("name")) if n], names)
        if not team:
            continue
        games = data[(data["HomeTeam"] == team) | (data["AwayTeam"] == team)].tail(5).iloc[::-1]
        lines = ""
        for m in games.itertuples():
            diff = (m.FTHG - m.FTAG) * (1 if m.HomeTeam == team else -1)
            mark = "W" if diff > 0 else "L" if diff < 0 else "D"
            lines += (f'<p class="row"><span>{esc(m.HomeTeam)} {int(m.FTHG)}-{int(m.FTAG)} '
                      f'{esc(m.AwayTeam)}</span><em class="{mark}">{mark}</em></p>')
        show(f'<div class="card"><h3>{esc(team)}, last 5</h3>{lines}</div>')


# ---------- names, times and crests ----------

def name_of(match, side):
    return match[side].get("shortName") or match[side].get("name") or "To be decided"


def short_of(match, side):
    team = match[side]
    return team.get("tla") or (team.get("shortName") or team.get("name") or "TBD")[:3].upper()


def is_live(match):
    return match["status"] in ("IN_PLAY", "PAUSED")


def kickoff(match):
    return datetime.fromisoformat(match["utcDate"].replace("Z", "+00:00"))


def local_kickoff(match):
    return kickoff(match).astimezone(NEPAL)


def kickoff_text(match):
    if is_live(match):
        return "Live"
    return f"{local_kickoff(match):%a %d %b, %H:%M} Nepal time"


def countdown(match):
    if is_live(match):
        return "LIVE NOW"
    left = kickoff(match) - datetime.now(timezone.utc)
    if left.total_seconds() <= 0:
        return "STARTING"
    if left.days >= 1:
        return f"{left.days} DAY{'S' if left.days > 1 else ''} TO MATCH"
    hours = left.seconds // 3600
    return f"{hours}H TO MATCH" if hours else f"{left.seconds // 60} MIN TO MATCH"


def crest(match, side, size=56):
    """The team's own crest from football-data.org, or its initials if none is given."""
    url = match[side].get("crest")
    if url:
        return (f'<img class="crest" src="{esc(url)}" alt="{esc(name_of(match, side))}" '
                f'style="width:{size}px;height:{size}px">')
    return (f'<div class="crest fallback" style="width:{size}px;height:{size}px;'
            f'line-height:{size}px">{esc(short_of(match, side)[:2])}</div>')


def hero(match):
    live = is_live(match)
    goals = match.get("score", {}).get("fullTime", {})
    local = local_kickoff(match)
    if live and goals.get("home") is not None:
        centre = f"<strong>{goals['home']} : {goals['away']}</strong><small>Live</small>"
    else:
        centre = f"<strong>{local:%H:%M}</strong><small>{local:%a, %d %b} · Nepal time</small>"
    competition = match.get("competition", {}).get("name", "")
    matchday = f"Matchday {match['matchday']}" if match.get("matchday") else ""
    pill_class = "pill live" if live else "pill"
    show(f"""<div class="hero">
    <div class="herotop"><span>{esc(competition)}</span><span>{esc(matchday)}</span></div>
    <span class="{pill_class}">{esc(countdown(match))}</span>
    <div class="herobody">
      <div class="side"><div class="ring">{crest(match, 'homeTeam', 92)}</div>
        <b>{esc(name_of(match, 'homeTeam'))}</b><small>{esc(short_of(match, 'homeTeam'))} (H)</small></div>
      <div class="mid">{centre}</div>
      <div class="side"><div class="ring">{crest(match, 'awayTeam', 92)}</div>
        <b>{esc(name_of(match, 'awayTeam'))}</b><small>{esc(short_of(match, 'awayTeam'))} (A)</small></div>
    </div></div>""")


def upcoming_card(match):
    local = local_kickoff(match)
    stamp = '<span class="pill live">LIVE</span>' if is_live(match) else f"{local:%a %d} · {local:%H:%M}"
    competition = match.get("competition", {}).get("name", "")
    show(f"""<div class="upcard"><div class="upstamp">{stamp}</div>
    <div class="upteams">{crest(match, 'homeTeam', 40)}<span class="vs">VS</span>{crest(match, 'awayTeam', 40)}</div>
    <div class="upnames"><span>{esc(short_of(match, 'homeTeam'))} (H)</span>
    <span>{esc(short_of(match, 'awayTeam'))} (A)</span></div>
    <div class="upleague">{esc(competition)}</div></div>""")


def pick_filter(matches, choice):
    today = datetime.now(NEPAL).date()
    if choice == "Today":
        return [m for m in matches if local_kickoff(m).date() == today or is_live(m)]
    if choice == "Tomorrow":
        return [m for m in matches if local_kickoff(m).date() == today + timedelta(days=1)]
    return matches


CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&display=swap');
.stApp {background:linear-gradient(135deg,#E3E9F5 0%,#A9B7CE 55%,#CBD4E4 100%); background-attachment:fixed;}
header[data-testid="stHeader"] {background:transparent;}
.stApp, .stApp p, .stApp label, .stApp h3, .stApp button, .stApp span {color:#1B2540; font-family:Manrope,sans-serif;}
.block-container {max-width:1400px; padding-top:3rem;}

/* top bar */
.brand {display:flex; align-items:baseline; gap:12px; padding:6px 4px;}
.stApp .brand b {font-size:32px; font-weight:800; color:#4A67E0; letter-spacing:-.5px;}
.stApp .brand span {font-size:14px; color:#4B5775;}

/* glass panels */
.card {background:rgba(255,255,255,.55); backdrop-filter:blur(14px); border-radius:16px;
  padding:16px; margin:8px 0; overflow-x:auto; box-shadow:0 6px 24px rgba(40,55,95,.08);}
.card h3 {margin:0 0 10px; font-size:18px;}

/* featured match */
.hero {position:relative; border-radius:18px; padding:16px 24px 28px; margin-bottom:12px; overflow:hidden;
  background:radial-gradient(circle at 20% 20%,#5E6B8C 0%,#2D3652 60%,#1E2540 100%);}
.stApp .hero, .stApp .hero span, .stApp .hero b, .stApp .hero strong, .stApp .hero small {color:#fff;}
.herotop {display:flex; justify-content:space-between; font-size:13px; opacity:.85;
  border-bottom:1px solid rgba(255,255,255,.2); padding-bottom:10px;}
.pill {display:inline-block; font-size:11px; font-weight:800; padding:2px 10px; border-radius:6px;
  background:#E8EDFB; letter-spacing:.3px;}
.stApp .pill {color:#4A67E0;}
.pill.live {background:#E0444E;} .stApp .pill.live {color:#fff;}
.hero > .pill {position:absolute; left:50%; top:46px; transform:translateX(-50%);}
.herobody {display:grid; grid-template-columns:1fr auto 1fr; align-items:center; text-align:center;
  gap:12px; margin-top:34px;}
.side b {display:block; font-size:24px; font-weight:800; margin-top:10px;}
.side small {opacity:.75;}
.ring {width:116px; height:116px; margin:auto; border-radius:50%; background:rgba(255,255,255,.2);
  display:flex; align-items:center; justify-content:center;
  box-shadow:0 0 0 6px rgba(255,255,255,.08);}
.mid strong {display:block; font-size:44px; font-weight:800; line-height:1.1;}
.mid small {opacity:.8;}
.crest {object-fit:contain; border-radius:50%; background:#fff; padding:6px; box-sizing:border-box;}
.crest.fallback {background:#4A67E0; color:#fff; text-align:center; font-weight:800; padding:0;}
.stApp .crest.fallback {color:#fff;}

/* upcoming list */
.stApp .upttl {font-size:20px; font-weight:800; margin:4px 0 6px;}
.upcard {background:rgba(255,255,255,.4); border-radius:14px; padding:12px; text-align:center;
  margin:6px 0; transition:background .15s;}
.upstamp {font-size:12px; font-weight:600; text-align:left; color:#4B5775;}
.upteams {display:flex; justify-content:center; align-items:center; gap:18px; margin:6px 0;}
.vs {font-size:11px; font-weight:600; color:#6B7794;}
.upnames {display:flex; justify-content:space-around; font-size:13px; font-weight:800;
  border-bottom:1px solid rgba(27,37,64,.12); padding-bottom:6px;}
.upleague {font-size:12px; color:#4B5775; padding-top:6px;}
[class*="st-key-match_"], [class*="st-key-sel_"] {position:relative; gap:0;}
[class*="st-key-match_"] [data-testid="stElementContainer"]:has(button),
[class*="st-key-sel_"] [data-testid="stElementContainer"]:has(button)
  {position:absolute; inset:0; z-index:2; margin:0;}
[class*="st-key-match_"] [data-testid="stButton"], [class*="st-key-sel_"] [data-testid="stButton"],
[class*="st-key-match_"] button, [class*="st-key-sel_"] button {width:100%; height:100%; opacity:0; cursor:pointer;}
[class*="st-key-match_"]:hover .upcard {background:rgba(255,255,255,.7);}
[class*="st-key-sel_"] .upcard {background:#fff; box-shadow:0 4px 16px rgba(74,103,224,.25);}

/* odds and rows */
.rope {display:flex; height:16px; border-radius:8px; overflow:hidden;}
.rope i:nth-child(1), .W {background:#4A67E0;} .rope i:nth-child(2), .D {background:#9AA6C4;}
.rope i:nth-child(3), .L {background:#E0444E;}
.odds {display:flex; justify-content:space-between; text-align:center; gap:8px; margin-top:8px;}
.odds b {display:block; font-size:30px; font-weight:800;}
.row {display:flex; justify-content:space-between; gap:12px; border-bottom:1px solid rgba(27,37,64,.1);}
.row b {text-align:right;} .row em {font-style:normal; border-radius:6px; padding:0 8px; height:24px;}
.stApp .row em.W, .stApp .row em.L {color:#fff;}
table {width:100%; font-size:14px;} td, th {border:0 !important; padding:4px !important;}

/* controls */
.stButton button, .stApp [data-baseweb="select"] > div, .stApp input {background:rgba(255,255,255,.7);
  color:#1B2540; border-color:rgba(27,37,64,.12); border-radius:10px;}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {background:#fff; color:#1B2540;}
.stTabs [aria-selected="true"] {color:#4A67E0;}
.stTabs [data-baseweb="tab-highlight"] {background:#4A67E0;}
@media (max-width:900px) {.side b {font-size:18px;} .mid strong {font-size:32px;} .ring {width:88px; height:88px;}}
</style>"""

st.set_page_config(page_title="Anuman", page_icon="⚽", layout="wide")
show(CSS)
key = os.environ.get("FOOTBALL_DATA_KEY")
if not key:
    st.error("Set FOOTBALL_DATA_KEY first (free key from football-data.org).")
    st.stop()

brand, search_box, league_box = st.columns([1.3, 1, 1], gap="medium", vertical_alignment="bottom")
with brand:
    show('<div class="brand"><b>Anuman</b><span>Read the game. Respect the surprise.</span></div>')
with search_box:
    search = st.text_input("Search a league")
found = [n for n in LEAGUES if search.lower() in n.lower()]
if not found:
    st.info("League not available. Clear the box to see them all.")
    st.stop()
with league_box:
    league = st.selectbox("League", found)
fixture_code, history_code = LEAGUES[league]
try:
    matches = fixtures(fixture_code, key)
except OSError as error:
    st.error(f"Could not get matches: {error}")
    st.stop()

ids = [m["id"] for m in matches]
if ids and st.session_state.get("picked") not in ids:
    st.session_state["picked"] = ids[0]
match = next((m for m in matches if m["id"] == st.session_state.get("picked")), None)

season = None
if history_code:
    try:
        season = season_so_far(history_code)
    except (Exception, SystemExit) as error:
        st.error(f"Could not load the season: {error}")

main, side = st.columns([2.1, 1], gap="large")

with main:
    if not matches:
        st.info("No live or upcoming matches in the next 9 days.")
    if match:
        hero(match)
        analysis_tab, table_tab, form_tab = st.tabs(["Analysis", "Standings", "Last games"])
        with analysis_tab:
            if not history_code:
                st.warning("Fixtures only: this competition has no analysis yet.")
            else:
                if is_live(match):
                    st.warning("This is the pre-match view. It ignores the current score.")
                try:
                    with st.spinner("Analysing..."):
                        analyse(history_code, match)
                except (Exception, SystemExit) as error:
                    st.error(f"Analysis failed: {error}")
        with table_tab:
            if season is not None and len(season):
                standings(season)
            else:
                st.info("No standings for this competition yet.")
        with form_tab:
            if season is not None and len(season):
                last_games(season, match)
            else:
                st.info("No recent games for this competition yet.")

with side:
    show('<div class="upttl">Upcoming matches</div>')
    choice = st.radio("When", ["Today", "Tomorrow", "This week"], index=2,
                      horizontal=True, label_visibility="collapsed")
    shown = pick_filter(matches, choice)
    if not shown:
        st.info(f"No matches for {choice.lower()}. Try another day.")
    with st.container(height=720, border=False):
        for m in shown:
            prefix = "sel" if st.session_state.get("picked") == m["id"] else "match"
            with st.container(key=f"{prefix}_{m['id']}"):
                upcoming_card(m)
                st.button("Open", key=f"open_{m['id']}", on_click=st.session_state.update,
                          kwargs={"picked": m["id"]})
