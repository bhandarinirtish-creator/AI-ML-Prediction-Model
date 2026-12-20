"""Clickable web page: search a league, pick a match, see the analysis.

Set your free football-data.org key in FOOTBALL_DATA_KEY, then:  streamlit run web.py
"""
import difflib
import html
import json
import os
import re
import threading
import time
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
# more leagues: results from football-data.co.uk, no extra key needed
MORE = {
    "E2": "League One (England)", "E3": "League Two (England)", "EC": "National League (England)",
    "SC0": "Premiership (Scotland)", "SC1": "Championship (Scotland)", "SC2": "League One (Scotland)",
    "SC3": "League Two (Scotland)", "D2": "2. Bundesliga (Germany)", "I2": "Serie B (Italy)",
    "SP2": "Segunda División (Spain)", "F2": "Ligue 2 (France)", "B1": "Pro League (Belgium)",
    "T1": "Süper Lig (Turkey)", "G1": "Super League (Greece)",
}
EXTRA = {   # one file per country
    "ARG": "Argentina", "AUT": "Austria", "CHN": "China", "DNK": "Denmark", "FIN": "Finland",
    "IRL": "Ireland", "JPN": "Japan", "MEX": "Mexico", "NOR": "Norway", "POL": "Poland",
    "ROU": "Romania", "RUS": "Russia", "SWE": "Sweden", "SWZ": "Switzerland", "USA": "USA (MLS)",
}
LEAGUES.update({name: (None, code) for code, name in MORE.items()})
LEAGUES.update({f"Top league ({name})": (None, f"X_{code}") for code, name in EXTRA.items()})
LEAGUES["Brasileirão (Brazil)"] = ("BSA", "X_BRA")
TODAY = "📅 Today, all leagues"
LEAGUES = {TODAY: ("TODAY", None), **LEAGUES}
HISTORY_OF = {fixture: history for fixture, history in LEAGUES.values() if fixture}
NEPAL = timezone(timedelta(hours=5, minutes=45))
SITE = "https://www.football-data.co.uk/"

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


def download(path, file):
    """Save a copy of a file and refresh it after 12 hours."""
    app.CACHE.mkdir(exist_ok=True)
    target = app.CACHE / file
    if not target.exists() or time.time() - target.stat().st_mtime > 12 * 3600:
        request = urllib.request.Request(SITE + path, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as reply:
            target.write_bytes(reply.read())
    return pd.read_csv(target, encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")


def load(code, date):
    """Past results for any league, all with the same column names."""
    if not code.startswith("X_"):
        return app.fetch(code, date)
    data = download(f"new/{code[2:]}.csv", f"{code}.csv")
    data = data.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG"})
    data = data[["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].dropna()
    when = pd.to_datetime(data["Date"], dayfirst=True, format="mixed")
    data = data.assign(when=when)
    return data[(data["when"] < date) & (data["when"] > date - pd.DateOffset(years=6))]


def listed_fixtures(code):
    """Coming matches for the extra European divisions."""
    table = download("fixtures.csv", "fixtures.csv")
    matches = []
    for n, m in table[table["Div"] == code].iterrows():
        uk = pd.to_datetime(f"{m['Date']} {m['Time']}", dayfirst=True).tz_localize("Europe/London")
        if uk > pd.Timestamp.now(tz="UTC"):
            matches.append({"id": f"{code}-{n}", "utcDate": uk.tz_convert("UTC").isoformat(),
                            "status": "TIMED", "competition": {"code": code, "name": MORE.get(code, code)},
                            "homeTeam": {"name": m["HomeTeam"]},
                            "awayTeam": {"name": m["AwayTeam"]}})
    return matches


@st.cache_data(ttl=60)
def all_fixtures(key):
    """Every match in every league that has one today (Nepal date), in kick-off order."""
    today = datetime.now(NEPAL).date()
    url = (f"https://api.football-data.org/v4/matches"
           f"?dateFrom={today - timedelta(days=1)}&dateTo={today + timedelta(days=1)}")
    request = urllib.request.Request(url, headers={"X-Auth-Token": key})
    with urllib.request.urlopen(request, timeout=30) as reply:
        matches = json.load(reply)["matches"]
    for code in MORE:                      # extra European divisions
        try:
            matches += listed_fixtures(code)
        except Exception:
            pass
    keep = ("SCHEDULED", "TIMED", "IN_PLAY", "PAUSED")
    mine = [m for m in matches if m["status"] in keep and
            datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00")).astimezone(NEPAL).date() == today]
    return sorted(mine, key=lambda m: m["utcDate"])


def analyse(history_code, match):
    date = pd.Timestamp(match["utcDate"][:10])
    with LOCK:
        data = load(history_code, date)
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
        data = load(history_code, today + pd.Timedelta(days=1))
    if "Season" in data.columns and len(data):
        return data[data["Season"] == data.sort_values("when")["Season"].iloc[-1]].sort_values("when")
    year = today.year if today.month >= 7 else today.year - 1
    return data[data["when"] >= pd.Timestamp(year, 7, 1)].sort_values("when")


def standings(data, logos):
    table = {}   # team: [played, goal difference, points]
    for m in data.itertuples():
        for team, scored, conceded in ((m.HomeTeam, m.FTHG, m.FTAG), (m.AwayTeam, m.FTAG, m.FTHG)):
            row = table.setdefault(team, [0, 0, 0])
            row[0] += 1
            row[1] += int(scored - conceded)
            row[2] += 3 if scored > conceded else 1 if scored == conceded else 0
    order = sorted(table.items(), key=lambda t: (t[1][2], t[1][1]), reverse=True)
    body = "".join(f"<tr><td>{n}</td><td>{small_logo(logos, t)}{esc(t)}</td><td>{p}</td><td>{gd:+d}</td><td><b>{pts}</b></td></tr>"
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


@st.cache_data(ttl=300)
def lineup_of(match_id, key):
    """Starting players and formation. Only paid football-data.org plans send these."""
    request = urllib.request.Request(f"https://api.football-data.org/v4/matches/{match_id}",
                                     headers={"X-Auth-Token": key, "X-Unfold-Lineups": "true"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        match = json.load(reply)
    return {side: {"formation": match[side].get("formation"),
                   "start": match[side].get("lineup") or [],
                   "bench": match[side].get("bench") or []} for side in ("homeTeam", "awayTeam")}


def show_lineups(match, key):
    if not isinstance(match["id"], int):
        st.info("Lineups are not available for this competition.")
        return
    try:
        both = lineup_of(match["id"], key)
    except OSError:
        st.info("Could not load lineups.")
        return
    if not both["homeTeam"]["start"] and not both["awayTeam"]["start"]:
        st.info("Lineup not available. It is announced about an hour before kick-off, "
                "and the free plan never includes it.")
        return
    for side in ("homeTeam", "awayTeam"):
        team = both[side]
        players = "".join(f'<p class="row"><span>{esc(p.get("shirtNumber") or "")} {esc(p.get("name", ""))}</span>'
                          f'<b>{esc(p.get("position") or "")}</b></p>' for p in team["start"])
        bench = ", ".join(esc(p.get("name", "")) for p in team["bench"])
        show(f'<div class="card"><h3>{esc(name_of(match, side))} {esc(team["formation"] or "")}</h3>{players}'
             + (f"<p><small>Bench: {bench}</small></p>" if bench else "") + "</div>")


def name_of(match, side):
    return match[side].get("shortName") or match[side].get("name") or "To be decided"


def crest(match, side):
    """Logo link sent by the fixture service; empty if it sent none."""
    link = match[side].get("crest") or ""
    return link if link.startswith("https://") else ""


def badge(match, side):
    link = crest(match, side)
    if link:
        return f'<img class="logo" src="{esc(link)}" alt="">'
    return f'<div class="badge">{esc(name_of(match, side)[:2])}</div>'


def with_logo(match, side):
    """Name with a small logo, for the match buttons."""
    link = crest(match, side)
    return (f"![]({link}) " if link else "") + name_of(match, side)


def team_logos(matches, names):
    """History spelling of each team -> logo link."""
    logos = {}
    for match in matches:
        for side in ("homeTeam", "awayTeam"):
            options = [n for n in (match[side].get("shortName"), match[side].get("name")) if n]
            found = match_team(options, names)
            if found and crest(match, side):
                logos[found] = crest(match, side)
    return logos


def small_logo(logos, team):
    return f'<img class="mini" src="{esc(logos[team])}" alt=""> ' if team in logos else ""


def kickoff_text(match):
    if match["status"] in ("IN_PLAY", "PAUSED"):
        return "🔴 Live"
    if str(match["id"]).startswith("pick"):
        return "Your pick"
    kickoff = datetime.fromisoformat(match["utcDate"].replace("Z", "+00:00"))
    local = kickoff.astimezone(timezone(timedelta(hours=5, minutes=45)))
    return f"{local:%a %d %b, %H:%M} Nepal time"


CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Mukta:wght@400;600;800&family=Teko:wght@600&display=swap');
.stApp, header[data-testid="stHeader"] {background:#EEF3F1;}
.stApp, .stApp p, .stApp label, .stApp h3, .stApp button {color:#14231F; font-family:Mukta,sans-serif;}
.block-container {max-width:1400px; padding-top:3.5rem;}
.brand {background:#0F5C4E; border-radius:18px; padding:14px 24px; border-bottom:6px solid #F2A900;}
.stApp .brand b {font:600 44px Teko,sans-serif; color:#F2A900; margin-right:16px;}
.stApp .brand span {color:#fff; font-size:18px;}
.card {background:#fff; border-radius:16px; padding:16px; margin:8px 0; overflow-x:auto;}
.score {display:grid; grid-template-columns:1fr auto 1fr; align-items:center; text-align:center; gap:8px;}
.badge {width:72px; height:72px; margin:auto; border-radius:50%; border:6px solid #EEF3F1;
  background:#0F5C4E; font:600 32px/64px Teko,sans-serif;}
.stApp .badge {color:#fff;} .score div:last-child .badge {background:#C8385A;}
.logo {width:84px; height:84px; object-fit:contain; display:block; margin:auto;}
.mini {width:18px; height:18px; object-fit:contain; vertical-align:middle;}
.score strong {font:600 64px Teko,sans-serif;}
.rope {display:flex; height:18px; border-radius:9px; overflow:hidden;}
.rope i:nth-child(1), .W {background:#0F5C4E;} .rope i:nth-child(2), .D {background:#F2A900;}
.rope i:nth-child(3), .L {background:#C8385A;}
.odds {display:flex; justify-content:space-between; text-align:center; gap:8px;}
.odds b {display:block; font:600 36px Teko,sans-serif;}
.row {display:flex; justify-content:space-between; gap:12px; border-bottom:1px solid #EEF3F1;}
.row b {text-align:right;} .row em {font-style:normal; border-radius:6px; padding:0 8px; height:24px;}
.stApp .row em.W, .stApp .row em.L {color:#fff;}
table {width:100%; font-size:14px;} td, th {border:0 !important; padding:4px !important;}
.stButton button, .stApp [data-baseweb="select"] > div, .stApp input {background:#fff; color:#14231F;
  border-color:#D5E0DC;}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {background:#fff; color:#14231F;}
.stButton button[kind="primary"] {background:#0F5C4E; border-color:#F2A900;}
.stApp .stButton button[kind="primary"] p {color:#fff;}
</style>"""

st.set_page_config(page_title="Anuman", page_icon="⚽", layout="wide")
show(CSS)
show('<div class="brand"><b>Anuman</b><span>Read the game. Respect the surprise.</span></div>')
key = os.environ.get("FOOTBALL_DATA_KEY")
if not key:
    st.error("Set FOOTBALL_DATA_KEY first (free key from football-data.org).")
    st.stop()

left, middle, right = st.columns([1.1, 2, 1.1], gap="medium")
with left:
    search = st.text_input("Search a league")
    found = [n for n in LEAGUES if search.lower() in n.lower()]
    if not found:
        st.info("League not available. Clear the box to see them all.")
        st.stop()
    league = st.selectbox("League", found)
    fixture_code, history_code = LEAGUES[league]
    try:
        if fixture_code == "TODAY":
            matches = all_fixtures(key)
        elif fixture_code:
            matches = fixtures(fixture_code, key)
        else:
            matches = [] if history_code.startswith("X_") else listed_fixtures(history_code)
            names = load(history_code, pd.Timestamp.today() + pd.Timedelta(days=1))
            names = names[names["when"] > pd.Timestamp.today() - pd.Timedelta(days=400)]
            teams = sorted(set(names["HomeTeam"]) | set(names["AwayTeam"]))
            first = st.selectbox("Home team", teams)
            second = st.selectbox("Away team", [t for t in teams if t != first])
            picked = {"id": f"pick-{history_code}-{first}-{second}", "status": "TIMED",
                      "utcDate": datetime.now(timezone.utc).isoformat(),
                      "homeTeam": {"name": first}, "awayTeam": {"name": second}}
            if st.button("Analyse these teams", width="stretch"):
                st.session_state["picked"] = picked["id"]
            matches = [picked] + matches
    except (Exception, SystemExit) as error:
        st.error(f"Could not get matches: {error}")
        st.stop()
    if not matches:
        st.info("No matches found for this choice.")
    ids = [m["id"] for m in matches]
    if ids and st.session_state.get("picked") not in ids:
        st.session_state["picked"] = ids[0]
    with st.container(height=640):
        for m in matches:
            st.button(f"{with_logo(m, 'homeTeam')} vs {with_logo(m, 'awayTeam')}  \n{kickoff_text(m)}"
                      + (f" · {m['competition']['name']}" if league == TODAY and m.get("competition") else ""),
                      key=m["id"], width="stretch",
                      type="primary" if st.session_state["picked"] == m["id"] else "secondary",
                      on_click=st.session_state.update, kwargs={"picked": m["id"]})

match = next((m for m in matches if m["id"] == st.session_state.get("picked")), None)
if league == TODAY and match:
    code = match.get("competition", {}).get("code")
    history_code = HISTORY_OF.get(code) or (code if code in MORE else None)
season = None
if history_code:
    try:
        season = season_so_far(history_code)
    except (Exception, SystemExit) as error:
        right.error(f"Could not load the season: {error}")

with middle:
    if match:
        home, away = name_of(match, "homeTeam"), name_of(match, "awayTeam")
        live = match["status"] in ("IN_PLAY", "PAUSED")
        goals = match.get("score", {}).get("fullTime", {})
        centre = f"{goals.get('home')} : {goals.get('away')}" if live and goals.get("home") is not None else "vs"
        show(f"""<div class="card"><div class="score">
        <div>{badge(match, "homeTeam")}<b>{esc(home)}</b></div>
        <div><strong>{centre}</strong><br>{kickoff_text(match)}</div>
        <div>{badge(match, "awayTeam")}<b>{esc(away)}</b></div></div></div>""")
        if not history_code:
            st.warning("Fixtures only: this competition has no analysis yet.")
        else:
            if live:
                st.warning("This is the pre-match view. It ignores the current score.")
            try:
                with st.spinner("Analysing..."):
                    analyse(history_code, match)
            except (Exception, SystemExit) as error:
                st.error(f"Analysis failed: {error}")

with right:
    table_tab, form_tab, lineup_tab = st.tabs(["Standings", "Last games", "Lineups"])
    with lineup_tab:
        if match:
            show_lineups(match, key)
    if season is not None and len(season):
        with table_tab:
            logos = team_logos(matches, set(season["HomeTeam"]) | set(season["AwayTeam"]))
            standings(season, logos)
        with form_tab:
            if match:
                last_games(season, match)
