"""Clickable web page: search a league, pick a match, see the analysis.

Set your free football-data.org key in FOOTBALL_DATA_KEY, then:  streamlit run web.py
"""
import difflib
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
            found = match_team(names, teams)
            if not found:
                st.error(f"No history found for {names[-1]}. It may be newly promoted.")
                return
            sides.append(found)
        home, away = sides
        goals = app.expected(data, home, away, "FTHG", "FTAG", date)
        grid = app.score_grid(*goals)
        stats = app.outcomes(grid)
        learned = app.ml_chances(data, history_code, home, away, date, None)

    final = {k: (stats[k] + learned.get(k, 0)) / 2 for k in "HDA"}
    for column, label, k in zip(st.columns(3), (f"{home} win", "Draw", f"{away} win"), "HDA"):
        column.metric(label, f"{final[k]:.0%}")
    total = np.add.outer(np.arange(11), np.arange(11))
    st.write(f"**Double chance:** {home} or draw {final['H'] + final['D']:.0%}, "
             f"{away} or draw {final['A'] + final['D']:.0%}")
    st.write(f"**Expected goals:** {goals[0]:.1f} - {goals[1]:.1f}")
    for line in (1.5, 2.5, 3.5):
        st.write(f"**Over {line} goals:** {grid[total > line].sum():.0%}")
    st.write(f"**Both teams score:** {grid[1:, 1:].sum():.0%}")
    st.write(f"**Clean sheet:** {home} {grid[:, 0].sum():.0%}, {away} {grid[0, :].sum():.0%}")
    top = np.argsort(grid, axis=None)[::-1][:3]
    st.write("**Likeliest scores:** " + ", ".join(
        f"{i}-{j} ({grid[i, j]:.0%})" for i, j in zip(*np.unravel_index(top, grid.shape))))
    if {"HTHG", "HTAG"} <= set(data.columns):
        share = (data["HTHG"] + data["HTAG"]).sum() / (data["FTHG"] + data["FTAG"]).sum()
        half = app.outcomes(app.score_grid(goals[0] * share, goals[1] * share))
        st.write(f"**Half-time:** {home} {half['H']:.0%}, draw {half['D']:.0%}, {away} {half['A']:.0%}")
    for label, h_col, a_col in (("corners", "HC", "AC"), ("yellow cards", "HY", "AY")):
        if {h_col, a_col} <= set(data.columns):
            h, a = app.expected(data, home, away, h_col, a_col, date)
            st.write(f"**Expected {label}:** {home} {h:.1f}, {away} {a:.1f}")
    st.caption(f"Newest result used: {data['when'].max().date()}. Chances, not certainties.")


st.title("Match predictor")
key = os.environ.get("FOOTBALL_DATA_KEY")
if not key:
    st.error("Set FOOTBALL_DATA_KEY first (free key from football-data.org).")
    st.stop()

search = st.text_input("Search a league")
found = [n for n in LEAGUES if search.lower() in n.lower()]
if not found:
    st.info("League not available. Clear the box to see them all.")
    st.stop()
league = st.selectbox("League", found)
fixture_code, history_code = LEAGUES[league]

try:
    matches = fixtures(fixture_code, key)
except OSError as error:
    st.error(f"Could not get matches: {error}")
    st.stop()
if not matches:
    st.info("No live or upcoming matches in the next 9 days.")

for m in matches:
    kickoff = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
    local = kickoff.astimezone(timezone(timedelta(hours=5, minutes=45)))
    home, away = (m[s].get("name") or "To be decided" for s in ("homeTeam", "awayTeam"))
    live = m["status"] in ("IN_PLAY", "PAUSED")
    when = "🔴 LIVE" if live else f"{local:%a %d %b, %H:%M} Nepal time"
    if st.button(f"{home} vs {away}  |  {when}", key=m["id"], width="stretch"):
        st.session_state["picked"] = m["id"]
    if st.session_state.get("picked") == m["id"]:
        if not history_code:
            st.warning("Fixtures only: this competition has no analysis yet.")
            continue
        if live:
            st.warning("This is the pre-match view. It ignores the current score.")
        try:
            with st.spinner("Analysing..."):
                analyse(history_code, m)
        except (Exception, SystemExit) as error:
            st.error(f"Analysis failed: {error}")
