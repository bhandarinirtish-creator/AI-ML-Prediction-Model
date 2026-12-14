"""Turns football results into facts known BEFORE each match.

matches.csv:  Date (dd/mm/yyyy), HomeTeam, AwayTeam, FTHG, FTAG
              optional: HST, AST (shots on target)
ratings.csv:  date (yyyy-mm-dd), team, player, rating   (optional file)
Upcoming match: add a row with FTHG and FTAG left empty.
Run:          python sports_features.py matches.csv features.csv [ratings.csv]
One league per file. A new season is assumed to start in July.
"""
import sys
from collections import defaultdict, deque
import pandas as pd

df = pd.read_csv(sys.argv[1])
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
df = df.sort_values("Date")
if "Season" in df.columns:
    df["Season"] = df["Season"].ffill()
has_shots = {"HST", "AST"} <= set(df.columns)

ratings = None
if len(sys.argv) > 3:
    ratings = pd.read_csv(sys.argv[3], parse_dates=["date"])

elo = defaultdict(lambda: 1500.0)                  # team strength rating
form = defaultdict(lambda: deque(maxlen=5))        # last 5: (points, scored, conceded)
venue = defaultdict(lambda: deque(maxlen=10))      # (team, "home"/"away"): won or not
h2h = defaultdict(lambda: deque(maxlen=5))         # pair of teams: (winner, {team: goals})
shots = defaultdict(lambda: deque(maxlen=5))       # (shots on target for, against)
table = {}                                         # season: {team: [points, gd, goals, played]}


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def player_rating(team, date):
    """Average of the best 11 in the latest ratings dated BEFORE the match."""
    if ratings is None:
        return None
    old = ratings[(ratings["team"] == team) & (ratings["date"] < date)]
    if old.empty:
        return None
    latest = old[old["date"] == old["date"].max()]
    return latest["rating"].nlargest(11).mean()


def season_of(m):
    if hasattr(m, "Season"):
        return m.Season
    date = m.Date
    return date.year if date.month >= 7 else date.year - 1


def facts(m):
    """Everything we know before kick-off."""
    h, a = m.HomeTeam, m.AwayTeam
    row = {"date": m.Date.date(), "home": h, "away": a, "elo_diff": elo[h] - elo[a]}
    standings = table.get(season_of(m), {})
    order = sorted(standings, key=lambda t: standings[t][:3], reverse=True)

    for side, team in (("home", h), ("away", a)):
        # recent form
        for i, name in enumerate(("points", "scored", "conceded")):
            row[f"{side}_form_{name}"] = mean(g[i] for g in form[team])
        # table standings and season performance
        points, gd, goals, played = standings.get(team, (0, 0, 0, 0))
        row[f"{side}_position"] = order.index(team) + 1 if team in order else None
        row[f"{side}_points_per_game"] = points / played if played else None
        row[f"{side}_goal_diff_per_game"] = gd / played if played else None
        # home team's record at home, away team's record away
        row[f"{side}_venue_win_pct"] = mean(venue[team, side])
        if has_shots:
            row[f"{side}_shots_for"] = mean(s[0] for s in shots[team])
            row[f"{side}_shots_against"] = mean(s[1] for s in shots[team])

    # head to head, seen from today's home team
    meetings = h2h[frozenset((h, a))]
    row["h2h_games"] = len(meetings)
    row["h2h_home_win_pct"] = mean(winner == h for winner, _ in meetings)
    row["h2h_away_win_pct"] = mean(winner == a for winner, _ in meetings)
    row["h2h_goal_diff"] = mean(g[h] - g[a] for _, g in meetings)

    # player ratings compared with the opponent
    if ratings is not None:
        home_r, away_r = player_rating(h, m.Date), player_rating(a, m.Date)
        row["home_rating"], row["away_rating"] = home_r, away_r
        both = home_r is not None and away_r is not None
        row["rating_diff"] = home_r - away_r if both else None
    return row


def learn(m):
    """Update the notebook AFTER a finished match. Returns H, D or A."""
    h, a, hg, ag = m.HomeTeam, m.AwayTeam, m.FTHG, m.FTAG
    score = 1 if hg > ag else 0 if ag > hg else 0.5
    expected = 1 / (1 + 10 ** ((elo[a] - elo[h] - 60) / 400))  # 60 = home edge
    change = 20 * (score - expected)
    elo[h] += change
    elo[a] -= change

    season = table.setdefault(season_of(m), {})
    for team, side, scored, conceded in ((h, "home", hg, ag), (a, "away", ag, hg)):
        points = 3 if scored > conceded else 1 if scored == conceded else 0
        form[team].append((points, scored, conceded))
        venue[team, side].append(points == 3)
        old = season.get(team, [0, 0, 0, 0])
        season[team] = [old[0] + points, old[1] + scored - conceded, old[2] + scored, old[3] + 1]

    winner = h if hg > ag else a if ag > hg else None
    h2h[frozenset((h, a))].append((winner, {h: hg, a: ag}))
    if has_shots and pd.notna(m.HST) and pd.notna(m.AST):
        shots[h].append((m.HST, m.AST))
        shots[a].append((m.AST, m.HST))
    return "H" if hg > ag else "A" if ag > hg else "D"


rows = []
for _, day in df.groupby("Date"):
    matches = list(day.itertuples())
    day_rows = [facts(m) for m in matches]         # first note facts for the whole day
    for m, row in zip(matches, day_rows):          # only then learn the results
        finished = pd.notna(m.FTHG) and pd.notna(m.FTAG)
        row["result"] = learn(m) if finished else None
    rows += day_rows

pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
print(f"Wrote {len(rows)} rows to {sys.argv[2]}")
