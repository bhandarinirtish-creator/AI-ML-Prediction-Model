"""Type a league and two teams; get the chances.

    python app.py "premier league" "Arsenal" "Chelsea"
    python app.py laliga "Barcelona" "Real Madrid" --date 2026-12-20

Data: football-data.co.uk, downloaded again when the saved copy is over 12 hours old.
"""
import argparse
import difflib
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import predictor

HERE = Path(__file__).parent
CACHE = HERE / "cache"
URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
LEAGUES = {"premier league": "E0", "championship": "E1", "laliga": "SP1",
           "serie a": "I1", "bundesliga": "D1", "ligue 1": "F1"}
NICKNAMES = {"manchester united": "Man United", "manchester city": "Man City",
             "nottingham forest": "Nott'm Forest", "tottenham hotspur": "Tottenham",
             "atletico madrid": "Ath Madrid", "athletic bilbao": "Ath Bilbao",
             "bayern": "Bayern Munich", "psg": "Paris SG", "inter milan": "Inter",
             "ac milan": "Milan"}


def fetch(code, match_date, seasons=6):
    """The daily errand: download this season and the five before it."""
    CACHE.mkdir(exist_ok=True)
    first = match_date.year if match_date.month >= 7 else match_date.year - 1
    frames = []
    for year in range(first - seasons + 1, first + 1):
        season = f"{year % 100:02d}{(year + 1) % 100:02d}"
        file = CACHE / f"{code}_{season}.csv"
        if not file.exists() or time.time() - file.stat().st_mtime > 12 * 3600:
            try:
                request = urllib.request.Request(URL.format(season=season, code=code),
                                                 headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=30) as reply:
                    file.write_bytes(reply.read())
            except OSError as error:
                print(f"Warning: could not update season {season} ({error})")
        if file.exists():
            frames.append(pd.read_csv(file, encoding="utf-8-sig", encoding_errors="replace",
                                      on_bad_lines="skip"))
    if not frames:
        raise SystemExit("No data. Check your internet connection.")
    data = pd.concat(frames, ignore_index=True).dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG"])
    when = pd.to_datetime(data["Date"], dayfirst=True, format="mixed")
    data = data.assign(when=when)[when < match_date]
    print(f"Newest result in the data: {data['when'].max().date()}")
    return data


def find_team(name, teams):
    lookup = {t.lower(): t for t in teams}
    wanted = NICKNAMES.get(name.lower(), name).lower()
    close = difflib.get_close_matches(wanted, lookup, n=1, cutoff=0.8)
    if not close:
        raise SystemExit(f"Unknown team '{name}'. Choose from: {', '.join(sorted(teams))}")
    return lookup[close[0]]


def expected(data, home, away, home_col, away_col, match_date):
    """Expected count for each side; newer matches count more."""
    d = data.dropna(subset=[home_col, away_col])
    d = d[d["when"] > match_date - pd.Timedelta(days=730)]
    weight = 0.5 ** ((match_date - d["when"]).dt.days / 180)
    base_h = np.average(d[home_col], weights=weight)
    base_a = np.average(d[away_col], weights=weight)

    def strength(mask, column, base):      # 1.0 = league average
        w = weight[mask]
        return ((d.loc[mask, column] * w).sum() + 3 * base) / ((w.sum() + 3) * base)

    at_home, on_road = d["HomeTeam"] == home, d["AwayTeam"] == away
    return (base_h * strength(at_home, home_col, base_h) * strength(on_road, home_col, base_h),
            base_a * strength(on_road, away_col, base_a) * strength(at_home, away_col, base_a))


def score_grid(home_goals, away_goals):
    """Chance of every scoreline from 0-0 to 10-10 (Poisson)."""
    def chances(rate):
        p = [np.exp(-rate)]
        for k in range(1, 11):
            p.append(p[-1] * rate / k)
        return np.array(p)
    grid = np.outer(chances(home_goals), chances(away_goals))
    return grid / grid.sum()


def outcomes(grid):
    return {"H": np.tril(grid, -1).sum(), "D": np.trace(grid), "A": np.triu(grid, 1).sum()}


def ml_chances(data, code, home, away, match_date, ratings):
    """The trained model's opinion, using sports_features.py and predictor.py."""
    fixture = pd.DataFrame([{"Date": match_date.strftime("%d/%m/%Y"),
                             "HomeTeam": home, "AwayTeam": away}])
    matches, features = CACHE / "matches.csv", CACHE / "features.csv"
    pd.concat([data.drop(columns="when"), fixture]).to_csv(matches, index=False)
    command = [sys.executable, str(HERE / "sports_features.py"), str(matches), str(features)]
    subprocess.run(command + ([ratings] if ratings else []), check=True, capture_output=True)

    model_file = CACHE / f"{code}_{pd.Timestamp.today():%Y%m%d}_{match_date:%Y%m%d}{'_r' if ratings else ''}.joblib"
    if not model_file.exists():
        predictor.train(str(features), "result", "date", str(model_file))
    saved = joblib.load(model_file)
    table = pd.read_csv(features)
    row = table[table["result"].isna()].tail(1)
    proba = saved["model"].predict_proba(row[saved["columns"]])[0]
    return dict(zip(saved["model"].classes_, proba))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("league")
    p.add_argument("home")
    p.add_argument("away")
    p.add_argument("--date", default=str(pd.Timestamp.today().date()))
    p.add_argument("--ratings")
    args = p.parse_args()

    code = LEAGUES.get(args.league.lower())
    if not code:
        raise SystemExit(f"Leagues available: {', '.join(LEAGUES)}")
    date = pd.Timestamp(args.date)
    data = fetch(code, date)
    recent = data[data["when"] > date - pd.Timedelta(days=400)]
    teams = set(recent["HomeTeam"]) | set(recent["AwayTeam"])
    home, away = find_team(args.home, teams), find_team(args.away, teams)
    if home == away:
        raise SystemExit("Pick two different teams.")

    goals = expected(data, home, away, "FTHG", "FTAG", date)
    grid = score_grid(*goals)
    stats, learned = outcomes(grid), ml_chances(data, code, home, away, date, args.ratings)
    final = {k: (stats[k] + learned.get(k, 0)) / 2 for k in "HDA"}
    total = np.add.outer(np.arange(11), np.arange(11))

    print(f"\n=== {home} vs {away} ===")
    print(f"{home} win {final['H']:.0%} | Draw {final['D']:.0%} | {away} win {final['A']:.0%}")
    print(f"Double chance: {home} or draw {final['H'] + final['D']:.0%}, "
          f"{away} or draw {final['A'] + final['D']:.0%}")
    print(f"Expected goals: {goals[0]:.1f} - {goals[1]:.1f}")
    for line in (1.5, 2.5, 3.5):
        print(f"Over {line} goals: {grid[total > line].sum():.0%}")
    print(f"Both teams score: {grid[1:, 1:].sum():.0%}")
    print(f"Clean sheet: {home} {grid[:, 0].sum():.0%}, {away} {grid[0, :].sum():.0%}")
    top = np.dstack(np.unravel_index(np.argsort(grid, axis=None)[::-1][:3], grid.shape))[0]
    print("Likeliest scores: " + ", ".join(f"{i}-{j} ({grid[i, j]:.0%})" for i, j in top))

    if {"HTHG", "HTAG"} <= set(data.columns):
        share = (data["HTHG"] + data["HTAG"]).sum() / (data["FTHG"] + data["FTAG"]).sum()
        half = outcomes(score_grid(goals[0] * share, goals[1] * share))
        print(f"Half-time: {home} {half['H']:.0%}, draw {half['D']:.0%}, {away} {half['A']:.0%}")
    for label, h_col, a_col in (("corners", "HC", "AC"), ("yellow cards", "HY", "AY")):
        if {h_col, a_col} <= set(data.columns):
            h, a = expected(data, home, away, h_col, a_col, date)
            print(f"Expected {label}: {home} {h:.1f}, {away} {a:.1f}")
    print("\nThese are chances, not certainties.")


if __name__ == "__main__":
    main()
