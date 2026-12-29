#!/usr/bin/env python3
"""
Simple football predictor: each team's recent matches -> home/draw/away probabilities,
plus expected goals, shots, shots on target, corners and fouls for both teams.

  python form_predictor.py backtest                      how good is the model? (compared with bookmaker odds)
  python form_predictor.py review --date 2026-12-11      compare what the model said with what really happened
  python form_predictor.py predict "Arsenal" "Chelsea"   one match in detail (home team first)
  python form_predictor.py fixtures fixtures.txt         many matches from a text file, one per line
  python form_predictor.py fixtures --auto               upcoming matches from football-data.co.uk's fixtures files: the
                                                         22 main AND the 16 extra leagues, with the bookmakers' own
                                                         probabilities next to the model's. Sources can be combined, e.g.
                                                         fixtures --auto --custom my_matches.txt
  python form_predictor.py leagues                       list the leagues you can use

More leagues, from other sources (Africa and anywhere else):
  - Put any results file in the custom_leagues folder as CODE.csv (for example TZA.csv). Needed columns, in any order and
    with flexible names: Date, Home, Away, HG, AG (home / away goals). Optional: odds and match stats in football-data
    style names (HS, AS, HST, AST, HC, AC, HF, AF). Then use CODE like any other league (--league TZA, or "TZA: A vs B").
  - Or download one with API-Football (free key, 1,000+ leagues): get a key at api-football.com, then
      python form_predictor.py find --country Tanzania --key YOURKEY          shows the league ids
      python form_predictor.py fetch --code TZA --league-id <id> --key YOURKEY   saves results + upcoming matches
      python form_predictor.py fixtures --custom --date 2026-12-14            predicts the saved upcoming matches
    (the key can also be set once in the API_FOOTBALL_KEY environment variable)

fixtures.txt looks like this (home team first, "#" starts a comment, a league code in front is optional):
  Arsenal vs Chelsea
  Man United v Tottenham
  SP1: Barcelona vs Real Madrid
  D1: Bayern Munich - Dortmund
  BRA: Home Team vs Away Team      (the 16 extra leagues work too: see the leagues command)

Options:
  --extra-source-tz Europe/London   time zone of the times in the extra-leagues fixtures file (default: same as --source-tz)
  --tz Africa/Dar_es_Salaam   time zone for kickoff times (default: East Africa Time, Tanzania). The fixtures file's own
                       times are taken as UK time (--source-tz). With --date, the date is also in --tz.
  --league E0          league used when a line has no code (see the leagues command)
  --model rating       which goal model predict / fixtures / review use: rating (opponent-adjusted team
                       ratings, the best in testing), decay (longer memory, recent matches count more)
                       or form (last N matches). The backtest and review tables score all of them.
  --stat-model rating  how shots / corners / fouls are forecast: rating (opponent-adjusted, slightly better
                       in testing) or form (last N matches). The tables score both.
  --n 10               how many previous matches the 'form' model uses per team
  --shrink 10          how strongly recent goal form is blended with the league average
                       (0 = pure last-N form, higher = trust it less)
  --shots-weight 0     share of a team's goal form that comes from shots instead of goals
                       (0 = goals only, the best in testing; 1 = shots only)
  --stat-shrink 5      the same blending for the shots / corners / fouls forecasts
  review only:
  --date 2026-12-11    review the matches played on this day ("today" works too)
  --from 2026-12-05 --to 2026-12-11   or review a range of days (default: the latest 7 days in the data)
  --leagues E0,SP1     leagues to review (default: the leagues you have loaded before)
  fixtures only:
  --auto               use the fixtures file from football-data.co.uk instead of your own file
  --date 2026-12-13    with --auto: only matches on this date ("today" works too)
  --leagues E0,SP1     with --auto: only these leagues
  --csv predictions.csv  also save the predictions to a CSV file
  --brief              print only the lists (matches grouped by confidence, and by chance of over 1.5 goals)
  --line 1.5           goals line for the "over" list: 1.5 = two or more goals (0.5, 2.5, 3.5 work too)
  --corner-line 6      corners line for the corners list: 6 = seven or more corners (9.5, 5.5 ... work too)
  --corner-scope match whether the corners line is for the whole match (match) or for each team (team)
  --shots-line 20      shots line for the shots list: 20 = twenty-one or more shots (24.5, 12.5 ... work too)
  --shots-scope match  whether the shots line is for the whole match (match) or for each team (team)
  --picks 6            "best picks of the day" at the end of the fixtures output: the most likely events, one per match,
                       mixed types (0 = none). --pick-min 0.75 / --pick-max 0.97 set the chance range they must be in
  --also "fouls:24.5"  one more list for any stat: shots, shots on target, corners or fouls, as STAT:LINE or
                       STAT:LINE:SCOPE (e.g. "shots on target:8.5:team"); can be repeated
  --min-chance 0.5     only list matches / teams the model gives at least this chance for the stat lists

Data: free CSV files from football-data.co.uk. They are downloaded once and cached
in ./football_data_cache (the current season is refreshed on every run).
Needs:  pip install pandas numpy
"""
import argparse
import datetime
import difflib
import io
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ settings
SEASONS = ["2324", "2425", "2526", "2627"]  # "2526" = 2025/26; the last is "current" (update each August)
EVAL_SEASONS = {"2526", "2627"}             # the backtest scores the model on these seasons
N_MATCHES = 10                              # previous matches used per team by the 'form' model
MIN_MATCHES = 5                             # skip a game if a team has fewer previous matches
SHRINK = 10                                 # blends noisy goal form with the league average (0 = pure last-N form)
SHOTS_WEIGHT = 0.0                          # 0 = judge goal form by goals only (tested best), 1 = by shots only
STAT_SHRINK = 5                             # same blending for the shots / corners / fouls forecasts
DECAY_WINDOW = 30                           # 'decay' model: matches remembered per team ...
DECAY_HALF_LIFE = 10                        # ... and a match this many games ago counts half as much
RATING_RATE = 0.03                          # 'rating' model: how far a team's rating moves after each match
STAT_RATING_RATE = 0.04                     # the same for the shots / corners / fouls ratings (relative errors)
# favourite's probability bands for the confidence check / confidence list: (from, up to, name)
CONFIDENCE_BANDS = ((0.0, 0.40, "under 40%"), (0.40, 0.50, "40-50%"), (0.50, 0.60, "50-60%"),
                    (0.60, 0.70, "60-70%"), (0.70, 0.80, "70-80%"), (0.80, 1.01, "80% or more"))
GOALS_LINE = 1.5                            # the "over" list: 1.5 means two or more goals in the match
CORNER_LINE = 6                             # the corners list: 6 means seven or more corners
SHOTS_LINE = 20                             # the shots list: 20 means twenty-one or more shots
MODELS = ("form", "decay", "rating")
STAT_MODELS = ("form", "rating")
MAX_GOALS = 10                              # goals per team considered when building probabilities
DISPLAY_TZ = "Africa/Dar_es_Salaam"         # kickoff times are shown in East Africa Time (Tanzania)
SOURCE_TZ = "Europe/London"                 # football-data's fixtures file gives UK time (its times match UK TV schedules)
EXTRA_SOURCE_TZ = None                      # time zone of the extra-leagues fixtures file (None = same as SOURCE_TZ)
CACHE_DIR = Path("football_data_cache")
CUSTOM_DIR = Path("custom_leagues")         # your own leagues: CODE.csv (results) and CODE_fixtures.csv (upcoming)
API_BASE = os.environ.get("API_FOOTBALL_BASE", "https://v3.football.api-sports.io")  # (the variable is only for testing)
URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
FIXTURES_URLS = ["https://www.football-data.co.uk/fixtures.csv", "https://football-data.co.uk/fixtures.csv"]
EXTRA_FIXTURES_URLS = ["https://www.football-data.co.uk/new_league_fixtures.csv",
                       "https://football-data.co.uk/new_league_fixtures.csv"]
COUNTRY_SYNONYMS = {"united states": "USA", "united states of america": "USA", "us": "USA", "swiss": "SWZ"}
EXTRA_URL = "https://www.football-data.co.uk/new/{code}.csv"
EXTRA_PAGE_URL = "https://www.football-data.co.uk/{page}.php"
EXTRA_LATEST_URL = "https://www.football-data.co.uk/new/Latest_Results.csv"
EXTRA_HISTORY_DAYS = 1500                   # the extra-league files go back to about 2012: use the last four years
SHOT_COLS = ["HS", "AS", "HST", "AST", "HC", "AC"]  # shots, shots on target, corners (home / away)
STATS = [  # (label, home column, away column): forecast for each team in every match
    ("Shots", "HS", "AS"),
    ("Shots on target", "HST", "AST"),
    ("Corners", "HC", "AC"),
    ("Fouls", "HF", "AF"),
]
# other spellings of the fixtures file headers that are understood
COLUMN_ALIASES = {
    "Div": {"div", "league", "division", "competition"},
    "Date": {"date", "matchdate", "match date"},
    "Time": {"time", "kickoff", "kick off", "ko"},
    "HomeTeam": {"hometeam", "home team", "home", "team1", "team 1"},
    "AwayTeam": {"awayteam", "away team", "away", "team2", "team 2"},
}

# The 22 divisions (11 countries) in football-data.co.uk's main file format.
# How much shots / corners / fouls data exists varies by league: missing stats are skipped.
MAIN_LEAGUES = {
    "E0": "England - Premier League", "E1": "England - Championship",
    "E2": "England - League One", "E3": "England - League Two", "EC": "England - National League",
    "SC0": "Scotland - Premiership", "SC1": "Scotland - Championship",
    "SC2": "Scotland - League One", "SC3": "Scotland - League Two",
    "D1": "Germany - Bundesliga", "D2": "Germany - 2. Bundesliga",
    "I1": "Italy - Serie A", "I2": "Italy - Serie B",
    "SP1": "Spain - La Liga", "SP2": "Spain - La Liga 2",
    "F1": "France - Ligue 1", "F2": "France - Ligue 2",
    "N1": "Netherlands - Eredivisie",
    "B1": "Belgium - Pro League",
    "P1": "Portugal - Primeira Liga",
    "T1": "Turkey - Super Lig",
    "G1": "Greece - Super League",
}

# The 16 extra countries: one file per country in a different layout (results and odds only, no match stats).
# code -> (country as written in the files, page name on the site, description)
EXTRA_COUNTRIES = {
    "ARG": ("Argentina", "argentina", "Argentina - Primera Division"),
    "AUT": ("Austria", "austria", "Austria - Bundesliga"),
    "BRA": ("Brazil", "brazil", "Brazil - Serie A"),
    "CHN": ("China", "china", "China - Super League"),
    "DNK": ("Denmark", "denmark", "Denmark - Superliga"),
    "FIN": ("Finland", "finland", "Finland - Veikkausliiga"),
    "IRL": ("Ireland", "ireland", "Ireland - Premier Division"),
    "JPN": ("Japan", "japan", "Japan - J1 League"),
    "MEX": ("Mexico", "mexico", "Mexico - Liga MX"),
    "NOR": ("Norway", "norway", "Norway - Eliteserien"),
    "POL": ("Poland", "poland", "Poland - Ekstraklasa"),
    "ROU": ("Romania", "romania", "Romania - Liga I"),
    "RUS": ("Russia", "russia", "Russia - Premier League"),
    "SWE": ("Sweden", "sweden", "Sweden - Allsvenskan"),
    "SWZ": ("Switzerland", "switzerland", "Switzerland - Super League"),
    "USA": ("USA", "usa", "USA - MLS"),
}
EXTRA_LEAGUES = {code: v[2] for code, v in EXTRA_COUNTRIES.items()}
LEAGUES = {**MAIN_LEAGUES, **EXTRA_LEAGUES}
CUSTOM_LEAGUES = {}   # filled from the custom_leagues folder (see refresh_custom_leagues)

# Bookmaker odds used as the benchmark, best first (closing odds, then pre-match odds)
ODDS_SETS = [
    ("PSCH", "PSCD", "PSCA"),        # Pinnacle closing
    ("AvgCH", "AvgCD", "AvgCA"),     # market-average closing
    ("B365CH", "B365CD", "B365CA"),  # Bet365 closing
    ("PSH", "PSD", "PSA"),           # Pinnacle pre-match
    ("PH", "PD", "PA"),              # Pinnacle (extra-league files)
    ("AvgH", "AvgD", "AvgA"),        # market average
    ("B365H", "B365D", "B365A"),     # Bet365 pre-match
]
# ---------------------------------------------------------------------------


class DataError(Exception):
    """Something is wrong with the data or the input (message is shown to the user)."""


# ------------------------------------------------------------------ data
def decode_bytes(raw):
    """Text of a downloaded file: UTF-8 (a hidden byte-order mark is dropped) or, failing that, Latin-1."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def read_text_file(path):
    """Text of a file you wrote yourself. Also copes with UTF-16 (what PowerShell's > creates)."""
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return decode_bytes(raw)


def parse_dates(s):
    try:
        return pd.to_datetime(s, dayfirst=True, errors="coerce", format="mixed")
    except (TypeError, ValueError):  # older pandas versions
        return pd.to_datetime(s, dayfirst=True, errors="coerce")


def read_csv_file(raw):
    df = pd.read_csv(io.StringIO(decode_bytes(raw)), on_bad_lines="skip")
    need = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    if any(c not in df.columns for c in need):
        raise ValueError("unexpected file format")
    df["Date"] = parse_dates(df["Date"])
    df = df.dropna(subset=need).copy()
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    return df


def load_season(league, season):
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{league}_{season}.csv"
    if season == SEASONS[-1] or not path.exists():  # current season changes weekly
        try:
            req = urllib.request.Request(
                URL.format(season=season, league=league),
                headers={"User-Agent": "Mozilla/5.0"},
            )
            raw = urllib.request.urlopen(req, timeout=30).read()
            df = read_csv_file(raw)
            path.write_bytes(raw)
            df["Season"] = season
            return df
        except Exception as e:
            print(f"  {season}: download failed ({e})")
    if path.exists():
        try:
            df = read_csv_file(path.read_bytes())
            df["Season"] = season
            return df
        except Exception as e:
            print(f"  {season}: cached file unreadable ({e})")
    return None


def add_market_probs(df):
    """Adds mH/mD/mA: the bookmakers' probabilities with their margin removed."""
    probs = np.full((len(df), 3), np.nan)
    raw = np.full((len(df), 3), np.nan)
    source = np.full(len(df), "", dtype=object)
    for cols in ODDS_SETS:
        if not all(c in df.columns for c in cols):
            continue
        odds = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / odds
            p = inv / inv.sum(axis=1, keepdims=True)
        ok = np.isnan(probs[:, 0]) & np.isfinite(p).all(axis=1)
        probs[ok] = p[ok]
        raw[ok] = odds[ok]
        source[ok] = cols[0]
    extra = pd.DataFrame(
        {"mH": probs[:, 0], "mD": probs[:, 1], "mA": probs[:, 2],
         "oH": raw[:, 0], "oD": raw[:, 1], "oA": raw[:, 2], "MarketSource": source},
        index=df.index,
    )
    return pd.concat([df, extra], axis=1)


def http_get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def parse_extra_dates(s):
    """Dates in the extra-league files: day first (13/12/2026) or year first (2026-12-13, 26-12-13)."""
    text = s.astype(str).str.strip()
    sample = text[text.str.len() > 0].head(200)
    if len(sample):
        if sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.8:
            return pd.to_datetime(text.str[:10], format="%Y-%m-%d", errors="coerce")
        if sample.str.match(r"^\d{2}-\d{2}-\d{2}$").mean() > 0.8:
            return pd.to_datetime(text, format="%y-%m-%d", errors="coerce")
    return parse_dates(s)


def read_extra_csv(raw, country):
    """One country's matches from an extra-league file (or from the combined latest-results file)."""
    df = pd.read_csv(io.StringIO(decode_bytes(raw)), on_bad_lines="skip")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    df = df.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG"})
    need = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    if any(c not in df.columns for c in need):
        raise ValueError(f"unexpected file format (columns: {list(df.columns)[:8]})")
    if "Country" in df.columns:
        df = df[df["Country"].astype(str).str.strip().str.lower() == country.lower()]
    if df.empty:
        raise ValueError(f"no {country} matches in the file")
    df = df.copy()
    df["Date"] = parse_extra_dates(df["Date"])
    for col in ("FTHG", "FTAG"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=need).copy()
    if df.empty:
        raise ValueError("no finished matches in the file")
    if df["Date"].max() > pd.Timestamp.now() + pd.Timedelta(days=400):
        raise ValueError("the dates look wrong")
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    if "League" in df.columns and df["League"].nunique() > 1:  # a country file can hold two leagues: keep the main one
        df = df[df["League"] == df["League"].value_counts().idxmax()].copy()
    df = df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=EXTRA_HISTORY_DAYS)].copy()
    if "Season" not in df.columns:
        df["Season"] = df["Date"].dt.year
    df["Season"] = df["Season"].astype(str).str.strip()
    return df


def load_extra(league):
    """Matches of one of the 16 extra leagues. Tries the country's own file, then the link on the country's page,
    then the combined latest-results file, then the copy saved earlier."""
    country, page, _ = EXTRA_COUNTRIES[league]
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{league}_extra.csv"
    errors = []

    def attempt(url):
        raw = http_get(url)
        df = read_extra_csv(raw, country)
        path.write_bytes(raw)
        return df

    direct = EXTRA_URL.format(code=league)
    try:
        return attempt(direct)
    except Exception as e:
        errors.append(f"{direct}: {e}")
    page_url = EXTRA_PAGE_URL.format(page=page)
    links = []
    try:
        html = decode_bytes(http_get(page_url))
        links = [urllib.parse.urljoin(page_url, h) for h in re.findall(r'href\s*=\s*["\']?([^"\'\s>]+\.csv)', html, re.I)]
    except Exception as e:
        errors.append(f"{page_url}: {e}")
    for url in dict.fromkeys(links + [EXTRA_LATEST_URL]):
        if url == direct:
            continue
        try:
            return attempt(url)
        except Exception as e:
            errors.append(f"{url}: {e}")
    if path.exists():
        try:
            df = read_extra_csv(path.read_bytes(), country)
            print("  could not download a usable file - using the copy saved earlier")
            return df
        except Exception as e:
            errors.append(f"saved copy: {e}")
    raise DataError(f"Couldn't load {league} ({country}):\n  " + "\n  ".join(errors))


def compute_eval_start(df):
    """The date from which backtest / track record score the model (earlier matches are only for learning)."""
    seasons = df.loc[df["Season"].isin(EVAL_SEASONS), "Date"]
    return seasons.min() if len(seasons) else df["Date"].max() - pd.Timedelta(days=540)


def eval_start_of(df):
    start = df.attrs.get("eval_start")
    return start if start is not None else compute_eval_start(df)


# ---- your own leagues: any results file, from any source
CUSTOM_ALIASES = {
    "Date": {"date", "datetime", "kickoff", "matchdate", "dateutc", "gamedate"},
    "HomeTeam": {"hometeam", "home", "hometeamname", "team1", "homeclub"},
    "AwayTeam": {"awayteam", "away", "awayteamname", "team2", "awayclub"},
    "FTHG": {"fthg", "hg", "homegoals", "goalshome", "homescore", "hgoals", "scorehome", "homefulltimegoals"},
    "FTAG": {"ftag", "ag", "awaygoals", "goalsaway", "awayscore", "agoals", "scoreaway", "awayfulltimegoals"},
}
OPTIONAL_STATS = {"HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF"}


def refresh_custom_leagues():
    """Re-read the custom_leagues folder: every CODE.csv in it becomes a league you can use."""
    found = {}
    if CUSTOM_DIR.exists():
        for path in sorted(CUSTOM_DIR.glob("*.csv")):
            if path.stem.lower().endswith("_fixtures") or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{1,5}", path.stem):
                continue
            code = path.stem.upper()
            if code in MAIN_LEAGUES or code in EXTRA_COUNTRIES:
                continue  # the built-in codes win
            name = "your own data"
            try:
                head = pd.read_csv(path, nrows=1, sep=None, engine="python")
                head.columns = [str(c).strip().lower() for c in head.columns]
                if "league" in head.columns and str(head["league"].iloc[0]).strip() not in ("", "nan"):
                    name = str(head["league"].iloc[0]).strip()
            except Exception:
                pass
            found[code] = name
    CUSTOM_LEAGUES.clear()
    CUSTOM_LEAGUES.update(found)
    LEAGUES.clear()
    LEAGUES.update(MAIN_LEAGUES)
    LEAGUES.update(EXTRA_LEAGUES)
    LEAGUES.update(CUSTOM_LEAGUES)
    return CUSTOM_LEAGUES


def read_custom_csv(text):
    """Your own results file: Date, Home, Away and home / away goals, with flexible column names."""
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python", on_bad_lines="skip")
    except Exception:
        df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    rename, used = {}, set()
    for col in df.columns:
        key = re.sub(r"[^a-z0-9]", "", str(col).lower())
        for standard, spellings in CUSTOM_ALIASES.items():
            if key in spellings and standard not in used:
                rename[col] = standard
                used.add(standard)
                break
        else:
            if str(col).strip().upper() in OPTIONAL_STATS:
                rename[col] = str(col).strip().upper()
    df = df.rename(columns=rename)
    missing = [c for c in ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG") if c not in df.columns]
    if missing:
        nice = {"HomeTeam": "Home", "AwayTeam": "Away", "FTHG": "HG (home goals)", "FTAG": "AG (away goals)"}
        raise ValueError(f"missing column(s): {', '.join(nice.get(c, c) for c in missing)} "
                         f"(columns found: {[str(c) for c in df.columns][:10]}). Needed: Date, Home, Away, HG, AG")
    df["Date"] = parse_extra_dates(df["Date"])
    for col in ("FTHG", "FTAG"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    if df.empty:
        raise ValueError("no finished matches found (each row needs a date, both teams and both scores)")
    if df["Date"].max() > pd.Timestamp.now() + pd.Timedelta(days=400):
        raise ValueError("the dates look wrong (some are far in the future); use day/month/year or year-month-day")
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip()
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip()
    df = df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=EXTRA_HISTORY_DAYS)].copy()
    if "Season" not in df.columns:
        df["Season"] = df["Date"].dt.year
    df["Season"] = df["Season"].astype(str).str.strip()
    return df


def load_custom(league):
    matches = [p for p in CUSTOM_DIR.glob("*.csv") if p.stem.upper() == league and not p.stem.lower().endswith("_fixtures")]
    if not matches:
        raise DataError(f"No file for {league} in the {CUSTOM_DIR} folder.")
    try:
        return read_custom_csv(read_text_file(matches[0]))
    except ValueError as e:
        raise DataError(f"{matches[0].name}: {e}")


def load_custom_fixtures(date=None, leagues=None):
    """Upcoming matches saved by the fetch command (custom_leagues/CODE_fixtures.csv)."""
    out, seen_dates, files = [], [], 0
    paths = sorted(CUSTOM_DIR.glob("*_fixtures.csv")) if CUSTOM_DIR.exists() else []
    for path in paths:
        code = path.stem[: -len("_fixtures")].upper()
        if code not in CUSTOM_LEAGUES or (leagues and code not in leagues):
            continue
        try:
            fx = pd.read_csv(path)
            fx["Date"] = parse_extra_dates(fx["Date"])
            fx = fx.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
        except Exception:
            continue
        if "Time" not in fx.columns:
            fx["Time"] = ""
        src = str(fx["TimeZone"].iloc[0]).strip() if "TimeZone" in fx.columns and len(fx) else "UTC"
        if src.lower() in ("", "nan", "none"):
            src = "UTC"
        fx = fx.copy()
        fx["LocalKick"] = to_local(fx["Date"], fx["Time"], src, DISPLAY_TZ)
        fx["LocalDate"] = fx["LocalKick"].dt.normalize().fillna(fx["Date"])
        files += 1
        seen_dates += list(fx["LocalDate"])
        if date:
            fx = fx[fx["LocalDate"].dt.date == date]
        for r in fx.sort_values(["LocalDate", "LocalKick"], kind="stable").to_dict("records"):
            when, iso = kickoff_texts(r["LocalKick"], r["LocalDate"])
            out.append((code, str(r["HomeTeam"]).strip(), str(r["AwayTeam"]).strip(), when, None, iso))
    if not out:
        if not files:
            raise DataError("No saved schedules of your own leagues. Download one with the fetch command "
                            "(upcoming matches are saved together with the results), or type the matches in a fixtures file.")
        span = f"{min(seen_dates):%Y-%m-%d} to {max(seen_dates):%Y-%m-%d}" if seen_dates else "no dates"
        raise DataError(f"No saved matches{f' on {date}' if date else ''} for your own leagues (the saved schedules "
                        f"cover {span}). Run the fetch command again to refresh them.")
    return out


# ---- API-Football (free key, 1,000+ leagues): find a league and save its results
def api_get(path, params, key):
    url = API_BASE + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"x-apisports-key": key, "Accept": "application/json",
                                               "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = resp.read()
            remaining = resp.headers.get("x-ratelimit-requests-remaining")
    except urllib.error.HTTPError as e:
        raise DataError(f"The API answered HTTP {e.code} ({e.reason}). Check your key and plan.")
    except urllib.error.URLError as e:
        raise DataError(f"Couldn't reach the API: {e.reason}")
    try:
        data = json.loads(body.decode("utf-8"))
    except ValueError:
        raise DataError("The API did not return the expected data.")
    errors = data.get("errors") if isinstance(data, dict) else None
    if errors:
        msg = "; ".join(f"{k}: {v}" for k, v in errors.items()) if isinstance(errors, dict) else "; ".join(map(str, errors))
        raise DataError(f"The API reported: {msg}")
    return data, remaining


def need_key(key):
    key = key or os.environ.get("API_FOOTBALL_KEY")
    if not key:
        raise DataError("No API key. Get a free key at https://www.api-football.com (Account -> My Access), then add "
                        "--key YOURKEY or set the API_FOOTBALL_KEY environment variable.")
    return key.strip()


def cmd_find(key, country, search, cups):
    key = need_key(key)
    params = {}
    if country:
        params["country"] = country
    if search:
        params["search"] = search
    if not params:
        raise DataError("Give --country (for example Tanzania) or --search (part of a league name).")
    data, remaining = api_get("/leagues", params, key)
    rows = []
    for item in data.get("response", []) or []:
        lg, ct = item.get("league") or {}, item.get("country") or {}
        kind = str(lg.get("type") or "").title()
        if kind != "League" and not cups:
            continue
        years = sorted(x.get("year") for x in item.get("seasons", []) or [] if x.get("year"))
        current = [x.get("year") for x in item.get("seasons", []) or [] if x.get("current")]
        span = f"{years[0]}-{years[-1]}" if years else "?"
        label = f"{ct.get('name') or ''} - {lg.get('name') or ''}".strip(" -")
        rows.append((lg.get("id"), kind or "?", label, span + (f" (current {current[0]})" if current else "")))
    where = f"country '{country}'" if country else f"'{search}'"
    print(f"Leagues found for {where}" + ("" if cups else " (cups are hidden; add --cups to see them)") + ":")
    for lid, kind, label, span in rows:
        print(f"  id {lid} | {kind} | {label} | seasons {span}")
    if not rows:
        print("  none. Try the country's English name, or --search with part of the league's name.")
    else:
        print("\nNext: python form_predictor.py fetch --code CODE --league-id ID   (CODE = 2-6 letters you choose, e.g. TZA)")
    if remaining is not None:
        print(f"(API requests left today: {remaining})")


def cmd_fetch(key, code, league_id, seasons, timezone):
    key = need_key(key)
    code = (code or "").upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]{1,5}", code):
        raise DataError("--code must be 2 to 6 letters or digits starting with a letter, for example TZA.")
    if code in MAIN_LEAGUES or code in EXTRA_COUNTRIES:
        raise DataError(f"{code} is already a built-in league code: choose another (for example {code}X).")
    if not league_id:
        raise DataError("--league-id is needed (run the find command to look it up).")
    CUSTOM_DIR.mkdir(exist_ok=True)
    finished, upcoming, label, failed, remaining = [], [], None, [], None
    for season in seasons:
        params = {"league": league_id, "season": season}
        if timezone:
            params["timezone"] = timezone
        try:
            data, remaining = api_get("/fixtures", params, key)
        except DataError as e:
            failed.append(season)
            print(f"  season {season}: {e}")
            continue
        items = data.get("response", []) or []
        count = 0
        for item in items:
            fx, lg = item.get("fixture") or {}, item.get("league") or {}
            teams, goals = item.get("teams") or {}, item.get("goals") or {}
            home, away = (teams.get("home") or {}).get("name"), (teams.get("away") or {}).get("name")
            when = str(fx.get("date") or "")
            if not (home and away and len(when) >= 10):
                continue
            label = label or f"{lg.get('country') or ''} - {lg.get('name') or ''}".strip(" -")
            status = (fx.get("status") or {}).get("short")
            row = {"League": label, "Season": season, "Date": when[:10], "Time": when[11:16], "TimeZone": timezone or "UTC",
                   "HomeTeam": home, "AwayTeam": away}
            if status in ("FT", "AET", "PEN") and goals.get("home") is not None and goals.get("away") is not None:
                finished.append({**row, "FTHG": int(goals["home"]), "FTAG": int(goals["away"])})
                count += 1
            elif status in ("NS", "TBD"):
                upcoming.append(row)
        print(f"  season {season}: {len(items)} fixtures, {count} finished"
              + (f" (API requests left today: {remaining})" if remaining is not None else ""))
    if not finished:
        raise DataError("No finished matches were downloaded." + (
            " The seasons that failed are listed above: the free plan may not include them." if failed else
            " Check the league id and the seasons with the find command."))
    new = pd.DataFrame(finished)
    path = CUSTOM_DIR / f"{code}.csv"
    if path.exists():
        try:
            new = pd.concat([pd.read_csv(path), new], ignore_index=True)
        except Exception:
            pass
    new = new.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="last")
    new = new.sort_values(["Date", "Time"], kind="stable")
    new.to_csv(path, index=False)
    fixtures_path = CUSTOM_DIR / f"{code}_fixtures.csv"
    today = datetime.date.today().isoformat()
    soon = pd.DataFrame([u for u in upcoming if u["Date"] >= today]).drop_duplicates() if upcoming else pd.DataFrame()
    if len(soon):
        soon.sort_values(["Date", "Time"], kind="stable").to_csv(fixtures_path, index=False)
    elif fixtures_path.exists():
        fixtures_path.unlink()
    print(f"\nSaved {len(new)} finished matches ({new['Date'].min()} to {new['Date'].max()}) to {path}")
    print(f"Saved {len(soon)} upcoming matches to {fixtures_path}" if len(soon) else "No upcoming matches were returned.")
    if len(new) < 150:
        print("Note: that is not much history, so the predictions will be rough.")
    print("No shots, corners, fouls or odds come with this source, so you get goal-based predictions only.")
    print(f"\nNext:  python form_predictor.py backtest --league {code}   (how good is the model on this league?)")
    print(f"       python form_predictor.py fixtures --custom --leagues {code} --date {datetime.date.today():%Y-%m-%d}")


def load_data(league):
    refresh_custom_leagues()
    print(f"Loading {league} data...")
    if league in EXTRA_LEAGUES:
        frames = [load_extra(league)]
    elif league in CUSTOM_LEAGUES:
        frames = [load_custom(league)]
    else:
        frames = [f for f in (load_season(league, s) for s in SEASONS) if f is not None]
    if not frames:
        raise DataError(f"No data loaded for {league}. Check your internet connection and the league code.")
    df = pd.concat(frames, ignore_index=True).copy()
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    df = add_market_probs(df)
    df.attrs["eval_start"] = compute_eval_start(df)
    print(f"  {len(df)} matches loaded from {df['Season'].nunique()} season(s)\n")
    return df


def cached_leagues():
    """League codes you have loaded before (their current-season file is in the cache folder)."""
    codes = [c for c in MAIN_LEAGUES if (CACHE_DIR / f"{c}_{SEASONS[-1]}.csv").exists()]
    codes += [c for c in EXTRA_LEAGUES if (CACHE_DIR / f"{c}_extra.csv").exists()]
    refresh_custom_leagues()
    codes += list(CUSTOM_LEAGUES)
    return codes


# ------------------------------------------------------------------ shots -> "deserved" goals
def shot_features(df):
    """Per team-match inputs: [1, shots on target, shots off target, corners] for home and away."""
    num = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) for c in SHOT_COLS}
    ones = np.ones(len(df))
    home = np.column_stack([ones, num["HST"], num["HS"] - num["HST"], num["HC"]])
    away = np.column_stack([ones, num["AST"], num["AS"] - num["AST"], num["AC"]])
    return home, away


def fit_shot_values(df, seasons=None, before=None):
    """Learn (simple regression) how many goals a shot on target, an off-target shot and a corner are worth."""
    if not all(c in df.columns for c in SHOT_COLS):
        return None
    d = df if seasons is None else df[df["Season"].isin(seasons)]
    if before is not None:
        d = d[d["Date"] < before]
    if len(d) == 0:
        return None
    home, away = shot_features(d)
    X = np.vstack([home, away])
    y = np.concatenate([d["FTHG"].to_numpy(dtype=float), d["FTAG"].to_numpy(dtype=float)])
    ok = ~np.isnan(X).any(axis=1)
    if ok.sum() < 400:
        return None
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    return coef


def shot_proxy(df, coef):
    """Goals each side 'deserved' from its shots. Uses the real goals when shot data is missing."""
    hg = df["FTHG"].to_numpy(dtype=float)
    ag = df["FTAG"].to_numpy(dtype=float)
    if coef is None:
        return hg, ag
    home, away = shot_features(df)
    ph = np.where(np.isnan(home).any(axis=1), hg, home @ coef)
    pa = np.where(np.isnan(away).any(axis=1), ag, away @ coef)
    return np.clip(ph, 0, None), np.clip(pa, 0, None)


def stat_arrays(df):
    """Home and away value of every stat in STATS as (matches x stats) arrays; NaN where missing."""
    def col(name):
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        return np.full(len(df), np.nan)
    home = np.column_stack([col(h) for _, h, _ in STATS])
    away = np.column_stack([col(a) for _, _, a in STATS])
    return home, away


# ------------------------------------------------------------------ models
def score_grid(lam_home, lam_away):
    """Poisson goals -> grid[i, j] = P(home scores i, away scores j)."""
    k = np.arange(MAX_GOALS + 1)
    fact = np.array([math.factorial(int(i)) for i in k], dtype=float)
    p_home_goals = np.exp(-lam_home) * lam_home**k / fact
    p_away_goals = np.exp(-lam_away) * lam_away**k / fact
    grid = np.outer(p_home_goals, p_away_goals)
    return grid / grid.sum()


def p_over(lam_home, lam_away, line):
    """Chance that total goals go over the line (1.5 = two or more, 2.5 = three or more ...)."""
    grid = score_grid(lam_home, lam_away)
    totals = np.add.outer(np.arange(grid.shape[0]), np.arange(grid.shape[1]))
    return float(grid[totals >= int(line + 0.5)].sum())


def count_over(mu, phi, need):
    """Chance of `need` or more events when `mu` are expected. Counts like corners swing more than a Poisson
    allows, so phi (> 1 = how much wider the real spread is) turns it into a negative binomial."""
    mu = float(mu)
    if need <= 0:
        return 1.0
    if mu <= 0:
        return 0.0
    if phi <= 1.0001:
        pk = math.exp(-mu)
        cdf = pk
        for k in range(1, need):
            pk *= mu / k
            cdf += pk
    else:
        r = mu / (phi - 1.0)
        q = mu / (r + mu)             # = 1 - p
        pk = (1.0 - q) ** r           # P(0 events)
        cdf = pk
        for k in range(1, need):
            pk *= (k - 1 + r) / k * q
            cdf += pk
    return min(1.0, max(0.0, 1.0 - cdf))


def outcome_probs(lam_home, lam_away):
    """[P(home win), P(draw), P(away win)]."""
    grid = score_grid(lam_home, lam_away)
    return np.array([np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()])


class FormModel:
    """Remembers each team's last n matches and turns them into expected goals and other stats.
    With half_life set, recent matches count more than older ones."""

    def __init__(self, n, half_life=None, shrink=SHRINK, w=0.0):
        self.n = n
        self.half_life = half_life
        self.shrink = shrink            # blend with the league average (0 = pure recent form)
        self.w = w                      # share of goal form taken from shots instead of goals
        self.min_games = min(MIN_MATCHES, n)
        # team -> last n matches, each: (goals for, against, shot-goals for, against, then for/against of each STATS entry)
        self.history = {}
        self.goals_home = 0
        self.goals_away = 0
        self.outcomes = np.zeros(3)                    # home wins, draws, away wins so far
        self.matches = 0
        self.stat_sum = np.zeros((2, len(STATS)))      # league totals: row 0 = home side, row 1 = away side
        self.stat_cnt = np.zeros((2, len(STATS)))

    def ready(self, team):
        return len(self.history.get(team, ())) >= self.min_games

    def base_rates(self):
        return (self.outcomes + 1) / (self.outcomes.sum() + 3)

    def _weights(self, k):
        if not self.half_life:
            return np.ones(k)
        return 0.5 ** (np.arange(k - 1, -1, -1) / self.half_life)  # newest match = 1

    # ---- goals
    def rating(self, team, mu, shrink, w):
        """Attack / defence strength relative to the league average (1.0 = average).
        w is the share of 'form' taken from shots instead of goals."""
        arr = np.array(self.history[team], dtype=float)
        wt = self._weights(len(arr))
        made = float((wt * ((1 - w) * arr[:, 0] + w * arr[:, 2])).sum())
        conceded = float((wt * ((1 - w) * arr[:, 1] + w * arr[:, 3])).sum())
        k = float(wt.sum())
        attack = (made + mu * shrink) / (k + shrink) / mu
        defence = (conceded + mu * shrink) / (k + shrink) / mu  # higher = leakier
        return attack, defence

    def expected_goals(self, home, away, shrink, w):
        avg_home = self.goals_home / self.matches  # league-wide home goals per match
        avg_away = self.goals_away / self.matches
        mu = (avg_home + avg_away) / 2
        att_h, def_h = self.rating(home, mu, shrink, w)
        att_a, def_a = self.rating(away, mu, shrink, w)
        return avg_home * att_h * def_a, avg_away * att_a * def_h

    def lam(self, home, away):
        """Expected goals (home, away) with this model's own settings."""
        return self.expected_goals(home, away, self.shrink, self.w)

    # ---- shots, shots on target, corners, fouls (same idea as goals)
    def stat_rating(self, team, i, mu, shrink):
        arr = np.array(self.history[team], dtype=float)
        vals = arr[:, 4 + 2 * i: 6 + 2 * i]
        ok = ~np.isnan(vals).any(axis=1)  # ignore matches where this stat is missing
        wt = self._weights(len(arr))[ok]
        vals = vals[ok]
        k = float(wt.sum())
        if k + shrink == 0:
            return 1.0, 1.0
        attack = ((wt * vals[:, 0]).sum() + mu * shrink) / (k + shrink) / mu    # what the team produces
        defence = ((wt * vals[:, 1]).sum() + mu * shrink) / (k + shrink) / mu   # what opponents produce against it
        return attack, defence

    def stat_forecast(self, home, away, shrink):
        """Expected (home, away) value of each stat in STATS; NaN where the data has none."""
        out = np.full((len(STATS), 2), np.nan)
        for i in range(len(STATS)):
            if self.stat_cnt[0, i] < 50 or self.stat_cnt[1, i] < 50:
                continue
            avg_h = self.stat_sum[0, i] / self.stat_cnt[0, i]
            avg_a = self.stat_sum[1, i] / self.stat_cnt[1, i]
            mu = (avg_h + avg_a) / 2
            att_h, def_h = self.stat_rating(home, i, mu, shrink)
            att_a, def_a = self.stat_rating(away, i, mu, shrink)
            out[i] = (avg_h * att_h * def_a, avg_a * att_a * def_h)
        return out

    def stat_baseline(self):
        """League average of each stat for a home / away side: the 'no model' guess."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.stat_sum / self.stat_cnt).T

    def update(self, home, away, hg, ag, ph, pa, sh, sa):
        """sh / sa: the home / away side's values of every stat in STATS for this match (NaN if missing)."""
        self.history.setdefault(home, deque(maxlen=self.n)).append(
            (hg, ag, ph, pa) + tuple(np.column_stack([sh, sa]).ravel()))
        self.history.setdefault(away, deque(maxlen=self.n)).append(
            (ag, hg, pa, ph) + tuple(np.column_stack([sa, sh]).ravel()))
        self.goals_home += hg
        self.goals_away += ag
        self.outcomes[0 if hg > ag else 1 if hg == ag else 2] += 1
        self.matches += 1
        for side, vals in ((0, sh), (1, sa)):
            ok = ~np.isnan(vals)
            self.stat_sum[side] += np.where(ok, vals, 0.0)
            self.stat_cnt[side] += ok


class RatingModel:
    """Opponent-adjusted team ratings, nudged after every match (an online Poisson model).
    Ratings are on a log scale: 0 = league average. A team that scores more than expected against a
    tough defence gains more than one that scores against a weak defence. The same idea is applied to
    shots, shots on target, corners and fouls (stat_forecast)."""

    def __init__(self, rate=RATING_RATE, w=0.0, stat_rate=STAT_RATING_RATE):
        self.rate = rate
        self.w = w                    # share of goal form taken from shots instead of goals
        self.stat_rate = stat_rate
        self.att, self.dfn, self.played = {}, {}, {}
        self.goals_home = 0.0
        self.goals_away = 0.0
        self.matches = 0
        self.s_att = [{} for _ in STATS]               # per stat: team -> rating of what it produces
        self.s_dfn = [{} for _ in STATS]               # per stat: team -> rating of what opponents produce against it
        self.stat_sum = np.zeros((2, len(STATS)))      # league totals: row 0 = home side, row 1 = away side
        self.stat_cnt = np.zeros((2, len(STATS)))

    def ready(self, team):
        return self.played.get(team, 0) >= MIN_MATCHES

    def expected_goals(self, home, away):
        avg_home = self.goals_home / self.matches
        avg_away = self.goals_away / self.matches
        lam_h = avg_home * math.exp(self.att.get(home, 0.0) + self.dfn.get(away, 0.0))
        lam_a = avg_away * math.exp(self.att.get(away, 0.0) + self.dfn.get(home, 0.0))
        return lam_h, lam_a

    lam = expected_goals

    def stat_forecast(self, home, away, shrink=None):
        """Expected (home, away) value of each stat in STATS; NaN where the data has none."""
        out = np.full((len(STATS), 2), np.nan)
        for i in range(len(STATS)):
            if self.stat_cnt[0, i] < 50 or self.stat_cnt[1, i] < 50:
                continue
            avg_h = self.stat_sum[0, i] / self.stat_cnt[0, i]
            avg_a = self.stat_sum[1, i] / self.stat_cnt[1, i]
            out[i] = (avg_h * math.exp(self.s_att[i].get(home, 0.0) + self.s_dfn[i].get(away, 0.0)),
                      avg_a * math.exp(self.s_att[i].get(away, 0.0) + self.s_dfn[i].get(home, 0.0)))
        return out

    def stat_baseline(self):
        """League average of each stat for a home / away side: the 'no model' guess."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.stat_sum / self.stat_cnt).T

    def update(self, home, away, hg, ag, ph, pa, sh=None, sa=None):
        if self.matches > 0:
            lam_h, lam_a = self.expected_goals(home, away)
            err_h = max(-3.0, min(3.0, (1 - self.w) * hg + self.w * ph - lam_h))
            err_a = max(-3.0, min(3.0, (1 - self.w) * ag + self.w * pa - lam_a))
            self.att[home] = self.att.get(home, 0.0) + self.rate * err_h
            self.dfn[away] = self.dfn.get(away, 0.0) + self.rate * err_h
            self.att[away] = self.att.get(away, 0.0) + self.rate * err_a
            self.dfn[home] = self.dfn.get(home, 0.0) + self.rate * err_a
        if sh is not None:
            for i in range(len(STATS)):
                hv, av = sh[i], sa[i]
                if np.isnan(hv) or np.isnan(av):
                    continue
                if self.stat_cnt[0, i] >= 50 and self.stat_cnt[1, i] >= 50:
                    att_i, dfn_i = self.s_att[i], self.s_dfn[i]
                    lam_h = self.stat_sum[0, i] / self.stat_cnt[0, i] * math.exp(att_i.get(home, 0.0) + dfn_i.get(away, 0.0))
                    lam_a = self.stat_sum[1, i] / self.stat_cnt[1, i] * math.exp(att_i.get(away, 0.0) + dfn_i.get(home, 0.0))
                    if lam_h > 0 and lam_a > 0:
                        err_h = max(-1.5, min(1.5, (hv - lam_h) / lam_h))  # relative error, so every stat moves at a similar pace
                        err_a = max(-1.5, min(1.5, (av - lam_a) / lam_a))
                        att_i[home] = att_i.get(home, 0.0) + self.stat_rate * err_h
                        dfn_i[away] = dfn_i.get(away, 0.0) + self.stat_rate * err_h
                        att_i[away] = att_i.get(away, 0.0) + self.stat_rate * err_a
                        dfn_i[home] = dfn_i.get(home, 0.0) + self.stat_rate * err_a
                self.stat_sum[0, i] += hv
                self.stat_cnt[0, i] += 1
                self.stat_sum[1, i] += av
                self.stat_cnt[1, i] += 1
        self.played[home] = self.played.get(home, 0) + 1
        self.played[away] = self.played.get(away, 0) + 1
        self.goals_home += hg
        self.goals_away += ag
        self.matches += 1


def make_variants(n, shrink, shots_weight):
    """The goal models that backtest / review compare. Returns ([(label, model)], {kind: index})."""
    w = shots_weight                  # used by the models you predict with (default 0 = goals only)
    tag = "goals only" if w == 0 else f"goals {1 - w:.0%} / shots {w:.0%}"
    w2 = 0.5 if w == 0 else 0.0       # the comparison row does the opposite
    tag2 = "goals only" if w2 == 0 else f"goals {1 - w2:.0%} / shots {w2:.0%}"
    variants = [
        (f"Pure last-{n} form (no blending)", FormModel(n, shrink=0.0)),
        (f"Last-{n} form, {tag}", FormModel(n, shrink=shrink, w=w)),
        (f"Time-decayed form (last {DECAY_WINDOW}, half-life {DECAY_HALF_LIFE}), {tag}",
         FormModel(DECAY_WINDOW, half_life=DECAY_HALF_LIFE, shrink=shrink, w=w)),
        (f"Team ratings, {tag}", RatingModel(RATING_RATE, w)),
        (f"Team ratings, {tag2}", RatingModel(RATING_RATE, w2)),
    ]
    return variants, {"form": 1, "decay": 2, "rating": 3}


def build_models(df, n, shrink, shots_weight):
    """Replays every loaded match through the models. Returns ({kind: model}, shot values)."""
    coef = fit_shot_values(df)
    variants, kinds = make_variants(n, shrink, shots_weight)
    models = {kind: variants[i][1] for kind, i in kinds.items()}
    proxy_home, proxy_away = shot_proxy(df, coef)
    stats_home, stats_away = stat_arrays(df)
    for home, away, hg, ag, ph, pa, sh, sa in zip(df["HomeTeam"], df["AwayTeam"], df["FTHG"], df["FTAG"],
                                                  proxy_home, proxy_away, stats_home, stats_away):
        for m in models.values():
            m.update(home, away, hg, ag, ph, pa, sh, sa)
    return models, coef


def active_teams(df):
    """Teams that played in the last 120 days of the data (skips relegated clubs)."""
    recent = df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=120)]
    return sorted(set(recent["HomeTeam"]) | set(recent["AwayTeam"]))


def resolve_team(name, teams):
    """Match what you typed to a team name in the data (exact, or a unique partial match)."""
    low = name.lower().strip()
    exact = [t for t in teams if t.lower() == low]
    if exact:
        return exact[0]
    partial = [t for t in teams if low in t.lower() or t.lower() in low]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise ValueError(f"'{name}' could be {', '.join(partial[:5])}")
    by_lower = {t.lower(): t for t in teams}
    close = [by_lower[c] for c in difflib.get_close_matches(low, list(by_lower), n=3, cutoff=0.5)]
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise ValueError(f"couldn't find '{name}'.{hint}")


def forecast_match(models, kind, home, away, stat_shrink, stat_kind="form"):
    lam_h, lam_a = models[kind].lam(home, away)
    return {"lam": (lam_h, lam_a),
            "probs": outcome_probs(lam_h, lam_a),
            "stats": models[stat_kind].stat_forecast(home, away, stat_shrink)}


def describe_model(kind, n, shrink, w):
    if kind == "rating":
        return (f"'rating': opponent-adjusted team ratings updated after every match "
                f"(goal target {1 - w:.0%} goals / {w:.0%} shots)")
    if kind == "decay":
        return (f"'decay': last {DECAY_WINDOW} matches, recent ones count more (half-life {DECAY_HALF_LIFE}), "
                f"{1 - w:.0%} goals / {w:.0%} shots, shrink {shrink:g}")
    return f"'form': last {n} matches, {1 - w:.0%} goals / {w:.0%} shots, blended with the league average (shrink {shrink:g})"


# ------------------------------------------------------------------ replay: what would the model have said?
def accuracy(p, actual):
    return float((p.argmax(axis=1) == actual).mean())


def log_loss(p, actual):
    return float(-np.log(np.clip(p[np.arange(len(actual)), actual], 1e-9, 1.0)).mean())


def replay(df, variants, kinds, stat_shrink, accept, coef, league=""):
    """Walk through the matches in date order. Before learning from a match that accept(season, date)
    selects, record what every model would have predicted using only EARLIER matches."""
    proxy_home, proxy_away = shot_proxy(df, coef)
    stats_home, stats_away = stat_arrays(df)
    models = [m for _, m in variants]
    primary = models[kinds["form"]]
    rater = models[kinds["rating"]]
    records, skipped = [], 0
    rows = zip(df["Season"], df["Date"], df["HomeTeam"], df["AwayTeam"], df["FTHG"], df["FTAG"],
               proxy_home, proxy_away, stats_home, stats_away,
               df["mH"], df["mD"], df["mA"], df["oH"], df["oD"], df["oA"], df["MarketSource"])
    for season, date, home, away, hg, ag, ph, pa, sh, sa, mh, md, ma, oh, od, oa, src in rows:
        if accept(season, date):
            if primary.matches >= 100 and all(m.ready(home) and m.ready(away) for m in models):
                lams = [m.lam(home, away) for m in models]
                records.append({
                    "league": league, "date": date, "home": home, "away": away, "hg": hg, "ag": ag,
                    "outcome": 0 if hg > ag else 1 if hg == ag else 2,
                    "lams": lams, "probs": [outcome_probs(*lam) for lam in lams],
                    "base": primary.base_rates(), "market": (mh, md, ma), "odds": (oh, od, oa), "source": src,
                    "stat_pred": primary.stat_forecast(home, away, stat_shrink),
                    "stat_pred_r": rater.stat_forecast(home, away),
                    "stat_base": primary.stat_baseline(),
                    "stat_act": np.column_stack([sh, sa]),
                    "goal_base": (primary.goals_home / primary.matches, primary.goals_away / primary.matches),
                })
            else:
                skipped += 1
        for m in models:
            m.update(home, away, hg, ag, ph, pa, sh, sa)  # only AFTER predicting: no peeking at the result
    return records, skipped


def summarise(records, labels, main, kinds):
    """Tables: how well did each model do, are the probabilities calibrated, how good are the stat forecasts?"""
    actual = np.array([r["outcome"] for r in records])
    base = np.array([r["base"] for r in records])
    market = np.array([r["market"] for r in records], dtype=float)
    probs = [np.array([r["probs"][j] for r in records]) for j in range(len(labels))]
    has_market = ~np.isnan(market[:, 0])
    use = has_market if has_market.any() else np.ones(len(records), dtype=bool)

    if has_market.any():
        counts = pd.Series([r["source"] for r in records]).replace("", "none").value_counts()
        print("Bookmaker odds used: " + ", ".join(f"{k} ({v})" for k, v in counts.items()))
        print(f"Compared on the {int(use.sum())} matches that have odds")
    print()
    table = [("Naive baseline (base rates only)", base)] + list(zip(labels, probs))
    if has_market.any():
        table.append(("Bookmakers (margin removed)", market))
    print(f"{'':58}{'accuracy':>10}{'log loss':>10}")
    for name, p in table:
        print(f"{name:58}{accuracy(p[use], actual[use]):>10.1%}{log_loss(p[use], actual[use]):>10.3f}")
    print("\nLower log loss is better. " + ("The bookmaker row is the score to beat." if has_market.any() else
          "There are no bookmaker odds in this data, so compare the models with the naive baseline."))
    if len(records) < 300:
        print(f"Only {len(records)} matches: differences of a few hundredths in log loss are mostly luck.")

    pred = probs[main].mean(axis=0)
    freq = np.bincount(actual, minlength=3) / len(actual)
    print(f"\nCalibration of '{labels[main]}' on all {len(actual)} matches (average predicted vs what happened):")
    print(f"  home win {pred[0]:.0%} vs {freq[0]:.0%} | draw {pred[1]:.0%} vs {freq[1]:.0%} | "
          f"away win {pred[2]:.0%} vs {freq[2]:.0%}")

    # is the model's confidence earned?
    top_p = probs[main].max(axis=1)
    won = probs[main].argmax(axis=1) == actual
    print("\nConfidence check: how often the model's favourite really won")
    for lo, hi, name in CONFIDENCE_BANDS:
        sel = (top_p >= lo) & (top_p < hi)
        if sel.sum() >= 15:
            print(f"  favourite rated {name:<12}{int(sel.sum()):>5} matches   rated {top_p[sel].mean():.0%} on average, won {won[sel].mean():.0%}")

    # would it have made money? (a reality check, not a promise)
    odds = np.array([r["odds"] for r in records], dtype=float)
    has_odds = ~np.isnan(odds).any(axis=1)
    if has_odds.sum() >= 50:
        o, pm, act = odds[has_odds], probs[main][has_odds], actual[has_odds]
        margin = (1.0 / o).sum(axis=1).mean() - 1
        value = pm * o  # what 1 unit is expected to return, if the model is right
        pick = value.argmax(axis=1)
        pick_value = value[np.arange(len(o)), pick]
        profit = np.where(pick == act, o[np.arange(len(o)), pick] - 1.0, -1.0)
        print("\nPaper betting test: 1 unit on the outcome where model probability x odds is highest, "
              "at the bookmaker odds used above")
        print(f"Average bookmaker margin here: {margin:.1%} (backing every outcome would lose about that much)")
        print(f"{'edge at least':>15}{'bets':>7}{'won':>6}{'profit':>9}{'ROI':>8}   95% range for ROI")
        for thr in (0.0, 0.05, 0.10, 0.20):
            sel = pick_value >= 1 + thr
            k = int(sel.sum())
            if k < 20:
                print(f"{thr:>15.0%}{k:>7}   too few bets")
                continue
            r = profit[sel]
            roi, se = r.mean(), r.std(ddof=1) / math.sqrt(k)
            print(f"{thr:>15.0%}{k:>7}{(r > 0).mean():>6.0%}{r.sum():>+9.1f}{roi:>+8.1%}   "
                  f"{roi - 1.96 * se:+.0%} to {roi + 1.96 * se:+.0%}")
        print("A real edge needs the WHOLE range above zero, over many more bets than this.")

    # goals / shots / corners / fouls forecasts: last-10 form against opponent-adjusted ratings
    fi, ri = kinds["form"], kinds["rating"]
    pred_f = np.array([np.vstack([np.array(r["lams"][fi])[None, :], r["stat_pred"]]) for r in records])
    pred_r = np.array([np.vstack([np.array(r["lams"][ri])[None, :], r["stat_pred_r"]]) for r in records])
    naive_s = np.array([np.vstack([np.array(r["goal_base"])[None, :], r["stat_base"]]) for r in records])
    real_s = np.array([np.vstack([np.array([[r["hg"], r["ag"]]], dtype=float), r["stat_act"]]) for r in records])
    print("\nStat forecasts: average miss per team per match (lower is better; % = better than the league average)")
    print(f"{'':20}{'league avg':>12}{'last-10 form':>18}{'ratings':>18}")
    for i, label in enumerate(["Goals"] + [s_[0] for s_ in STATS]):
        ok = ~(np.isnan(pred_f[:, i]) | np.isnan(pred_r[:, i]) | np.isnan(naive_s[:, i]) | np.isnan(real_s[:, i]))
        if not ok.any():
            continue
        miss_naive = np.abs(naive_s[:, i][ok] - real_s[:, i][ok]).mean()
        cells = []
        for pred in (pred_f, pred_r):
            miss = np.abs(pred[:, i][ok] - real_s[:, i][ok]).mean()
            cells.append(f"{miss:.2f} ({1 - miss / miss_naive:+.0%})")
        print(f"{label:20}{miss_naive:>12.2f}{cells[0]:>18}{cells[1]:>18}")
    print("'league avg' = always guess the league's average for a home / away side.")


def backtest(df, n, shrink, shots_weight, stat_shrink, kind):
    start = eval_start_of(df)
    coef = fit_shot_values(df, before=start)  # learned on the older matches only
    variants, kinds = make_variants(n, shrink, shots_weight)
    records, skipped = replay(df, variants, kinds, stat_shrink, lambda season, date: date >= start, coef)
    if not records:
        raise DataError("No matches could be scored. Check that the evaluation seasons were loaded.")
    print(f"Scored {len(records)} matches (skipped {skipped}: a team had too few previous matches)")
    if coef is not None:
        print(f"Shot values learned from the older seasons: on-target shot = {coef[1]:.2f} goals, "
              f"off-target shot = {coef[2]:.2f}, corner = {coef[3]:.2f}")
    else:
        print("Shot columns not found or too few rows: the shots rows below equal the goals-only rows")
    summarise(records, [label for label, _ in variants], kinds[kind], kinds)


# ------------------------------------------------------------------ review: model vs what really happened
def print_review_matches(records, main, stat_kind):
    letters = "HDA"
    hits = 0
    print(f"{'Date':12}{'Lg':5}{'Match with real score':44}{'Model H/D/A':>12}  {'Pick':5}{'Real':5}{'Goals model vs real'}")
    for r in sorted(records, key=lambda r: (r["date"], r["league"], r["home"])):
        p = r["probs"][main]
        pick = int(np.argmax(p))
        hit = pick == r["outcome"]
        hits += hit
        lam_h, lam_a = r["lams"][main]
        name = f"{r['home']} {r['hg']}-{r['ag']} {r['away']}"
        print(f"{r['date']:%Y-%m-%d}  {r['league']:<5}{name:44}{p[0] * 100:>4.0f}/{p[1] * 100:.0f}/{p[2] * 100:<4.0f}  "
              f"{letters[pick]:<5}{letters[r['outcome']]:<5}{'ok' if hit else 'miss':<5}{lam_h:.1f}-{lam_a:.1f} vs {r['hg']}-{r['ag']}")
        parts = []
        for (label, _, _), pr, ac in zip(STATS, r["stat_pred_r" if stat_kind == "rating" else "stat_pred"], r["stat_act"]):
            if not (np.isnan(pr).any() or np.isnan(ac).any()):
                parts.append(f"{label.lower()} {pr[0]:.1f}-{pr[1]:.1f} vs {ac[0]:.0f}-{ac[1]:.0f}")
        if parts:
            print("            " + " | ".join(parts))
    print(f"\nRight result picked: {hits} of {len(records)}  (pick = the outcome the model rated most likely)\n")


def review(codes, start, end, n, shrink, shots_weight, stat_shrink, kind, stat_kind):
    frames = {}
    for league in codes:
        try:
            frames[league] = load_data(league)
        except DataError as e:
            print(f"  skipping {league}: {e}\n")
    if not frames:
        raise DataError("No data could be loaded.")
    if start is None:  # default: the latest 7 days that have results
        end = max(df["Date"].max() for df in frames.values())
        start = end - pd.Timedelta(days=6)
    start, end = pd.Timestamp(start), pd.Timestamp(end)

    records, skipped, labels, main = [], 0, None, None
    for league, df in frames.items():
        before = df[df["Date"] < start]
        coef = fit_shot_values(before) if len(before) else None  # shot values learned before the window only
        variants, kinds = make_variants(n, shrink, shots_weight)
        labels, main = [label for label, _ in variants], kinds[kind]
        recs, skp = replay(df, variants, kinds, stat_shrink,
                           lambda season, date: start <= date <= end, coef, league)
        records += recs
        skipped += skp
    if not records:
        raise DataError(f"No finished matches between {start:%Y-%m-%d} and {end:%Y-%m-%d} in the data. "
                        "football-data.co.uk adds results some time after the matches; try again later.")
    print(f"Review of {len(records)} finished match(es), {start:%Y-%m-%d} to {end:%Y-%m-%d}, "
          f"leagues: {', '.join(sorted({r['league'] for r in records}))}")
    print(f"Each prediction uses only matches played BEFORE that match (skipped {skipped}: too little history).")
    print(f"Match lines show the '{kind}' model (stats from the '{stat_kind}' model); the tables compare all of them.\n")
    if len(records) <= 40:
        print_review_matches(records, main, stat_kind)
    summarise(records, labels, main, kinds)


# ------------------------------------------------------------------ predict (one match)
def fmt(x):
    return "n/a" if x is None or np.isnan(x) else f"{x:.1f}"


def print_form(df, team, n):
    games = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)].tail(n)  # df is date-sorted
    at_home = (games["HomeTeam"] == team).to_numpy()
    gf = np.where(at_home, games["FTHG"], games["FTAG"])
    ga = np.where(at_home, games["FTAG"], games["FTHG"])
    letters = ["W" if f > a else "D" if f == a else "L" for f, a in zip(gf, ga)]
    points = sum(3 if x == "W" else 1 if x == "D" else 0 for x in letters)

    def pair(h_col, a_col):
        if h_col not in games.columns or a_col not in games.columns:
            return "n/a"
        h = pd.to_numeric(games[h_col], errors="coerce").to_numpy(dtype=float)
        a = pd.to_numeric(games[a_col], errors="coerce").to_numpy(dtype=float)
        if np.isnan(h).all() or np.isnan(a).all():
            return "n/a"
        return f"{fmt(np.nanmean(np.where(at_home, h, a)))}-{fmt(np.nanmean(np.where(at_home, a, h)))}"

    last = games["Date"].max().strftime("%Y-%m-%d")
    print(f"{team}: last {len(games)} matches (oldest to newest, latest {last}): "
          f"{' '.join(letters)}  = {points} pts")
    print(f"   per game, for-against:  goals {gf.mean():.1f}-{ga.mean():.1f} | "
          f"shots {pair('HS', 'AS')} | on target {pair('HST', 'AST')} | "
          f"corners {pair('HC', 'AC')} | fouls {pair('HF', 'AF')}\n")


def print_head_to_head(df, a, b, n=10):
    both = ((df["HomeTeam"] == a) & (df["AwayTeam"] == b)) | ((df["HomeTeam"] == b) & (df["AwayTeam"] == a))
    meetings = df[both].tail(n)
    print("Previous meetings in the loaded seasons (for information, not used in the prediction):")
    if meetings.empty:
        print("  none")
    for r in meetings.itertuples():
        print(f"  {r.Date.strftime('%Y-%m-%d')}  {r.HomeTeam} {r.FTHG}-{r.FTAG} {r.AwayTeam}")


def print_stat_forecast(home, away, lam_h, lam_a, stats):
    width = max(len(home), len(away), 8) + 2
    print("Predicted match stats (expected value for each team):")
    print(f"{'':18}{home:>{width}}{away:>{width}}")
    print(f"{'Goals':18}{lam_h:>{width}.2f}{lam_a:>{width}.2f}")
    for (label, _, _), (h, a) in zip(STATS, stats):
        if not (np.isnan(h) or np.isnan(a)):
            print(f"{label:18}{h:>{width}.1f}{a:>{width}.1f}")
    grid = score_grid(lam_h, lam_a)
    top = [np.unravel_index(i, grid.shape) for i in np.argsort(grid, axis=None)[::-1][:3]]
    print("Most likely scores: " + ", ".join(f"{i}-{j} ({grid[i, j]:.1%})" for i, j in top))
    print("Chance of goals in the match: " + " | ".join(
        f"over {ln:g} {p_over(lam_h, lam_a, ln):.0%}" for ln in (0.5, 1.5, 2.5, 3.5)))
    print("These are averages: a single match can land well away from them. "
          "Run the backtest to see the typical miss.\n")


def predict(df, n, shrink, shots_weight, stat_shrink, kind, stat_kind, home_in, away_in):
    models, coef = build_models(df, n, shrink, shots_weight)
    if coef is None:
        shots_weight = 0.0
    teams = active_teams(df)
    try:
        home, away = resolve_team(home_in, teams), resolve_team(away_in, teams)
    except ValueError as e:
        raise DataError(f"{e}\nTeams in the data:\n  " + ", ".join(teams))
    if home == away:
        raise DataError("Pick two different teams.")
    for t in (home, away):
        if not models[kind].ready(t):
            raise DataError(f"Not enough recent matches for {t} in the data.")

    res = forecast_match(models, kind, home, away, stat_shrink, stat_kind)
    (lam_h, lam_a), p = res["lam"], res["probs"]

    print(f"{home} (home) vs {away} (away)")
    print(f"Goal model: {describe_model(kind, n, shrink, shots_weight)}")
    print(f"Shots / corners / fouls: '{stat_kind}' model\n")
    print_form(df, home, n)
    print_form(df, away, n)
    print_stat_forecast(home, away, lam_h, lam_a, res["stats"])
    print(f"{'':14}{'Home win':>10}{'Draw':>10}{'Away win':>10}")
    print(f"{'Probability':14}{p[0]:>10.1%}{p[1]:>10.1%}{p[2]:>10.1%}")
    print(f"{'Fair odds':14}{1 / p[0]:>10.2f}{1 / p[1]:>10.2f}{1 / p[2]:>10.2f}\n")
    print_head_to_head(df, home, away)


# ------------------------------------------------------------------ confidence list
FIVE_POINT = [(i / 20, (i + 1) / 20 if i < 19 else 1.01) for i in range(20)]


def make_tracker(hist_p, hist_hit, edges):
    """track(p) -> (average chance the model gave, how often it happened, matches) for that chance level, or None."""
    hist_p = np.asarray(hist_p, dtype=float)
    hist_hit = np.asarray(hist_hit, dtype=float)

    def track(p):
        if len(hist_p) == 0:
            return None
        for lo, hi in edges:
            if lo <= p < hi:
                sel = (hist_p >= lo) & (hist_p < hi)
                if sel.sum() >= 15:
                    return float(hist_p[sel].mean()), float(hist_hit[sel].mean()), int(sel.sum())
                return None
        return None
    return track


def track_record(df, kind, stat_kind, n, shrink, shots_weight, line, stat_shrink):
    """How did the models do in the recent seasons (no hindsight)? Returns a dict of arrays:
    top, won         the favourite's probability and whether it won
    over_p, over_hit the chance of 'over the goals line' and whether it happened
    stat_mu, stat_act  forecast and real shots, shots on target, corners, fouls (matches x stats x home/away)"""
    start = eval_start_of(df)
    coef = fit_shot_values(df, before=start)
    variants, kinds = make_variants(n, shrink, shots_weight)
    model = variants[kinds[kind]][1]
    stat_model = variants[kinds[stat_kind]][1]
    to_update = [model] if stat_model is model else [model, stat_model]
    proxy_home, proxy_away = shot_proxy(df, coef)
    stats_home, stats_away = stat_arrays(df)
    top, won, over_p, over_hit, stat_mu, stat_act, dc_p, dc_hit = [], [], [], [], [], [], [], []
    need = int(line + 0.5)
    rows = zip(df["Date"], df["HomeTeam"], df["AwayTeam"], df["FTHG"], df["FTAG"],
               proxy_home, proxy_away, stats_home, stats_away)
    for date, home, away, hg, ag, ph, pa, sh, sa in rows:
        if (date >= start and model.matches >= 100 and all(
                m.ready(t) for m in to_update for t in (home, away))):
            lam = model.lam(home, away)
            p = outcome_probs(*lam)
            top.append(p.max())
            won.append(int(p.argmax() == (0 if hg > ag else 1 if hg == ag else 2)))
            over_p.append(p_over(*lam, line))
            over_hit.append(int(hg + ag >= need))
            side = 0 if p[0] >= p[2] else 2  # double chance: the likelier side or the draw
            dc_p.append(p[side] + p[1])
            dc_hit.append(int((0 if hg > ag else 1 if hg == ag else 2) in (side, 1)))
            stat_mu.append(stat_model.stat_forecast(home, away, stat_shrink))
            stat_act.append(np.column_stack([sh, sa]))
        for m in to_update:
            m.update(home, away, hg, ag, ph, pa, sh, sa)  # only AFTER predicting
    empty = np.zeros((0, len(STATS), 2))
    return {"top": np.array(top), "won": np.array(won), "over_p": np.array(over_p), "over_hit": np.array(over_hit),
            "dc_p": np.array(dc_p), "dc_hit": np.array(dc_hit),
            "stat_mu": np.array(stat_mu) if stat_mu else empty, "stat_act": np.array(stat_act) if stat_act else empty}


def print_confidence_list(results, hist_top, hist_won):
    """The matches grouped by how sure the model is, with how often that confidence has been right before."""
    entries = []
    for idx in sorted(results):
        r = results[idx]
        k = int(np.argmax(r["probs"]))
        pick = f"{r['home']} win" if k == 0 else "draw" if k == 1 else f"{r['away']} win"
        entries.append((float(r["probs"][k]), pick, r))
    print("\nCONFIDENCE LIST: the matches grouped by how sure the model is (the chance it gives its favourite).")
    if len(hist_top):
        print("Track record = how often the model's favourite really won in these leagues in recent seasons.")
    for lo, hi, name in reversed(CONFIDENCE_BANDS):
        band = sorted((e for e in entries if lo <= e[0] < hi), key=lambda e: -e[0])
        if not band:
            continue
        history = ""
        if len(hist_top):
            sel = (hist_top >= lo) & (hist_top < hi)
            if sel.sum() >= 15:
                history = (f"   track record: rated {hist_top[sel].mean():.0%} on average, "
                           f"won {hist_won[sel].mean():.0%} ({int(sel.sum())} matches)")
            else:
                history = "   track record: too few past matches"
        print(f"\n{name}  ({len(band)} match{'es' if len(band) != 1 else ''}){history}")
        for prob, pick, r in band:
            print(f"   {prob:>4.0%}  {pick:<30}[{r['league']}] {r['home']} vs {r['away']}" + (f"   {r['when']}" if r["when"] else ""))


def print_over_list(results, line, hist_p, hist_hit):
    """The matches ranked by the model's chance of 'over the line', with how often that has happened before."""
    need = int(line + 0.5)
    entries = sorted(((p_over(*r["lam"], line), r) for r in results.values()), key=lambda e: -e[0])
    print(f"\nOVER {line:g} GOALS LIST: the chance the model gives to {need} or more goals in the match (highest first).")
    if len(hist_p):
        print(f"Track record = how often {need}+ goals really happened in these leagues in recent seasons when the "
              f"model gave a similar chance ({hist_hit.mean():.0%} of all those matches had {need}+ goals).")
    hist_bin = np.minimum(np.floor(hist_p * 20).astype(int), 19) if len(hist_p) else np.array([], dtype=int)
    groups = {}
    for p, r in entries:
        groups.setdefault(min(int(np.floor(p * 20)), 19), []).append((p, r))
    for b in sorted(groups, reverse=True):
        band = groups[b]
        history = ""
        if len(hist_p):
            sel = hist_bin == b
            if sel.sum() >= 15:
                history = (f"   track record: rated {hist_p[sel].mean():.0%} on average, "
                           f"happened {hist_hit[sel].mean():.0%} ({int(sel.sum())} matches)")
            else:
                history = "   track record: too few past matches"
        print(f"\n{b * 5}-{b * 5 + 5}%  ({len(band)} match{'es' if len(band) != 1 else ''}){history}")
        for p, r in band:
            lam_h, lam_a = r["lam"]
            print(f"   {p:>4.0%}  expected goals {lam_h + lam_a:.1f}   [{r['league']}] {r['home']} vs {r['away']}"
                  + (f"   {r['when']}" if r["when"] else ""))


def print_stat_list(results, label, line, scope, min_chance, hist_mu, hist_act):
    """Matches (scope 'match') or teams (scope 'team') ranked by the chance of going over a line for one stat
    (shots, shots on target, corners or fouls), with the track record. Returns {fixture index: probabilities}."""
    si = [name for name, _, _ in STATS].index(label)
    word = label.lower()
    need = int(math.floor(line)) + 1
    who = "matches" if scope == "match" else "team-matches"
    mu_hist, act_hist = hist_mu[:, si, :], hist_act[:, si, :]
    ok = ~(np.isnan(mu_hist).any(axis=1) | np.isnan(act_hist).any(axis=1))
    mu_hist, act_hist = mu_hist[ok], act_hist[ok]
    if scope == "match":
        mu_h, act_h = mu_hist.sum(axis=1), act_hist.sum(axis=1)
    else:
        mu_h, act_h = mu_hist.ravel(), act_hist.ravel()
    have_history = len(mu_h) >= 50
    # real counts swing more than a Poisson allows: measure how much wider from the model's own past forecasts
    phi = max(1.0, float(((act_h - mu_h) ** 2).mean() / mu_h.mean())) if have_history else 1.3
    hist_p = np.array([count_over(m, phi, need) for m in mu_h]) if have_history else np.array([])
    hist_hit = (act_h >= need).astype(float) if have_history else np.array([])
    hist_bin = np.minimum(np.floor(hist_p * 20).astype(int), 19) if have_history else np.array([], dtype=int)
    track = make_tracker(hist_p, hist_hit, FIVE_POINT) if have_history else (lambda p: None)

    entries, probs_by_idx, no_data = [], {}, 0
    for idx in sorted(results):
        r = results[idx]
        mu_home, mu_away = r["stats"][si]
        if np.isnan(mu_home) or np.isnan(mu_away):
            no_data += 1
            continue
        if scope == "match":
            pr = count_over(mu_home + mu_away, phi, need)
            probs_by_idx[idx] = (pr,)
            entries.append((pr, f"expected {word} {mu_home + mu_away:.1f} ({mu_home:.1f}-{mu_away:.1f})", r))
        else:
            p_home, p_away = count_over(mu_home, phi, need), count_over(mu_away, phi, need)
            probs_by_idx[idx] = (p_home, p_away)
            entries.append((p_home, f"{r['home']} (home) expected {mu_home:.1f}", r))
            entries.append((p_away, f"{r['away']} (away) expected {mu_away:.1f}", r))

    if not entries:  # none of these leagues has this stat (for example your own results-only leagues)
        print(f"\n{label.upper()} OVER {line:g} LIST: skipped, there is no {word} data for these leagues.")
        return probs_by_idx, track
    print(f"\n{label.upper()} OVER {line:g} LIST: {'matches' if scope == 'match' else 'teams'} the model gives at least "
          f"{min_chance:.0%} for {need} or more {word} {'in the match' if scope == 'match' else 'in their match'} "
          f"(highest first).")
    if have_history:
        print(f"Track record = how often that really happened in these leagues in recent seasons when the model gave a "
              f"similar chance ({hist_hit.mean():.0%} of all those {who} had {need}+ {word}).")
        if hist_hit.mean() > 0.9:
            med = float(np.median(act_h))
            print(f"Note: {need}+ {word} happens almost every time, so this list says little. The typical figure is "
                  f"about {med:.0f}; try a line near it, for example --also \"{word}:{math.floor(med) + 0.5:g}"
                  f"{'' if scope == 'match' else ':team'}\".")
    else:
        print(f"(No {word} track record available for these leagues.)")
    shown = [e for e in entries if e[0] >= min_chance]
    groups = {}
    for pr, text, r in shown:
        groups.setdefault(min(int(np.floor(pr * 20)), 19), []).append((pr, text, r))
    for bnd in sorted(groups, reverse=True):
        band = groups[bnd]
        history = ""
        if have_history:
            sel = hist_bin == bnd
            if sel.sum() >= 15:
                history = (f"   track record: rated {hist_p[sel].mean():.0%} on average, "
                           f"happened {hist_hit[sel].mean():.0%} ({int(sel.sum())} {who})")
            else:
                history = "   track record: too few past matches"
        noun = "match" if scope == "match" else "team"
        plural = "" if len(band) == 1 else ("es" if scope == "match" else "s")
        print(f"\n{bnd * 5}-{bnd * 5 + 5}%  ({len(band)} {noun}{plural}){history}")
        for pr, text, r in band:
            print(f"   {pr:>4.0%}  {text:<46}[{r['league']}] {r['home']} vs {r['away']}" + (f"   {r['when']}" if r["when"] else ""))
    print(f"\n{len(shown)} of {len(entries)} {'matches' if scope == 'match' else 'teams'} listed "
          f"(the rest are below {min_chance:.0%})."
          + (f" {no_data} match(es) skipped: no {word} data for that league." if no_data else ""))
    return probs_by_idx, track


def build_picks(results, line, stat_probs, trackers, n_picks, pmin, pmax):
    """The best event for each match (mixed types), highest model chance first, no match used twice."""
    cands = []  # (chance, type, text, fixture index, history function, bookmakers' chance)
    for idx, r in results.items():
        p, mk = r["probs"], r["market"]
        lam_h, lam_a = r["lam"]
        home, away = r["home"], r["away"]
        side = 0 if p[0] >= p[2] else 2
        team = home if side == 0 else away
        cands.append((float(p[side]), "win", f"{team} to win", idx, trackers["win"], None if mk is None else float(mk[side])))
        cands.append((float(p[side] + p[1]), "double chance", f"{team} or draw", idx, trackers["dc"],
                      None if mk is None else float(mk[side] + mk[1])))
        cands.append((p_over(lam_h, lam_a, line), "goals", f"Over {line:g} goals", idx, trackers["over"], None))
        for (label, sline, scope), (probs_by_idx, track) in stat_probs.items():
            cp = probs_by_idx.get(idx)
            if cp is None:
                continue
            word = label.lower()
            if scope == "match":
                cands.append((float(cp[0]), f"{word} (match)", f"Over {sline:g} {word} in the match", idx, track, None))
            else:
                cands.append((float(cp[0]), f"{word} (team)", f"{home} over {sline:g} {word}", idx, track, None))
                cands.append((float(cp[1]), f"{word} (team)", f"{away} over {sline:g} {word}", idx, track, None))
    cands = sorted((c for c in cands if pmin <= c[0] <= pmax), key=lambda c: -c[0])
    cap = max(2, -(-n_picks // 2))  # no single type may fill more than about half of the picks
    used, per_kind, picks = set(), {}, []
    for chance, kind, text, idx, track, book in cands:
        if idx in used or per_kind.get(kind, 0) >= cap:
            continue
        used.add(idx)
        per_kind[kind] = per_kind.get(kind, 0) + 1
        picks.append({"chance": chance, "type": kind, "pick": text, "idx": idx,
                      "history": track(chance) if track else None, "bookmakers": book})
        if len(picks) >= n_picks:
            break
    return picks


def print_best_picks(results, picks, pmin, pmax):
    print("\nBEST PICKS OF THE DAY: the model's most likely events, one per match, mixed types (not advice to bet)")
    print(f"Only events with a model chance between {pmin:.0%} and {pmax:.0%} are used: above that the payout is tiny, "
          f"below it the pick is shaky.")
    if not picks:
        print("No event falls in that range today.")
        return
    print(f"\n{'#':>2}  {'Chance':>6}  {'Pick':<40}{'Match':<46}{'Kickoff':<22}History / bookmakers")
    for rank, pk in enumerate(picks, 1):
        r = results[pk["idx"]]
        notes = []
        if pk["history"]:
            rated, hit, n = pk["history"]
            notes.append(f"history: rated {rated:.0%}, happened {hit:.0%} ({n} matches)")
        if pk["bookmakers"] is not None:
            notes.append(f"bookmakers {pk['bookmakers']:.0%}")
        match = f"[{r['league']}] {r['home']} vs {r['away']}"
        print(f"{rank:>2}  {pk['chance']:>6.0%}  {pk['pick']:<40}{match:<46}{r['when']:<22}" + "; ".join(notes))
    print("\nSlips: every leg must win (the legs are different matches, so they are treated as independent).")
    for size in sorted({3, 5, len(picks)}):
        if 2 <= size <= len(picks):
            chance = float(np.prod([pk["chance"] for pk in picks[:size]]))
            print(f"  Top {size} picks together: {chance:.0%} chance of winning, fair odds {1 / chance:.2f}")
    print("\nReality check: these are the model's MOST LIKELY events, not guaranteed wins and not proven value. In "
          "testing the model did not beat bookmaker prices. Every leg carries the bookmaker's margin and a slip wins "
          "only if ALL legs win, so more legs means a lower chance of winning and a bigger built-in loss.")


# ------------------------------------------------------------------ fixtures (many matches)
SPLIT = re.compile(r"\s+vs\.?\s+|\s+v\s+|\s+[-\u2013\u2014]\s+|\s*,\s*", re.I)


def parse_fixture_file(path, default_league):
    """Reads lines like 'Arsenal vs Chelsea' or 'SP1: Barcelona vs Real Madrid'."""
    try:
        text = read_text_file(path)
    except OSError as e:
        raise DataError(f"Can't read {path}: {e}")
    fixtures, problems = [], []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        league = default_league
        m = re.match(r"^([A-Za-z][A-Za-z0-9]{1,5})\s*[:;]\s*(.+)$", line)
        if m and m.group(1).upper() in LEAGUES:
            league, line = m.group(1).upper(), m.group(2)
        parts = SPLIT.split(line, maxsplit=1)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            problems.append(f"line {lineno}: can't read '{raw.strip()}' (write it as: Home vs Away)")
            continue
        fixtures.append((league, parts[0].strip(), parts[1].strip(), "", None, ""))
    return fixtures, problems


TZ_LABELS = {"Africa/Dar_es_Salaam": "EAT", "Africa/Nairobi": "EAT", "Africa/Kampala": "EAT", "Africa/Addis_Ababa": "EAT",
             "Africa/Mogadishu": "EAT", "Africa/Lagos": "WAT", "Africa/Johannesburg": "SAST", "Africa/Harare": "CAT",
             "Africa/Lusaka": "CAT", "Europe/London": "UK", "Europe/Paris": "CET", "UTC": "UTC"}
FIXED_HOURS = {"UTC": 0, "Africa/Dar_es_Salaam": 3, "Africa/Nairobi": 3, "Africa/Kampala": 3, "Africa/Addis_Ababa": 3,
               "Africa/Mogadishu": 3, "Africa/Lagos": 1, "Africa/Johannesburg": 2, "Africa/Harare": 2, "Africa/Lusaka": 2}


def tz_label(name):
    return TZ_LABELS.get(name, name)


def _last_sunday(year, month):
    d = datetime.date(year, month, 31)  # March and October both have 31 days
    return d - datetime.timedelta(days=(d.weekday() + 1) % 7)


def _offset_hours(tz, day):
    """Hours east of UTC on a given date (only used if the computer has no time-zone database)."""
    if tz in FIXED_HOURS:
        return FIXED_HOURS[tz]
    if tz in ("Europe/London", "Europe/Paris"):  # summer time runs from the last Sunday of March to the last of October
        summer = _last_sunday(day.year, 3) <= day < _last_sunday(day.year, 10)
        return (0 if tz == "Europe/London" else 1) + (1 if summer else 0)
    raise KeyError(tz)


def check_tz(name):
    try:
        pd.Timestamp("2026-01-01 12:00").tz_localize(name)
        return True
    except Exception:
        return name in FIXED_HOURS or name in ("Europe/London", "Europe/Paris")


def to_local(dates, times, from_tz, to_tz):
    """Kickoff dates + times written in from_tz -> naive datetimes in to_tz (NaT where there is no usable time)."""
    text = dates.dt.strftime("%Y-%m-%d") + " " + times.astype(str).str.strip().str[:5]
    naive = pd.to_datetime(text, format="%Y-%m-%d %H:%M", errors="coerce")
    try:
        return naive.dt.tz_localize(from_tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert(to_tz).dt.tz_localize(None)
    except Exception:
        pass

    def convert(ts):
        if pd.isna(ts):
            return ts
        utc = ts - pd.Timedelta(hours=_offset_hours(from_tz, ts.date()))
        return utc + pd.Timedelta(hours=_offset_hours(to_tz, utc.date()))
    try:
        return naive.map(convert)
    except KeyError:
        raise DataError(f"The time zone {from_tz} or {to_tz} is not available on this computer. "
                        f"Try --tz UTC, or install the 'tzdata' package (pip install tzdata).")


def kickoff_texts(row_kick, row_date):
    """('Sun 13 Dec 15:30 EAT', '2026-12-13 15:30') for a kickoff, or just the date if the time is unknown."""
    if pd.notna(row_kick):
        return f"{row_kick:%a %d %b %H:%M} {tz_label(DISPLAY_TZ)}", f"{row_kick:%Y-%m-%d %H:%M}"
    return f"{row_date:%a %d %b}", f"{row_date:%Y-%m-%d}"


def standardise_columns(df):
    """Drop stray characters (like a byte-order mark) from the headers and map common spellings."""
    names = []
    for c in df.columns:
        c = str(c).replace("\ufeff", "").replace("\u00ef\u00bb\u00bf", "").strip()
        for standard, spellings in COLUMN_ALIASES.items():
            if c.lower() in spellings:
                c = standard
                break
        names.append(c)
    df.columns = names
    return df


def read_main_fixtures(default_league="E0"):
    """football-data.co.uk's fixtures.csv (22 main leagues): (frame or None, [problems])."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / "fixtures.csv"
    need = ["Date", "HomeTeam", "AwayTeam"]

    def parse(raw):
        text = decode_bytes(raw)
        fx = standardise_columns(pd.read_csv(io.StringIO(text), on_bad_lines="skip"))
        missing = [c for c in need if c not in fx.columns]
        if missing:
            start = text[:200].replace("\r", " ").replace("\n", " | ")
            raise ValueError(f"missing column(s) {', '.join(missing)}; columns found: "
                             f"{[str(c) for c in fx.columns][:12]}; the file starts with: {start!r}")
        return fx

    fx, problems = None, []
    for url in FIXTURES_URLS:
        try:
            raw = http_get(url)
            fx = parse(raw)
            path.write_bytes(raw)
            break
        except Exception as e:
            problems.append(f"{url}: {e}")
    if fx is None and path.exists():
        try:
            fx = parse(path.read_bytes())
            print("  could not get a usable fixtures file online - using the copy saved earlier")
        except Exception as e:
            problems.append(f"saved copy: {e}")
    if fx is None:
        return None, problems
    if "Div" not in fx.columns:
        print(f"  note: the fixtures file has no division column, so every match is treated as {default_league}")
        fx["Div"] = default_league
    fx = fx.dropna(subset=need + ["Div"]).copy()
    fx["Date"] = parse_dates(fx["Date"])
    fx = fx.dropna(subset=["Date"])
    fx["Div"] = fx["Div"].astype(str).str.strip().str.upper()
    fx["SrcTZ"] = SOURCE_TZ
    return fx, problems


def read_extra_fixtures():
    """football-data.co.uk's new_league_fixtures.csv (the 16 extra leagues): (frame or None, [problems])."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / "new_league_fixtures.csv"
    by_name = {v[0].lower(): code for code, v in EXTRA_COUNTRIES.items()}
    by_name.update(COUNTRY_SYNONYMS)

    def parse(raw):
        df = standardise_columns(pd.read_csv(io.StringIO(decode_bytes(raw)), on_bad_lines="skip"))
        missing = [c for c in ("Date", "HomeTeam", "AwayTeam") if c not in df.columns]
        if missing:
            raise ValueError(f"missing column(s) {', '.join(missing)}; columns found: {[str(c) for c in df.columns][:12]}")
        codes = None
        if "Div" in df.columns and df["Div"].astype(str).str.strip().str.upper().isin(list(EXTRA_COUNTRIES)).any():
            codes = df["Div"].astype(str).str.strip().str.upper()
        elif "Country" in df.columns:
            codes = df["Country"].astype(str).str.strip().str.lower().map(by_name)
        if codes is None or not codes.isin(list(EXTRA_COUNTRIES)).any():
            raise ValueError("cannot tell which league each match belongs to (no usable Country column)")
        df = df.copy()
        df["Div"] = codes
        df = df[df["Div"].isin(list(EXTRA_COUNTRIES))].copy()
        df["Date"] = parse_extra_dates(df["Date"])
        df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
        if "Time" not in df.columns:
            df["Time"] = ""
        df["SrcTZ"] = EXTRA_SOURCE_TZ or SOURCE_TZ
        return df

    problems = []
    for url in EXTRA_FIXTURES_URLS:
        try:
            raw = http_get(url)
            df = parse(raw)
            path.write_bytes(raw)
            return df, problems
        except Exception as e:
            problems.append(f"{url}: {e}")
    if path.exists():
        try:
            df = parse(path.read_bytes())
            print("  could not get the extra-leagues fixtures file online - using the copy saved earlier")
            return df, problems
        except Exception as e:
            problems.append(f"saved copy: {e}")
    return None, problems


def load_site_fixtures(date=None, leagues=None, default_league="E0"):
    """Upcoming matches from football-data.co.uk's fixtures files: the main leagues and the 16 extra leagues."""
    want_main = not leagues or any(c in MAIN_LEAGUES for c in leagues)
    want_extra = not leagues or any(c in EXTRA_LEAGUES for c in leagues)
    frames, problems = [], []
    if want_main:
        fx_main, found = read_main_fixtures(default_league)
        if fx_main is not None:
            frames.append(fx_main)
        else:
            problems.append("main leagues: " + "; ".join(found))
    if want_extra:
        fx_extra, found = read_extra_fixtures()
        if fx_extra is not None:
            frames.append(fx_extra)
        elif leagues:  # only complain when you asked for extra leagues
            problems.append("extra leagues: " + "; ".join(found))
    if not frames:
        raise DataError("Couldn't read the fixtures files:\n  " + "\n  ".join(problems)
                        + "\nUse your own fixtures.txt instead (the format is at the top of the script).")
    for line in problems:
        print(f"  note: could not read the fixtures file for the {line}")
    fx = pd.concat(frames, ignore_index=True, sort=False)
    fx = fx[fx["Div"].isin(LEAGUES)]
    if leagues:
        fx = fx[fx["Div"].isin(leagues)]
    if fx.empty:
        raise DataError("The fixtures files have no matches for those leagues.")
    fx = fx.copy()
    if "Time" not in fx.columns:
        fx["Time"] = ""
    fx["SrcTZ"] = fx["SrcTZ"].fillna(SOURCE_TZ)
    kicks = pd.Series(pd.NaT, index=fx.index, dtype="datetime64[ns]")
    for tz, group in fx.groupby("SrcTZ"):
        kicks.loc[group.index] = to_local(group["Date"], group["Time"], tz, DISPLAY_TZ)
    fx["LocalKick"] = kicks
    fx["LocalDate"] = fx["LocalKick"].dt.normalize().fillna(fx["Date"])
    span = f"{fx['LocalDate'].min():%Y-%m-%d} to {fx['LocalDate'].max():%Y-%m-%d}"
    if date:
        fx = fx[fx["LocalDate"].dt.date == date]
        if fx.empty:
            raise DataError(f"No fixtures on {date} in the file (it covers {span}).")
    print(f"  fixtures file covers {span}; {len(fx)} match(es) selected (kickoff times in {tz_label(DISPLAY_TZ)})")
    fx = fx.sort_values(["LocalDate", "LocalKick"], kind="stable")
    fx = add_market_probs(fx)  # the bookmakers' odds in the file -> probabilities with the margin removed
    out = []
    for r in fx.to_dict("records"):
        when, iso = kickoff_texts(r["LocalKick"], r["LocalDate"])
        market = np.array([r["mH"], r["mD"], r["mA"]], dtype=float)
        out.append((r["Div"], str(r["HomeTeam"]).strip(), str(r["AwayTeam"]).strip(), when,
                    None if np.isnan(market).any() else market, iso))
    return out


def run_fixtures(fixtures, n, shrink, shots_weight, stat_shrink, kind, stat_kind, csv_path=None, brief=False,
                 line=GOALS_LINE, stat_lists=None, min_chance=0.5, n_picks=6, pick_min=0.75, pick_max=0.97):
    if stat_lists is None:
        stat_lists = [("Corners", CORNER_LINE, "match"), ("Shots", SHOTS_LINE, "match")]
    by_league = {}
    for idx, fx in enumerate(fixtures):
        by_league.setdefault(fx[0], []).append((idx, fx))
    results, problems, stat_probs = {}, [], {}
    hist = {k: [] for k in ("top", "won", "over_p", "over_hit", "dc_p", "dc_hit", "stat_mu", "stat_act")}
    picks = []
    for league, items in sorted(by_league.items()):
        try:
            df = load_data(league)
        except DataError as e:
            problems += [f"[{league}] {h} vs {a}: {e}" for _, (_, h, a, _, _, _) in items]
            continue
        models, coef = build_models(df, n, shrink, shots_weight)
        try:
            for key, arr in track_record(df, kind, stat_kind, n, shrink, shots_weight, line, stat_shrink).items():
                hist[key].append(arr)
        except Exception as e:  # the track record is a bonus: never let it stop the predictions
            print(f"  (no track record for {league}: {e})")
        teams = active_teams(df)
        for idx, (_, home_in, away_in, when, market, iso) in items:
            try:
                home, away = resolve_team(home_in, teams), resolve_team(away_in, teams)
                if home == away:
                    raise ValueError("same team twice")
                for t in (home, away):
                    if not models[kind].ready(t):
                        raise ValueError(f"not enough recent matches for {t} in the data")
            except ValueError as e:
                problems.append(f"[{league}] {home_in} vs {away_in}: {e}")
                continue
            res = forecast_match(models, kind, home, away, stat_shrink, stat_kind)
            res.update(league=league, home=home, away=away, when=when, market=market, iso=iso)
            results[idx] = res

    if results and any(r["when"] for r in results.values()):
        print(f"Kickoff times are shown in {tz_label(DISPLAY_TZ)} ({DISPLAY_TZ}).")
    if results and not brief:
        print(f"Predictions for {len(results)} match(es). Pairs are home-away. "
              f"Goal model '{kind}', shots / corners / fouls model '{stat_kind}'.\n")
    for idx in sorted(results):
        if brief:
            break
        r = results[idx]
        p, (lam_h, lam_a) = r["probs"], r["lam"]
        grid = score_grid(lam_h, lam_a)
        i, j = np.unravel_index(np.argmax(grid), grid.shape)
        when = f"   ({r['when']})" if r["when"] else ""
        print(f"[{r['league']}] {r['home']} vs {r['away']}{when}")
        print(f"     Home {p[0]:.0%}  Draw {p[1]:.0%}  Away {p[2]:.0%}   most likely score {i}-{j}")
        if r["market"] is not None:
            mk = r["market"]
            gap = np.abs(p - mk).max()
            print(f"     Bookmakers: Home {mk[0]:.0%}  Draw {mk[1]:.0%}  Away {mk[2]:.0%}"
                  + (f"   <- model and bookmakers differ by {gap * 100:.0f} points" if gap >= 0.10 else ""))
        parts = [f"goals {lam_h:.1f}-{lam_a:.1f}", f"over {line:g} goals {p_over(lam_h, lam_a, line):.0%}"]
        for (label, _, _), (h, a) in zip(STATS, r["stats"]):
            if not (np.isnan(h) or np.isnan(a)):
                parts.append(f"{label.lower()} {h:.1f}-{a:.1f}")
        print("     " + " | ".join(parts) + "\n")
    if results and not brief:
        print("These are averages: a single match can land well away from them. "
              "Run the backtest to see the typical miss.")
        if any(r["market"] is not None for r in results.values()):
            print("Bookmakers = the odds in the fixtures file with their margin removed. Where they and the model "
                  "disagree, the bookmakers have usually been right (see the paper betting test).")
    if results:
        pooled = {k: (np.concatenate(v) if v else (np.zeros((0, len(STATS), 2)) if k.startswith("stat") else np.array([])))
                  for k, v in hist.items()}
        print_confidence_list(results, pooled["top"], pooled["won"])
        print_over_list(results, line, pooled["over_p"], pooled["over_hit"])
        for label, sline, scope in stat_lists:
            stat_probs[(label, sline, scope)] = print_stat_list(results, label, sline, scope, min_chance,
                                                                pooled["stat_mu"], pooled["stat_act"])
        if n_picks > 0:
            trackers = {"win": make_tracker(pooled["top"], pooled["won"], [(lo, hi) for lo, hi, _ in CONFIDENCE_BANDS]),
                        "dc": make_tracker(pooled["dc_p"], pooled["dc_hit"], FIVE_POINT),
                        "over": make_tracker(pooled["over_p"], pooled["over_hit"], FIVE_POINT)}
            picks = build_picks(results, line, stat_probs, trackers, n_picks, pick_min, pick_max)
            print_best_picks(results, picks, pick_min, pick_max)
    if problems:
        print("\nCould not predict:")
        for problem in problems:  # (not `line`: that name is the goals line used when writing the CSV)
            print("  " + problem)

    if csv_path and results:
        rows = []
        for idx in sorted(results):
            r = results[idx]
            (lam_h, lam_a), p = r["lam"], r["probs"]
            grid = score_grid(lam_h, lam_a)
            i, j = np.unravel_index(np.argmax(grid), grid.shape)
            k = int(np.argmax(p))
            row = {"league": r["league"], "home": r["home"], "away": r["away"], "kickoff": r["when"],
                   "kickoff_local": r["iso"],
                   "p_home_win": round(p[0], 4), "p_draw": round(p[1], 4), "p_away_win": round(p[2], 4),
                   "favourite": ("home win", "draw", "away win")[k], "favourite_probability": round(float(p[k]), 4),
                   "most_likely_score": f"{i}-{j}",
                   "goals_home": round(lam_h, 2), "goals_away": round(lam_a, 2),
                   f"p_over_{line:g}".replace(".", "_"): round(p_over(lam_h, lam_a, line), 4)}
            for (label, sline, scope), (probs_by_idx, _track) in stat_probs.items():
                cp = probs_by_idx.get(idx)
                slug = label.lower().replace(" ", "_")
                tag = f"{sline:g}".replace(".", "_")
                if scope == "match":
                    row[f"p_{slug}_total_over_{tag}"] = None if cp is None else round(cp[0], 4)
                else:
                    row[f"p_{slug}_home_over_{tag}"] = None if cp is None else round(cp[0], 4)
                    row[f"p_{slug}_away_over_{tag}"] = None if cp is None else round(cp[1], 4)
            mk = r["market"]
            row.update({"market_home": None if mk is None else round(float(mk[0]), 4),
                        "market_draw": None if mk is None else round(float(mk[1]), 4),
                        "market_away": None if mk is None else round(float(mk[2]), 4)})
            for (label, _, _), (h, a) in zip(STATS, r["stats"]):
                key = label.lower().replace(" ", "_")
                row[f"{key}_home"] = None if np.isnan(h) else round(h, 2)
                row[f"{key}_away"] = None if np.isnan(a) else round(a, 2)
            rows.append(row)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"\nSaved {len(rows)} prediction(s) to {csv_path}")
        if picks:
            picks_path = Path(csv_path).with_name(Path(csv_path).stem + "_picks.csv")
            pick_rows = []
            for rank, pk in enumerate(picks, 1):
                r = results[pk["idx"]]
                hist_ = pk["history"]
                pick_rows.append({"rank": rank, "league": r["league"], "home": r["home"], "away": r["away"],
                                  "kickoff": r["when"], "kickoff_local": r["iso"], "pick": pk["pick"], "type": pk["type"],
                                  "chance": round(pk["chance"], 4),
                                  "history_rated": None if not hist_ else round(hist_[0], 4),
                                  "history_happened": None if not hist_ else round(hist_[1], 4),
                                  "history_matches": None if not hist_ else hist_[2],
                                  "bookmakers_chance": None if pk["bookmakers"] is None else round(pk["bookmakers"], 4)})
            pd.DataFrame(pick_rows).to_csv(picks_path, index=False)
            print(f"Saved {len(pick_rows)} best pick(s) to {picks_path}")
    if not results:
        raise DataError("No predictions could be made.")


def print_leagues():
    refresh_custom_leagues()
    print(f"{len(MAIN_LEAGUES)} main leagues (11 countries) and {len(EXTRA_LEAGUES)} extra leagues (one division per "
          f"country) work with this script, plus any league you add yourself.")
    print("Use the code with --league or in fixtures.txt:\n")
    print("Main leagues (results, odds and match stats):")
    for code, name in MAIN_LEAGUES.items():
        print(f"  {code:<5}{name}")
    print("\nExtra leagues (results and odds only: no shots / corners / fouls forecasts. Type their upcoming matches "
          "in fixtures.txt, e.g. 'BRA: Home vs Away'):")
    for code, name in EXTRA_LEAGUES.items():
        print(f"  {code:<5}{name}")
    if CUSTOM_LEAGUES:
        print("\nYour own leagues (from the custom_leagues folder; goal-based predictions unless the file also has "
              "odds or match stats):")
        for code, name in CUSTOM_LEAGUES.items():
            print(f"  {code:<5}{name}")
    else:
        print("\nYour own leagues: none yet. Add any league, from any source, with a CODE.csv file in the "
              "custom_leagues folder, or download one with the fetch command (see the top of this script).")
    print("\nHow much shots / corners / fouls data exists varies by league; the script skips what is missing.")


# ------------------------------------------------------------------ main
def parse_day(text, ap, option):
    try:
        return datetime.date.today() if text.lower() == "today" else datetime.date.fromisoformat(text)
    except ValueError:
        ap.error(f"{option} must look like 2026-12-13 (or 'today')")


def main():
    global DISPLAY_TZ, SOURCE_TZ, EXTRA_SOURCE_TZ
    ap = argparse.ArgumentParser(description="Simple recent-form football predictor")
    ap.add_argument("command", choices=["backtest", "review", "predict", "fixtures", "leagues", "find", "fetch"])
    ap.add_argument("items", nargs="*", help="predict: home team, then away team. fixtures: path of your fixtures file")
    ap.add_argument("--league", default="E0", help="football-data.co.uk league code (default E0)")
    ap.add_argument("--model", choices=MODELS, default="rating", help="goal model used for predictions (default rating)")
    ap.add_argument("--stat-model", choices=STAT_MODELS, default="rating",
                    help="model for shots / corners / fouls forecasts (default rating)")
    ap.add_argument("--n", type=int, default=N_MATCHES, help="previous matches per team (default 10)")
    ap.add_argument("--shrink", type=float, default=SHRINK, help="goal form blend with league average (default 10)")
    ap.add_argument("--shots-weight", type=float, default=SHOTS_WEIGHT,
                    help="share of goal form taken from shots, 0 to 1 (default 0 = goals only)")
    ap.add_argument("--stat-shrink", type=float, default=STAT_SHRINK,
                    help="blend with league average for shots/corners/fouls (default 5)")
    ap.add_argument("--auto", action="store_true", help="fixtures: use football-data.co.uk's fixtures file")
    ap.add_argument("--tz", default=DISPLAY_TZ,
                    help="time zone for kickoff times (default Africa/Dar_es_Salaam = East Africa Time)")
    ap.add_argument("--source-tz", default=SOURCE_TZ,
                    help="time zone of the times in football-data's fixtures file (default Europe/London)")
    ap.add_argument("--extra-source-tz", default=None,
                    help="time zone of the times in the extra-leagues fixtures file (default: same as --source-tz)")
    ap.add_argument("--custom", action="store_true",
                    help="fixtures: use the upcoming matches saved for your own leagues (see the fetch command)")
    ap.add_argument("--key", help="find / fetch: your API-Football key (or set API_FOOTBALL_KEY)")
    ap.add_argument("--country", help="find: country name in English, e.g. Tanzania")
    ap.add_argument("--search", help="find: part of a league name")
    ap.add_argument("--cups", action="store_true", help="find: also list cups")
    ap.add_argument("--code", help="fetch: the code you want for this league, e.g. TZA")
    ap.add_argument("--league-id", type=int, help="fetch: the league id shown by the find command")
    ap.add_argument("--seasons", help="fetch: seasons to download, e.g. 2023,2024,2025 (default: the last four years)")
    ap.add_argument("--timezone", help="fetch: show kickoff times in this time zone, e.g. Africa/Dar_es_Salaam (default UTC)")
    ap.add_argument("--date", help="fixtures --auto / review: this day only (YYYY-MM-DD or 'today')")
    ap.add_argument("--from", dest="date_from", help="review: first day of the range (YYYY-MM-DD)")
    ap.add_argument("--to", dest="date_to", help="review: last day of the range (YYYY-MM-DD)")
    ap.add_argument("--leagues", help="fixtures --auto / review: league codes, e.g. E0,SP1,D1")
    ap.add_argument("--csv", help="fixtures: also save the predictions to this CSV file")
    ap.add_argument("--brief", action="store_true", help="fixtures: print only the lists")
    ap.add_argument("--line", type=float, default=GOALS_LINE,
                    help="fixtures: goals line for the over list, e.g. 1.5 (default), 2.5")
    ap.add_argument("--corner-line", type=float, default=CORNER_LINE,
                    help="fixtures: corners line for the corners list, e.g. 6 (default), 9.5")
    ap.add_argument("--corner-scope", choices=("match", "team"), default="match",
                    help="fixtures: corners line applies to the whole match (default) or to each team")
    ap.add_argument("--shots-line", type=float, default=SHOTS_LINE,
                    help="fixtures: shots line for the shots list, e.g. 20 (default), 24.5")
    ap.add_argument("--shots-scope", choices=("match", "team"), default="match",
                    help="fixtures: shots line applies to the whole match (default) or to each team")
    ap.add_argument("--also", action="append", default=[], metavar="STAT:LINE[:SCOPE]",
                    help='fixtures: one more list, e.g. "fouls:24.5" or "shots on target:8.5:team" (can be repeated)')
    ap.add_argument("--picks", type=int, default=6,
                    help="fixtures: how many 'best picks of the day' to show at the end (default 6, 0 = none)")
    ap.add_argument("--pick-min", type=float, default=0.75, help="fixtures: lowest model chance a pick may have (default 0.75)")
    ap.add_argument("--pick-max", type=float, default=0.97,
                    help="fixtures: highest model chance a pick may have (default 0.97: above that the payout is tiny)")
    ap.add_argument("--min-chance", "--corner-min", dest="min_chance", type=float, default=0.5,
                    help="fixtures: only list matches/teams with at least this chance of going over (default 0.5)")
    args = ap.parse_args()

    for flag, value in (("--tz", args.tz), ("--source-tz", args.source_tz), ("--extra-source-tz", args.extra_source_tz or SOURCE_TZ)):
        if not check_tz(value):
            ap.error(f"{flag}: unknown time zone '{value}'. Examples: Africa/Dar_es_Salaam, Africa/Nairobi, UTC, Europe/London")
    DISPLAY_TZ, SOURCE_TZ, EXTRA_SOURCE_TZ = args.tz, args.source_tz, args.extra_source_tz
    refresh_custom_leagues()
    args.league = args.league.upper()
    if args.command not in ("leagues", "find", "fetch") and args.league not in LEAGUES:
        ap.error(f"unknown league code '{args.league}'. Run: python form_predictor.py leagues")
    if not 0 <= args.shots_weight <= 1:
        ap.error("--shots-weight must be between 0 and 1")
    if not (0.5 <= args.line <= 6.5 and (args.line - 0.5) % 1 == 0):
        ap.error("--line must be a half-goal line: 0.5, 1.5, 2.5, 3.5 ...")
    if not 0 <= args.corner_line <= 30:
        ap.error("--corner-line must be between 0 and 30")
    if not 0 <= args.shots_line <= 60:
        ap.error("--shots-line must be between 0 and 60")
    if not 0 <= args.min_chance <= 1:
        ap.error("--min-chance must be between 0 and 1")
    if not 0 <= args.picks <= 30:
        ap.error("--picks must be between 0 and 30")
    if not 0 <= args.pick_min < args.pick_max <= 1:
        ap.error("--pick-min must be lower than --pick-max, both between 0 and 1")
    stat_lists = [("Corners", args.corner_line, args.corner_scope), ("Shots", args.shots_line, args.shots_scope)]
    names = {label.lower(): label for label, _, _ in STATS}
    for text in args.also:
        parts = [x.strip() for x in text.split(":")]
        try:
            line_ = float(parts[1])
        except (IndexError, ValueError):
            line_ = None
        scope_ = parts[2].lower() if len(parts) == 3 else "match"
        if (len(parts) not in (2, 3) or parts[0].lower() not in names or line_ is None
                or not 0 <= line_ <= 60 or scope_ not in ("match", "team")):
            ap.error(f'--also needs STAT:LINE or STAT:LINE:SCOPE, for example "fouls:24.5" or '
                     f'"shots on target:8.5:team" (stats: {", ".join(names)}; scope: match or team)')
        stat_lists.append((names[parts[0].lower()], line_, scope_))
    if args.command == "predict" and len(args.items) != 2:
        ap.error('predict needs two team names, e.g. predict "Arsenal" "Chelsea"')
    if args.command == "fixtures" and (not (args.auto or args.custom or args.items) or len(args.items) > 1):
        ap.error("fixtures needs at least one of: the path of a fixtures file, --auto, or --custom "
                 "(they can be combined)")
    seasons = None
    if args.command == "fetch":
        this_year = datetime.date.today().year
        try:
            seasons = [int(x) for x in args.seasons.split(",") if x.strip()] if args.seasons else \
                list(range(this_year - 3, this_year + 1))
        except ValueError:
            ap.error("--seasons must be years separated by commas, e.g. 2023,2024,2025")
    date = parse_day(args.date, ap, "--date") if args.date else None
    date_from = parse_day(args.date_from, ap, "--from") if args.date_from else None
    date_to = parse_day(args.date_to, ap, "--to") if args.date_to else None
    if args.command == "review" and date and (date_from or date_to):
        ap.error("use either --date or --from/--to, not both")
    if date_from and date_to and date_from > date_to:
        ap.error("--from must not be later than --to")
    codes = None
    if args.leagues:
        codes = [c.strip().upper() for c in args.leagues.split(",") if c.strip()]
        bad = [c for c in codes if c not in LEAGUES]
        if bad:
            ap.error(f"unknown league code(s): {', '.join(bad)}. Run: python form_predictor.py leagues")

    try:
        if args.command == "leagues":
            print_leagues()
        elif args.command == "find":
            cmd_find(args.key, args.country, args.search, args.cups)
        elif args.command == "fetch":
            print(f"Downloading league {args.league_id} for {args.code}...")
            cmd_fetch(args.key, args.code, args.league_id, seasons, args.timezone)
        elif args.command == "review":
            if date:
                start, end = date, date
            elif date_from or date_to:
                start = date_from or date_to - datetime.timedelta(days=6)
                end = date_to or datetime.date.today()
            else:
                start = end = None
            leagues = codes or cached_leagues() or [args.league]
            print(f"Reviewing: {', '.join(leagues)}\n")
            review(leagues, start, end, args.n, args.shrink, args.shots_weight, args.stat_shrink,
                   args.model, args.stat_model)
        elif args.command == "fixtures":
            fixtures, notes = [], []
            auto_codes = [c for c in codes if c in MAIN_LEAGUES or c in EXTRA_LEAGUES] if codes else None
            custom_codes = [c for c in codes if c in CUSTOM_LEAGUES] if codes else None
            if args.auto and (codes is None or auto_codes):
                print("Loading fixtures...")
                try:
                    fixtures += load_site_fixtures(date, auto_codes, args.league)
                except DataError as e:
                    notes.append(str(e))
            if args.custom and (codes is None or custom_codes):
                print("Loading the saved upcoming matches of your own leagues...")
                try:
                    fixtures += load_custom_fixtures(date, custom_codes)
                except DataError as e:
                    notes.append(str(e))
            if args.items:
                parsed, problems = parse_fixture_file(args.items[0], args.league)
                for line in problems:
                    print(f"  {line}")
                fixtures += parsed
                if not parsed:
                    notes.append("No fixtures found in that file.")
            if not fixtures:
                raise DataError("\n".join(notes) or "No fixtures found.")
            for note in notes:
                print(f"  note: {note}")
            print(f"  {len(fixtures)} match(es) selected\n")
            run_fixtures(fixtures, args.n, args.shrink, args.shots_weight, args.stat_shrink,
                         args.model, args.stat_model, args.csv, args.brief, args.line,
                         stat_lists, args.min_chance, args.picks, args.pick_min, args.pick_max)
        else:
            df = load_data(args.league)
            if args.command == "backtest":
                backtest(df, args.n, args.shrink, args.shots_weight, args.stat_shrink, args.model)
            else:
                predict(df, args.n, args.shrink, args.shots_weight, args.stat_shrink, args.model, args.stat_model,
                        args.items[0], args.items[1])
    except DataError as e:
        sys.exit(str(e))


refresh_custom_leagues()  # your own leagues (custom_leagues folder) are known as soon as the module is imported

if __name__ == "__main__":
    main()
