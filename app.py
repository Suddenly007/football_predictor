"""
Football Prediction System - Streamlit front end for form_predictor.py

Put this file (app.py) and form_predictor.py in the same folder, then run:
    streamlit run app.py
On Streamlit Cloud also add a requirements.txt containing:  streamlit, pandas, numpy
"""
from __future__ import annotations

import contextlib
import io
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "form_predictor.py"
CACHE_DIR = ROOT / "football_data_cache"
CUSTOM_DIR = ROOT / "custom_leagues"

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="wide")
ss = st.session_state

# Used when form_predictor.py cannot be imported to read its own league list.
FALLBACK_MAIN = {
    "E0": "England - Premier League", "E1": "England - Championship", "E2": "England - League One",
    "E3": "England - League Two", "EC": "England - National League",
    "SC0": "Scotland - Premiership", "SC1": "Scotland - Championship", "SC2": "Scotland - League One",
    "SC3": "Scotland - League Two", "D1": "Germany - Bundesliga", "D2": "Germany - 2. Bundesliga",
    "I1": "Italy - Serie A", "I2": "Italy - Serie B", "SP1": "Spain - La Liga", "SP2": "Spain - La Liga 2",
    "F1": "France - Ligue 1", "F2": "France - Ligue 2", "N1": "Netherlands - Eredivisie",
    "B1": "Belgium - Pro League", "P1": "Portugal - Primeira Liga", "T1": "Turkey - Super Lig",
    "G1": "Greece - Super League",
}
FALLBACK_EXTRA = {
    "ARG": "Argentina - Primera Division", "AUT": "Austria - Bundesliga", "BRA": "Brazil - Serie A",
    "CHN": "China - Super League", "DNK": "Denmark - Superliga", "FIN": "Finland - Veikkausliiga",
    "IRL": "Ireland - Premier Division", "JPN": "Japan - J1 League", "MEX": "Mexico - Liga MX",
    "NOR": "Norway - Eliteserien", "POL": "Poland - Ekstraklasa", "ROU": "Romania - Liga I",
    "RUS": "Russia - Premier League", "SWE": "Sweden - Allsvenskan", "SWZ": "Switzerland - Super League",
    "USA": "USA - MLS",
}
TOP5 = ["E0", "SP1", "D1", "I1", "F1"]
STAT_LABELS = {"shots": "shots", "shots_on_target": "shots on target", "corners": "corners", "fouls": "fouls"}
STAT_TITLES = [("Shots", "shots"), ("Shots on target", "shots_on_target"), ("Corners", "corners"), ("Fouls", "fouls")]

TZ_DEFAULT = "East Africa Time (Tanzania, Kenya, Uganda)"
TZ_CHOICES = {
    TZ_DEFAULT: "Africa/Dar_es_Salaam",
    "Central Africa Time (Zambia, Zimbabwe, Malawi)": "Africa/Harare",
    "South Africa": "Africa/Johannesburg",
    "West Africa Time (Nigeria)": "Africa/Lagos",
    "UK time": "Europe/London",
    "Central European Time": "Europe/Paris",
    "UTC": "UTC",
}

SRC_AUTO = "Automatic: football-data.co.uk fixtures file"
SRC_CUSTOM = "My own leagues: saved upcoming matches"
SRC_MANUAL = "My own list of matches"

DISCLAIMER = ("Research and model-evaluation tool. Predictions are estimates, not guarantees, and in testing the model "
              "did not beat bookmaker prices. Past performance does not establish future accuracy. "
              "Only gamble with money you can afford to lose.")


# ====================================================================== plumbing
@st.cache_resource(show_spinner=False)
def get_fp():
    """form_predictor.py as a module (for its league list and team names), or None if it cannot be imported."""
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import form_predictor as fp
        fp.CACHE_DIR = CACHE_DIR  # always use the same data folders as the command-line runs
        fp.CUSTOM_DIR = CUSTOM_DIR
        return fp
    except Exception:
        return None


def builtin_lists():
    fp = get_fp()
    main, extra = dict(FALLBACK_MAIN), dict(FALLBACK_EXTRA)
    if fp is not None:
        if hasattr(fp, "MAIN_LEAGUES"):
            main = dict(fp.MAIN_LEAGUES)
            extra = dict(getattr(fp, "EXTRA_LEAGUES", extra))
        elif hasattr(fp, "LEAGUES"):
            main = dict(fp.LEAGUES)
    return main, extra


def custom_league_names() -> dict:
    """Leagues you added yourself (any CODE.csv in the custom_leagues folder), as {code: label}."""
    main, extra = builtin_lists()
    found = {}
    if CUSTOM_DIR.exists():
        for path in sorted(CUSTOM_DIR.glob("*.csv")):
            if path.stem.lower().endswith("_fixtures") or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{1,5}", path.stem):
                continue
            code = path.stem.upper()
            if code in main or code in extra:
                continue
            name = "your own data"
            try:
                head = pd.read_csv(path, nrows=1, sep=None, engine="python")
                head.columns = [str(c).strip().lower() for c in head.columns]
                if "league" in head.columns and str(head["league"].iloc[0]).strip() not in ("", "nan"):
                    name = str(head["league"].iloc[0]).strip()
            except Exception:
                pass
            found[code] = name
    return found


def league_lists():
    """(main leagues, every other league: the 16 extra ones plus the ones you added)."""
    main, extra = builtin_lists()
    extra = {**extra, **custom_league_names()}
    return main, extra


def league_label(code: str) -> str:
    main, extra = league_lists()
    return f"{code} - {({**main, **extra}).get(code, code)}"


@st.cache_data(ttl=3600, show_spinner="Loading the team list (downloads data the first time)...")
def _load_teams(league: str):
    fp = get_fp()
    if fp is None:
        raise RuntimeError("form_predictor.py could not be imported")
    with contextlib.redirect_stdout(io.StringIO()):
        df = fp.load_data(league)
        return list(fp.active_teams(df))


def get_teams(league: str):
    """Team names for a league, or None if they cannot be loaded (failures are not cached)."""
    try:
        return _load_teams(league)
    except Exception:
        return None


def run_cli(args, timeout=1800, live=None, env_extra=None):
    """Run form_predictor.py with the given arguments, showing its progress in `live`.
    Returns (return code, everything it printed)."""
    if not SCRIPT.exists():
        return 127, f"form_predictor.py was not found next to app.py ({SCRIPT})."
    cmd = [sys.executable, "-u", str(SCRIPT), *[str(a) for a in args]]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **(env_extra or {})}
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", bufsize=1, env=env)
    lines: queue.Queue = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    got, start, finished = [], time.time(), False
    while not finished:
        changed = False
        try:
            item = lines.get(timeout=0.3)
            if item is None:
                finished = True
            else:
                got.append(item)
                changed = True
        except queue.Empty:
            pass
        if live is not None and changed:
            recent = [x for x in "".join(got[-40:]).splitlines() if x.strip()][-6:]
            live.code("\n".join(recent) or " ", language=None)
        if time.time() - start > timeout:
            proc.kill()
            got.append(f"\n[Stopped: it took longer than {timeout // 60} minutes.]\n")
            break
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    return (proc.returncode if proc.returncode is not None else 1), "".join(got)


def explain_failure(out: str):
    """A hint when the failure is just a form_predictor.py that is older than this app."""
    if "unrecognized arguments" in out or "invalid choice" in out:
        st.warning("This looks like an older form_predictor.py than this app expects. "
                   "Upload the newest form_predictor.py next to app.py (the two files go together).")


def show_df(df: pd.DataFrame, **kwargs):
    """st.dataframe that works on old and new Streamlit versions."""
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


def csv_button(df: pd.DataFrame, label: str, file_name: str, key: str):
    st.download_button(label, data=df.to_csv(index=False).encode("utf-8"), file_name=file_name,
                       mime="text/csv", key=key)


def cached_league_codes():
    """League codes whose data is already downloaded (these are quick to use)."""
    main, extra = league_lists()
    found = []
    if CACHE_DIR.exists():
        for path in CACHE_DIR.glob("*.csv"):
            m = re.match(r"^([A-Z0-9]+)_(\d{4}|extra)\.csv$", path.name)
            if m and m.group(1) in {**main, **extra} and m.group(1) not in found:
                found.append(m.group(1))
    return found


def decode_upload(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def save_uploaded_league(code: str, raw: bytes):
    """Check an uploaded results file and store it as custom_leagues/CODE.csv. Returns (ok, message)."""
    code = code.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]{1,5}", code):
        return False, "The code must be 2 to 6 letters or digits and start with a letter, for example TZA."
    main, extra = builtin_lists()
    if code in main or code in extra:
        return False, f"{code} is already used by a built-in league. Choose another code (for example {code}X)."
    detail = ""
    fp = get_fp()
    if fp is not None and hasattr(fp, "read_custom_csv"):
        try:
            df = fp.read_custom_csv(decode_upload(raw))
        except Exception as e:
            return False, f"This file cannot be used: {e}"
        detail = (f" {len(df)} matches, {df['HomeTeam'].nunique()} teams, "
                  f"{df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d}.")
        if len(df) < 150:
            detail += " That is not much history, so predictions will be rough."
    CUSTOM_DIR.mkdir(exist_ok=True)
    (CUSTOM_DIR / f"{code}.csv").write_bytes(raw)
    _load_teams.clear()
    return True, f"Saved as {code}.{detail} You can now pick {code} in every tool."


FIND_RE = re.compile(r"^\s*id (\d+) \| (\w+) \| (.+) \| seasons (.+)$")


def parse_find(out: str) -> list:
    rows = []
    for line in out.splitlines():
        m = FIND_RE.match(line)
        if m:
            rows.append({"id": int(m.group(1)), "type": m.group(2), "label": m.group(3), "seasons": m.group(4)})
    return rows


def rerun():
    try:
        st.rerun()
    except AttributeError:  # very old Streamlit
        st.experimental_rerun()


# ====================================================================== reading the script's text output
SECTION_RE = re.compile(r"^(?:[A-Z][A-Z0-9. ]* LIST|BEST PICKS OF THE DAY):", re.M)
MODEL_ROW_RE = re.compile(r"^(?P<label>\S.*?)\s{2,}(?P<acc>\d+(?:\.\d+)?)%\s+(?P<ll>\d+\.\d+)\s*$")
REVIEW_ROW_RE = re.compile(r"^\s*(\d+)/(\d+)/(\d+)\s+([HDA])\s+([HDA])\s+(ok|miss)\s+([\d.]+)-([\d.]+) vs (\d+)-(\d+)\s*$")
OVER_RE = re.compile(r"^p_(?P<slug>[a-z_]+?)_(?P<scope>total|home|away)_over_(?P<tag>\d+(?:_\d+)?)$")
GOALS_RE = re.compile(r"^p_over_(?P<tag>\d+(?:_\d+)?)$")


def split_sections(text: str) -> dict:
    """The script's lists (CONFIDENCE LIST, OVER 1.5 GOALS LIST, ...) as {heading: text}."""
    marks = [(m.start(), m.group(0)[:-1]) for m in SECTION_RE.finditer(text)]
    out = {}
    for i, (pos, heading) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        out[heading] = text[pos:end].strip()
    return out


def parse_model_table(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        m = MODEL_ROW_RE.match(line)
        if m:
            rows.append({"Model": m["label"].strip(), "Accuracy %": float(m["acc"]), "Log loss": float(m["ll"])})
    return pd.DataFrame(rows)


def parse_review_matches(text: str) -> pd.DataFrame:
    """The per-match lines of the review command (printed when there are 40 matches or fewer)."""
    rows, last = [], None
    for line in text.splitlines():
        if re.match(r"^\d{4}-\d{2}-\d{2}  ", line) and len(line) > 62:
            m = REVIEW_ROW_RE.match(line[61:])
            if not m:
                last = None
                continue
            ph, pd_, pa, pick, real, ok, lh, la, hg, ag = m.groups()
            name = line[17:61].strip()
            home, _, away = name.partition(f" {hg}-{ag} ")
            last = {"Date": line[:10], "League": line[12:17].strip(), "Home": home, "Away": away,
                    "Score": f"{hg}-{ag}", "Model H/D/A %": f"{ph}/{pd_}/{pa}", "Model pick": pick, "Real": real,
                    "Right?": "yes" if ok == "ok" else "no", "Expected goals": f"{lh}-{la}", "Stats (model vs real)": ""}
            rows.append(last)
        elif last is not None and line.startswith("            ") and " vs " in line:
            last["Stats (model vs real)"] = line.strip()
        elif not line.strip():
            last = None
    return pd.DataFrame(rows)


def could_not_predict(text: str) -> list:
    m = re.search(r"Could not predict:\n((?:  .*\n?)+)", text)
    return [x.strip() for x in m.group(1).splitlines()] if m else []


# ====================================================================== prediction tables
def pct(series: pd.Series) -> pd.Series:
    return (series * 100).round(0)


def pair_text(df: pd.DataFrame, slug: str, digits: int = 1):
    home, away = f"{slug}_home", f"{slug}_away"
    if home not in df.columns or away not in df.columns:
        return None
    text = df[home].round(digits).astype(str) + "-" + df[away].round(digits).astype(str)
    return text.where(df[home].notna() & df[away].notna(), "")


def friendly_matches(df: pd.DataFrame, show_stats: bool) -> pd.DataFrame:
    fav = np.select([df["favourite"] == "home win", df["favourite"] == "away win"],
                    [df["home"] + " win", df["away"] + " win"], default="Draw")
    out = pd.DataFrame({
        "League": df["league"],
        "Kickoff": df["kickoff"] if "kickoff" in df.columns else "",
        "Match": df["home"] + " vs " + df["away"],
        "Home %": pct(df["p_home_win"]), "Draw %": pct(df["p_draw"]), "Away %": pct(df["p_away_win"]),
        "Favourite": fav,
        "Confidence %": pct(df["favourite_probability"]),
        "Likely score": df["most_likely_score"],
        "Expected goals": pair_text(df, "goals"),
    })
    if {"market_home", "market_draw", "market_away"} <= set(df.columns) and df["market_home"].notna().any():
        mk = df[["market_home", "market_draw", "market_away"]]
        mo = df[["p_home_win", "p_draw", "p_away_win"]]
        text = (mk["market_home"] * 100).round(0).astype("Int64").astype(str) + "/" + \
               (mk["market_draw"] * 100).round(0).astype("Int64").astype(str) + "/" + \
               (mk["market_away"] * 100).round(0).astype("Int64").astype(str)
        out["Bookmakers H/D/A %"] = text.where(mk["market_home"].notna(), "")
        out["Gap to bookmakers (points)"] = (np.abs(mo.to_numpy() - mk.to_numpy()).max(axis=1) * 100).round(0)
    if show_stats:
        for title, slug in STAT_TITLES:
            text = pair_text(df, slug)
            if text is not None and (text != "").any():
                out[f"{title} (H-A)"] = text
    return out


def tag_to_line(tag: str) -> str:
    return tag.replace("_", ".")


def list_specs(df: pd.DataFrame) -> list:
    """The 'over' lists found in the predictions file: goals first, then corners, shots, fouls ..."""
    specs = []
    team = {}
    for col in df.columns:
        m = GOALS_RE.match(col)
        if m:
            specs.append({"kind": "goals", "title": f"Over {tag_to_line(m['tag'])} goals", "cols": {"total": col},
                          "line": tag_to_line(m["tag"])})
            continue
        m = OVER_RE.match(col)
        if m:
            key = (m["slug"], m["tag"], "match" if m["scope"] == "total" else "team")
            spec = team.get(key)
            if spec is None:
                word = STAT_LABELS.get(m["slug"], m["slug"].replace("_", " "))
                suffix = "match" if key[2] == "match" else "each team"
                spec = {"kind": "stat", "slug": m["slug"], "scope": key[2], "line": tag_to_line(m["tag"]),
                        "title": f"{word.capitalize()} over {tag_to_line(m['tag'])} ({suffix})", "cols": {}}
                team[key] = spec
                specs.append(spec)
            spec["cols"][m["scope"]] = col
    return specs


def over_frame(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    base = pd.DataFrame({"League": df["league"], "Kickoff": df["kickoff"] if "kickoff" in df.columns else "",
                         "Match": df["home"] + " vs " + df["away"]})
    chance = f"Chance of over {spec['line']} %"
    if spec["kind"] == "goals":
        out = base.copy()
        out[chance] = pct(df[spec["cols"]["total"]])
        out["Expected goals"] = (df["goals_home"] + df["goals_away"]).round(1)
        return out.sort_values(chance, ascending=False)
    slug = spec["slug"]
    if spec["scope"] == "match":
        out = base.copy()
        out[chance] = pct(df[spec["cols"]["total"]])
        if f"{slug}_home" in df.columns:
            out["Expected total"] = (df[f"{slug}_home"] + df[f"{slug}_away"]).round(1)
            out["Expected (H-A)"] = pair_text(df, slug)
        return out.dropna(subset=[chance]).sort_values(chance, ascending=False)
    frames = []
    for side in ("home", "away"):
        if side not in spec["cols"]:
            continue
        part = base.copy()
        part["Team"] = df[side]
        part["Side"] = side
        part[chance] = pct(df[spec["cols"][side]])
        part["Expected"] = df[f"{slug}_{side}"].round(1) if f"{slug}_{side}" in df.columns else np.nan
        frames.append(part)
    out = pd.concat(frames, ignore_index=True) if frames else base
    return out.dropna(subset=[chance]).sort_values(chance, ascending=False)


def section_for(sections: dict, spec: dict):
    if spec["kind"] == "goals":
        wanted = f"OVER {spec['line']} GOALS LIST"
    else:
        wanted = f"{STAT_LABELS.get(spec['slug'], spec['slug']).upper()} OVER {spec['line']} LIST"
    for heading, text in sections.items():
        if heading == wanted:
            return text
    return None


# ====================================================================== predictions tool
def set_pred_date(offset: int):
    ss["pred_date"] = date.today() + timedelta(days=offset)
    ss["pred_all_dates"] = False


def set_pred_leagues(codes):
    ss["pred_leagues"] = list(codes)


def quick_run():
    ss["pred_source"] = SRC_AUTO
    ss["pred_date"] = date.today()
    ss["pred_all_dates"] = False
    ss["pred_leagues"] = list(TOP5)
    ss["pred_autorun"] = True


def clear_predictions():
    for key in ("pred_result", "pred_error", "pred_hint"):
        ss.pop(key, None)


def show_all_dates_and_run():
    ss["pred_all_dates"] = True
    ss["pred_autorun"] = True


def run_predictions(mode: str, leagues, day: date, all_dates: bool, text: str, default_league: str, opts: dict,
                    include_custom: bool = False):
    ss.pop("pred_error", None)
    ss.pop("pred_hint", None)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "predictions.csv"
        args = ["fixtures"]
        if mode in ("auto", "custom"):
            codes = list(leagues) + (list(custom_league_names()) if include_custom and mode == "auto" else [])
            args += ["--auto" if mode == "auto" else "--custom"]
            if include_custom and mode == "auto":
                args += ["--custom"]
            args += ["--leagues", ",".join(codes)]
            if not all_dates:
                args += ["--date", day.isoformat()]
        else:
            fx_path = Path(tmp) / "fixtures.txt"
            fx_path.write_text(text, encoding="utf-8")
            args += [str(fx_path), "--league", default_league]
        args += ["--tz", TZ_CHOICES.get(ss.get("pred_tz", TZ_DEFAULT), "Africa/Dar_es_Salaam")]
        args += ["--extra-source-tz", TZ_CHOICES.get(opts.get("extra_src_tz", "UK time"), "Europe/London")]
        args += ["--model", opts["model"], "--stat-model", opts["stat_model"], "--brief", "--csv", str(csv_path),
                 "--line", opts["goal_line"], "--corner-line", opts["corner_line"], "--corner-scope", opts["corner_scope"],
                 "--shots-line", opts["shots_line"], "--shots-scope", opts["shots_scope"],
                 "--min-chance", opts["min_chance"], "--picks", opts["n_picks"],
                 "--pick-min", opts["pick_min"], "--pick-max", opts["pick_max"]]
        for label, line, scope in opts["extra"]:
            args += ["--also", f"{label}:{line}:{scope}"]
        live = st.empty()
        with st.spinner("Downloading match data and calculating predictions (the first run can take a few minutes)..."):
            code, out = run_cli(args, timeout=1800, live=live)
        live.empty()
        df = pd.read_csv(csv_path) if csv_path.exists() else None
        picks_path = Path(tmp) / "predictions_picks.csv"
        picks = pd.read_csv(picks_path) if picks_path.exists() else None
    if code != 0 or df is None or df.empty:
        ss["pred_error"] = out
        m = (re.search(r"No fixtures on (\d{4}-\d{2}-\d{2}) in the file \(it covers (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})\)", out)
             or re.search(r"No saved matches on (\d{4}-\d{2}-\d{2}) for your own leagues \(the saved schedules cover "
                          r"(\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})\)", out))
        if m:
            ss["pred_hint"] = {"day": m.group(1), "start": m.group(2), "end": m.group(3)}
        return
    ss["pred_result"] = {"df": df, "out": out, "when": datetime.now(), "sections": split_sections(out),
                         "tz": ss.get("pred_tz", TZ_DEFAULT),
                         "picks": picks, "picks_wanted": int(opts["n_picks"]) > 0, "pick_range": (opts["pick_min"], opts["pick_max"])}


def tool_predictions():
    st.subheader("Predictions")
    main_leagues, extra_leagues = league_lists()
    custom = custom_league_names()
    all_leagues = {**main_leagues, **extra_leagues}
    st.button("⚡ Quick run: today's matches in the top 5 leagues", on_click=quick_run, key="pred_quick",
              help="Sets today's date and the 5 biggest leagues, then generates the predictions straight away.")
    ss.setdefault("pred_leagues", ["E0", "SP1"])
    ss.setdefault("pred_date", date.today())
    ss.setdefault("pred_all_dates", False)
    ss.setdefault("pred_text", "")
    ss.setdefault("pred_tz", TZ_DEFAULT)
    ss["pred_custom_leagues"] = [c for c in ss.get("pred_custom_leagues", list(custom)) if c in custom]

    source = st.radio("Where do the matches come from?", [SRC_AUTO, SRC_CUSTOM, SRC_MANUAL],
                      horizontal=True, key="pred_source")
    mode = {SRC_AUTO: "auto", SRC_CUSTOM: "custom", SRC_MANUAL: "manual"}[source]

    day, default_league, text = ss["pred_date"], "E0", ""
    if mode in ("auto", "custom"):
        c1, c2, c3, c4 = st.columns(4)
        c1.button("Today", on_click=set_pred_date, args=(0,), key="pd0")
        c2.button("Tomorrow", on_click=set_pred_date, args=(1,), key="pd1")
        c3.button("In 2 days", on_click=set_pred_date, args=(2,), key="pd2")
        c4.button("In 3 days", on_click=set_pred_date, args=(3,), key="pd3")
        st.date_input("Fixture date", key="pred_date", disabled=bool(ss["pred_all_dates"]))
        st.checkbox("Show every match in the file (ignore the date)", key="pred_all_dates")
        day = ss["pred_date"]
        st.selectbox("Time zone for the date and the kickoff times", list(TZ_CHOICES), key="pred_tz")
        st.caption("The fixtures file gives UK time; it is converted for you, so a late UK game can fall on the next "
                   "day where you are.")
    include_custom = False
    if mode == "auto":
        main_b, extra_b = builtin_lists()
        auto_options = list(main_b) + list(extra_b)
        b1, b2, b3 = st.columns(3)
        b1.button("Top 5 leagues", on_click=set_pred_leagues, args=(TOP5,), key="pl_top5")
        b2.button("All main leagues", on_click=set_pred_leagues, args=(list(main_b),), key="pl_all")
        b3.button("All extra leagues", on_click=set_pred_leagues, args=(list(extra_b),), key="pl_extra")
        b4, b5, b6 = st.columns(3)
        b4.button("Main + extra leagues", on_click=set_pred_leagues, args=(auto_options,), key="pl_both",
                  help="Every main league and every extra league in one run.")
        b5.button("Leagues I already loaded", on_click=set_pred_leagues,
                  args=([c for c in cached_league_codes() if c in auto_options] or TOP5,), key="pl_cached")
        b6.button("Clear leagues", on_click=set_pred_leagues, args=([],), key="pl_none")
        ss["pred_leagues"] = [c for c in ss["pred_leagues"] if c in auto_options]
        st.multiselect("Leagues (main and extra)", options=auto_options, key="pred_leagues", format_func=league_label)
        if custom:
            include_custom = st.checkbox("Also include my own leagues' saved upcoming matches", key="pred_incl_custom")
        st.caption("Both football-data.co.uk fixtures files are used: the main leagues and the 16 extra leagues. Each "
                   "usually lists only the next round of matches, and a league on a break has none. Extra leagues have "
                   "results and odds only, so they get goal-based predictions (no shots, corners or fouls).")
        leagues, ready = ss["pred_leagues"], bool(ss["pred_leagues"]) or include_custom
        hint_empty = "Pick at least one league."
    elif mode == "custom":
        if not custom:
            st.info("You have not added any league yet. Go to 'Leagues and data' to upload a results file or "
                    "download a league (Africa and anywhere else) with API-Football.")
        else:
            st.button("All my leagues", on_click=lambda: ss.update(pred_custom_leagues=list(custom)), key="pc_all")
            st.multiselect("My own leagues", options=list(custom), key="pred_custom_leagues", format_func=league_label)
            st.caption("Uses the upcoming matches saved when you downloaded the league. "
                       "Download again (Leagues and data) to refresh the schedule.")
        leagues, ready = ss["pred_custom_leagues"], bool(ss["pred_custom_leagues"])
        hint_empty = "Add a league first." if not custom else "Pick at least one league."
    else:
        codes = list(all_leagues)
        default_league = st.selectbox("League for lines that have no code", codes, index=codes.index("E0"),
                                      format_func=league_label, key="pred_default_league")
        st.text_area("Matches: one per line, home team first", key="pred_text", height=200,
                     placeholder="Arsenal vs Chelsea\nSP1: Barcelona vs Real Madrid\nBRA: Home Team vs Away Team")
        up = st.file_uploader("...or upload a .txt file with the matches", type=["txt", "csv"], key="pred_upload")
        text = ss["pred_text"]
        if up is not None:
            text = decode_upload(up.getvalue())
            st.caption(f"Using the uploaded file ({len(text.splitlines())} lines) instead of the text box.")
        st.caption("Write team names as the data spells them (for example 'Man United'). "
                   "A league code and colon in front of a line, like 'D1:', overrides the league above. "
                   "Anything it cannot match is listed with suggestions.")
        leagues, ready = [], bool(text.strip())
        hint_empty = "Type or upload at least one match."

    with st.expander("Models and list settings"):
        c1, c2 = st.columns(2)
        model = c1.selectbox("Goal model", ["rating", "decay", "form"], key="pred_model",
                             help="rating = opponent-adjusted team ratings (best in testing)")
        stat_model = c2.selectbox("Shots / corners / fouls model", ["rating", "form"], key="pred_stat_model")
        extra_src_tz = c1.selectbox("Time zone of the extra-leagues fixtures file", list(TZ_CHOICES),
                                    index=list(TZ_CHOICES).index("UK time"), key="pred_extra_src_tz",
                                    help="Its times are assumed to be UK time, like the main file. If one of the extra "
                                         "leagues shows a wrong kickoff, compare it with an official schedule and change this.")
        goal_line = c1.selectbox("Goals list: over", [0.5, 1.5, 2.5, 3.5, 4.5], index=1, key="pred_goal_line")
        min_chance = c2.slider("Only list matches / teams with at least this chance (corners, shots, fouls)",
                               0.30, 0.95, 0.50, 0.05, key="pred_min_chance")
        d1, d2 = st.columns(2)
        corner_line = d1.number_input("Corners: over", 0.0, 30.0, 6.0, 0.5, key="pred_corner_line")
        corner_scope = d2.radio("Corners line applies to", ["match", "team"], horizontal=True, key="pred_corner_scope")
        e1, e2 = st.columns(2)
        shots_line = e1.number_input("Shots: over", 0.0, 60.0, 20.0, 0.5, key="pred_shots_line")
        shots_scope = e2.radio("Shots line applies to", ["match", "team"], horizontal=True, key="pred_shots_scope")
        st.markdown("**Best picks of the day**")
        h1, h2, h3 = st.columns(3)
        n_picks = h1.number_input("How many picks (0 = none)", 0, 12, 6, 1, key="pred_n_picks")
        pick_min = h2.slider("Lowest chance a pick may have", 0.50, 0.95, 0.75, 0.01, key="pred_pick_min")
        pick_max = h3.slider("Highest chance a pick may have", 0.80, 0.99, 0.97, 0.01, key="pred_pick_max")
        extra = []
        f1, f2, f3 = st.columns(3)
        if f1.checkbox("Also list fouls", key="pred_add_fouls"):
            line = f2.number_input("Fouls: over", 0.0, 60.0, 24.5, 0.5, key="pred_fouls_line")
            scope = f3.radio("Fouls line applies to", ["match", "team"], horizontal=True, key="pred_fouls_scope")
            extra.append(("fouls", line, scope))
        g1, g2, g3 = st.columns(3)
        if g1.checkbox("Also list shots on target", key="pred_add_sot"):
            line = g2.number_input("Shots on target: over", 0.0, 30.0, 8.5, 0.5, key="pred_sot_line")
            scope = g3.radio("Shots on target line applies to", ["match", "team"], horizontal=True, key="pred_sot_scope")
            extra.append(("shots on target", line, scope))
    opts = {"model": model, "stat_model": stat_model, "goal_line": goal_line, "corner_line": corner_line,
            "corner_scope": corner_scope, "shots_line": shots_line, "shots_scope": shots_scope,
            "min_chance": min_chance, "extra": extra, "n_picks": int(n_picks), "extra_src_tz": extra_src_tz, "pick_min": min(pick_min, pick_max - 0.01),
            "pick_max": pick_max}

    clicked = st.button("Generate predictions", type="primary", disabled=not ready, key="pred_go")
    if not ready:
        st.caption(hint_empty)
    if clicked or ss.pop("pred_autorun", False):
        run_predictions(mode, leagues, day, bool(ss["pred_all_dates"]), text, default_league, opts, include_custom)

    if ss.get("pred_result") or ss.get("pred_error"):
        st.button("Clear results", on_click=clear_predictions, key="pred_clear")
    if ss.get("pred_error"):
        st.error("The predictor could not produce predictions. The message from the model is below.")
        explain_failure(ss["pred_error"])
        hint = ss.get("pred_hint")
        if hint:
            st.info(f"The saved matches only cover {hint['start']} to {hint['end']}, and have nothing on {hint['day']}.")
            st.button("Show all matches in the file instead", on_click=show_all_dates_and_run, key="pred_alldates")
        st.code(ss["pred_error"], language=None)
    if ss.get("pred_result"):
        render_predictions(ss["pred_result"])


def picks_frame(picks: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"#": picks["rank"], "Chance %": (picks["chance"] * 100).round(0), "Pick": picks["pick"],
                        "Match": picks["home"] + " vs " + picks["away"], "League": picks["league"],
                        "Kickoff": picks["kickoff"], "Type": picks["type"]})
    if "history_happened" in picks.columns and picks["history_happened"].notna().any():
        out["Happened before %"] = (picks["history_happened"] * 100).round(0)
        out["Matches in history"] = picks["history_matches"]
    if "bookmakers_chance" in picks.columns and picks["bookmakers_chance"].notna().any():
        out["Bookmakers %"] = (picks["bookmakers_chance"] * 100).round(0)
    return out


def render_picks(res: dict):
    picks = res.get("picks")
    low, high = res.get("pick_range", (0.75, 0.97))
    st.caption("The model's most likely events, one per match, mixed types. They are chosen from all the matches, "
               "not only the filtered ones.")
    st.warning("Not advice to bet. These are the most LIKELY events, not guaranteed wins and not proven value: in testing "
               "the model did not beat bookmaker prices. A slip only wins if every leg wins, and every leg carries the "
               "bookmaker's margin, so more legs means a lower chance of winning and a bigger built-in loss.")
    if picks is None or picks.empty:
        st.info(f"No event had a model chance between {low:.0%} and {high:.0%} today. "
                "Widen the range in 'Models and list settings'.")
        return
    chances = picks["chance"].tolist()
    sizes = [n for n in sorted({3, 5, len(chances)}) if 2 <= n <= len(chances)]
    cols = st.columns(len(sizes)) if sizes else []
    for col, n in zip(cols, sizes):
        total = float(np.prod(chances[:n]))
        col.metric(f"Top {n} picks together", f"{total:.0%} chance", f"fair odds {1 / total:.2f}", delta_color="off")
    show_df(picks_frame(picks))
    csv_button(picks, "Download the picks (CSV)", f"best_picks_{date.today().isoformat()}.csv", "dl_picks")
    section = res["sections"].get("BEST PICKS OF THE DAY")
    if section:
        with st.expander("The model's own text, with track records"):
            st.code(section, language=None)


def render_predictions(res: dict):
    df, out, sections = res["df"], res["out"], res["sections"]
    st.success(f"{len(df)} prediction(s) from {df['league'].nunique()} league(s), made {res['when']:%H:%M:%S}. "
               f"Kickoff times are in {res.get('tz', TZ_DEFAULT)}.")
    problems = could_not_predict(out)
    if problems:
        with st.expander(f"{len(problems)} match(es) could not be predicted"):
            for line in problems:
                st.write("- " + line)

    f1, f2, f3 = st.columns([2, 2, 1])
    leagues = f1.multiselect("Filter by league", sorted(df["league"].unique()), key="flt_leagues")
    search = f2.text_input("Search for a team", key="flt_search", placeholder="e.g. Arsenal")
    min_conf = f3.slider("Min confidence %", 30, 95, 30, 5, key="flt_conf")
    view = df.sort_values("kickoff_local", kind="stable") if "kickoff_local" in df.columns and df["kickoff_local"].notna().any() else df
    if leagues:
        view = view[view["league"].isin(leagues)]
    if search.strip():
        needle = search.strip().lower()
        view = view[view["home"].str.lower().str.contains(needle, regex=False)
                    | view["away"].str.lower().str.contains(needle, regex=False)]
    if view.empty:
        st.warning("No matches left after filtering.")
        return

    specs = [sp for sp in list_specs(view) if any(view[c].notna().any() for c in sp["cols"].values())]
    show_picks = bool(res.get("picks_wanted"))
    tab_names = ["Matches", "Confidence"] + (["Best picks"] if show_picks else []) + [s["title"] for s in specs] + ["Full output"]
    tabs = st.tabs(tab_names)
    offset = 3 if show_picks else 2

    with tabs[0]:
        show_stats = st.checkbox("Show expected shots, shots on target, corners and fouls", value=True, key="flt_stats")
        table = friendly_matches(view, show_stats)
        table = table[table["Confidence %"] >= min_conf]
        config = {}
        try:
            config["Confidence %"] = st.column_config.ProgressColumn("Confidence %", min_value=0, max_value=100, format="%.0f")
        except Exception:
            pass
        show_df(table, column_config=config)
        csv_button(table, "Download this table (CSV)", f"predictions_{date.today().isoformat()}.csv", "dl_matches")
        csv_button(df, "Download all columns (CSV)", f"predictions_full_{date.today().isoformat()}.csv", "dl_full")

    with tabs[1]:
        st.caption("Matches ordered by how sure the model is of its favourite. The model's own list below shows how "
                   "often each confidence level has really won before (the track record).")
        conf = friendly_matches(view, False)[["League", "Kickoff", "Match", "Favourite", "Confidence %"]]
        conf = conf[conf["Confidence %"] >= min_conf].copy()
        conf["Band"] = pd.cut(conf["Confidence %"], [0, 40, 50, 60, 70, 80, 101], right=False,
                              labels=["under 40", "40-50", "50-60", "60-70", "70-80", "80+"])
        show_df(conf.sort_values("Confidence %", ascending=False))
        if sections.get("CONFIDENCE LIST"):
            with st.expander("Model's confidence list with track record"):
                st.code(sections["CONFIDENCE LIST"], language=None)

    if show_picks:
        with tabs[2]:
            render_picks(res)

    for i, spec in enumerate(specs):
        with tabs[offset + i]:
            frame = over_frame(view, spec)
            chance_col = f"Chance of over {spec['line']} %"
            floor = st.slider("Minimum chance %", 0, 95, 50, 5, key=f"flt_over_{i}")
            shown = frame[frame[chance_col] >= floor]
            show_df(shown)
            st.caption(f"{len(shown)} of {len(frame)} listed.")
            csv_button(shown, "Download this list (CSV)", f"{spec['title'].replace(' ', '_')}.csv", f"dl_over_{i}")
            text = section_for(sections, spec)
            if text:
                with st.expander("Model's list with track record"):
                    st.code(text, language=None)

    with tabs[-1]:
        st.code(out, language=None)
        st.download_button("Download the full output (text)", out.encode("utf-8"), "model_output.txt", "text/plain",
                           key="dl_out")


# ====================================================================== single match tool
def tool_single():
    st.subheader("Predict one match")
    main_leagues, extra_leagues = league_lists()
    codes = list({**main_leagues, **extra_leagues})
    c1, c2, c3 = st.columns(3)
    league = c1.selectbox("League", codes, index=codes.index("E0"), format_func=league_label, key="one_league")
    model = c2.selectbox("Goal model", ["rating", "decay", "form"], key="one_model")
    stat_model = c3.selectbox("Shots / corners / fouls model", ["rating", "form"], key="one_stat_model")
    teams = get_teams(league)
    d1, d2 = st.columns(2)
    if teams:
        home = d1.selectbox("Home team", teams, key=f"one_home_{league}")
        away = d2.selectbox("Away team", teams, index=min(1, len(teams) - 1), key=f"one_away_{league}")
    else:
        st.info("The team list could not be loaded, so type the team names exactly as the data spells them.")
        st.button("Try loading the team list again", key="one_retry")
        home = d1.text_input("Home team", key=f"one_home_txt_{league}")
        away = d2.text_input("Away team", key=f"one_away_txt_{league}")
    same = bool(home) and home == away
    if same:
        st.warning("Pick two different teams.")
    if st.button("Predict this match", type="primary", disabled=same or not (home and away), key="one_go"):
        live = st.empty()
        with st.spinner("Calculating..."):
            code, out = run_cli(["predict", home, away, "--league", league, "--model", model,
                                 "--stat-model", stat_model], timeout=900, live=live)
        live.empty()
        ss["one_result"] = {"code": code, "out": out, "home": home, "away": away, "league": league}
    res = ss.get("one_result")
    if not res:
        return
    if res["code"] != 0:
        st.error("The predictor could not complete.")
        explain_failure(res["out"])
        st.code(res["out"], language=None)
        return
    out = res["out"]
    st.markdown(f"### {res['home']} vs {res['away']}")
    m = re.search(r"^Probability\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", out, re.M)
    o = re.search(r"^Fair odds\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", out, re.M)
    if m:
        a, b, c = st.columns(3)
        a.metric(f"{res['home']} win", f"{m.group(1)}%", f"fair odds {o.group(1)}" if o else None, delta_color="off")
        b.metric("Draw", f"{m.group(2)}%", f"fair odds {o.group(2)}" if o else None, delta_color="off")
        c.metric(f"{res['away']} win", f"{m.group(3)}%", f"fair odds {o.group(3)}" if o else None, delta_color="off")
    rows = []
    block = re.search(r"Predicted match stats[^\n]*\n[^\n]*\n((?:[A-Za-z ]+?\s+[\d.]+\s+[\d.]+\n)+)", out)
    if block:
        for line in block.group(1).splitlines():
            mm = re.match(r"^([A-Za-z ]+?)\s+([\d.]+)\s+([\d.]+)$", line.strip())
            if mm:
                rows.append({"Expected": mm.group(1).strip(), res["home"]: float(mm.group(2)), res["away"]: float(mm.group(3))})
    if rows:
        show_df(pd.DataFrame(rows))
    for pattern in (r"^Most likely scores:.*$", r"^Chance of goals in the match:.*$"):
        mm = re.search(pattern, out, re.M)
        if mm:
            st.write(mm.group(0))
    with st.expander("Full output (recent form and previous meetings)"):
        st.code(out, language=None)


# ====================================================================== review tool
def tool_review():
    st.subheader("Review: what the model said against what really happened")
    st.caption("Every prediction is rebuilt using only matches played before that match (no hindsight). "
               "Results appear once football-data.co.uk has added them, usually a day or more after the matches.")
    main_leagues, extra_leagues = league_lists()
    all_codes = list({**main_leagues, **extra_leagues})
    period = st.radio("Period", ["Latest 7 days with results", "A single day", "Last 30 days", "Custom range"],
                      horizontal=True, key="rv_period")
    args = ["review"]
    if period == "A single day":
        day = st.date_input("Day", value=date.today() - timedelta(days=1), key="rv_day")
        args += ["--date", day.isoformat()]
    elif period == "Last 30 days":
        args += ["--from", (date.today() - timedelta(days=30)).isoformat(), "--to", date.today().isoformat()]
    elif period == "Custom range":
        c1, c2 = st.columns(2)
        start = c1.date_input("From", value=date.today() - timedelta(days=14), key="rv_from")
        end = c2.date_input("To", value=date.today(), key="rv_to")
        if start > end:
            st.warning("'From' must not be later than 'To'.")
        args += ["--from", start.isoformat(), "--to", end.isoformat()]

    cached = cached_league_codes()
    ss.setdefault("rv_leagues", cached or ["E0"])
    b1, b2, b3 = st.columns(3)
    b1.button("Leagues I already loaded", on_click=lambda: ss.update(rv_leagues=cached or ["E0"]), key="rv_b1")
    b2.button("Top 5 leagues", on_click=lambda: ss.update(rv_leagues=TOP5), key="rv_b2")
    b3.button("Clear", on_click=lambda: ss.update(rv_leagues=[]), key="rv_b3")
    st.multiselect("Leagues", options=all_codes, key="rv_leagues", format_func=league_label)
    c1, c2 = st.columns(2)
    model = c1.selectbox("Goal model", ["rating", "decay", "form"], key="rv_model")
    stat_model = c2.selectbox("Shots / corners / fouls model", ["rating", "form"], key="rv_stat_model")
    if len(ss["rv_leagues"]) > 8:
        st.caption("Many leagues: the first run downloads and processes a lot of data and can take several minutes.")

    if st.button("Run review", type="primary", disabled=not ss["rv_leagues"], key="rv_go"):
        live = st.empty()
        with st.spinner("Loading data and replaying the matches..."):
            code, out = run_cli(args + ["--leagues", ",".join(ss["rv_leagues"]), "--model", model,
                                        "--stat-model", stat_model], timeout=1800, live=live)
        live.empty()
        ss["rv_result"] = {"code": code, "out": out, "when": datetime.now()}
    res = ss.get("rv_result")
    if not res:
        return
    if res["code"] != 0:
        st.error("The review could not complete.")
        explain_failure(res["out"])
        st.code(res["out"], language=None)
        return
    out = res["out"]
    head = re.search(r"^Review of .*$", out, re.M)
    if head:
        st.success(head.group(0))
    picked = re.search(r"Right result picked: (\d+) of (\d+)", out)
    table = parse_model_table(out)
    a, b, c = st.columns(3)
    if picked:
        a.metric("Right result picked", f"{picked.group(1)} of {picked.group(2)}")
    if not table.empty:
        models = table[~table["Model"].str.startswith(("Bookmakers", "Naive"))]
        books = table[table["Model"].str.startswith("Bookmakers")]
        if not models.empty:
            best = models.sort_values("Log loss").iloc[0]
            b.metric("Best model (log loss)", f"{best['Log loss']:.3f}", best["Model"], delta_color="off")
        if not books.empty:
            c.metric("Bookmakers (log loss)", f"{books.iloc[0]['Log loss']:.3f}")
        else:
            naive = table[table["Model"].str.startswith("Naive")]
            if not naive.empty:
                c.metric("Naive baseline (log loss)", f"{naive.iloc[0]['Log loss']:.3f}")
    matches = parse_review_matches(out)
    tab_names = ["Match by match", "Model comparison", "Full report"] if not matches.empty else ["Model comparison", "Full report"]
    tabs = st.tabs(tab_names)
    i = 0
    if not matches.empty:
        with tabs[0]:
            show_df(matches)
            csv_button(matches, "Download match table (CSV)", "review_matches.csv", "dl_review")
        i = 1
    with tabs[i]:
        if table.empty:
            st.write("No comparison table found in the output.")
        else:
            show_df(table)
            st.caption("Lower log loss is better. The bookmaker row is the score to beat.")
    with tabs[i + 1]:
        st.code(out, language=None)
        st.download_button("Download the report (text)", out.encode("utf-8"), "review_report.txt", "text/plain", key="dl_rv")


# ====================================================================== backtest tool
def tool_backtest():
    st.subheader("Backtest")
    st.caption("Replays the last seasons match by match (no hindsight) and compares every model with the bookmakers.")
    main_leagues, extra_leagues = league_lists()
    all_codes = list({**main_leagues, **extra_leagues})
    ss.setdefault("bt_leagues", ["E0"])
    b1, b2 = st.columns(2)
    b1.button("Top 5 leagues", on_click=lambda: ss.update(bt_leagues=TOP5), key="bt_b1")
    b2.button("Clear", on_click=lambda: ss.update(bt_leagues=[]), key="bt_b2")
    st.multiselect("Leagues", options=all_codes, key="bt_leagues", format_func=league_label)
    c1, c2 = st.columns(2)
    model = c1.selectbox("Main model setting", ["rating", "decay", "form"], key="bt_model")
    stat_model = c2.selectbox("Shots / corners / fouls model", ["rating", "form"], key="bt_stat_model")

    if st.button("Run backtest", type="primary", disabled=not ss["bt_leagues"], key="bt_go"):
        results = {}
        progress = st.progress(0.0)
        for n, league in enumerate(ss["bt_leagues"]):
            live = st.empty()
            with st.spinner(f"Backtest {n + 1} of {len(ss['bt_leagues'])}: {league_label(league)}..."):
                results[league] = run_cli(["backtest", "--league", league, "--model", model,
                                           "--stat-model", stat_model], timeout=900, live=live)
            live.empty()
            progress.progress((n + 1) / len(ss["bt_leagues"]))
        progress.empty()
        ss["bt_results"] = {"results": results, "when": datetime.now()}
    res = ss.get("bt_results")
    if not res:
        return
    results = res["results"]
    ok = sum(1 for code, _ in results.values() if code == 0)
    (st.success if ok == len(results) else st.warning)(f"{ok} of {len(results)} backtest(s) completed.")
    tabs = st.tabs([league_label(c) for c in results])
    for tab, (league, (code, out)) in zip(tabs, results.items()):
        with tab:
            if code != 0:
                st.error("This backtest did not complete.")
                explain_failure(out)
                st.code(out, language=None)
                continue
            table = parse_model_table(out)
            if not table.empty:
                show_df(table)
                real = table[~table["Model"].str.startswith(("Bookmakers", "Naive"))]
                books = table[table["Model"].str.startswith("Bookmakers")]
                naive = table[table["Model"].str.startswith("Naive")]
                if not real.empty and not books.empty:
                    best = real.sort_values("Log loss").iloc[0]
                    gap = best["Log loss"] - books.iloc[0]["Log loss"]
                    st.write(f"Best model: **{best['Model']}**, {abs(gap):.3f} log loss "
                             f"{'behind' if gap > 0 else 'ahead of'} the bookmakers.")
                elif not real.empty and not naive.empty:
                    best = real.sort_values("Log loss").iloc[0]
                    st.write(f"Best model: **{best['Model']}**, {naive.iloc[0]['Log loss'] - best['Log loss']:.3f} log loss "
                             f"better than the naive baseline. This league has no bookmaker odds in the data, so there "
                             f"is nothing to compare with beyond that.")
            with st.expander("Full backtest output (calibration, paper betting test, stat forecasts)"):
                st.code(out, language=None)


# ====================================================================== data and help
def tool_data():
    st.subheader("Leagues and data")
    msg = ss.pop("data_msg", None)
    if msg:
        (st.success if msg[0] else st.error)(msg[1])
    main_leagues, extra_leagues = league_lists()
    custom = custom_league_names()
    rows = [{"Code": c, "League": n, "Group": "Main (results, odds, match stats)"} for c, n in main_leagues.items()]
    rows += [{"Code": c, "League": n, "Group": "Extra (results and odds only)"}
             for c, n in extra_leagues.items() if c not in custom]
    rows += [{"Code": c, "League": n, "Group": "Your own (added by you)"} for c, n in custom.items()]
    show_df(pd.DataFrame(rows))

    st.markdown("### Add more leagues (Africa and anywhere else)")
    t_up, t_api, t_own = st.tabs(["Upload a results file", "Download with API-Football", "Your own leagues"])

    with t_up:
        st.write("Any league from any source: save its results as a CSV file (Excel can do this) with these columns, in any "
                 "order: **Date, Home, Away, HG, AG** (home goals, away goals). Names like HomeTeam, FTHG or home_score "
                 "also work. Optional: odds and match stats named as in football-data files (HS, AS, HST, AST, HC, AC, HF, AF).")
        code = st.text_input("Short code for this league (2 to 6 letters or digits, for example TZA)", key="up_code",
                             max_chars=6)
        upload = st.file_uploader("Results file (.csv)", type=["csv", "txt"], key="up_file")
        if st.button("Add this league", type="primary", disabled=not (code.strip() and upload is not None), key="up_go"):
            ss["data_msg"] = save_uploaded_league(code, upload.getvalue())
            rerun()

    with t_api:
        st.write("API-Football covers more than 1,000 leagues and cups, including African leagues. Download a league's "
                 "results and upcoming matches into your own leagues. Shots, corners, fouls and odds are not included, "
                 "so these leagues get goal-based predictions.")
        with st.expander("Where do I get a key, and what are the limits?"):
            st.markdown("Create a free account at api-football.com. Your key is under **Account → My Access**. "
                        "The free plan allows about 100 requests a day; this app uses 1 request to search and 1 per "
                        "season it downloads. The free plan may not include every season: if a season is refused, the "
                        "message from the service is shown.")
        try:
            secret = st.secrets.get("API_FOOTBALL_KEY", "")
        except Exception:
            secret = ""
        key = st.text_input("API-Football key", type="password", value=secret or os.environ.get("API_FOOTBALL_KEY", ""),
                            key="api_key")
        c1, c2 = st.columns([3, 1])
        country = c1.text_input("Country (in English)", key="api_country", placeholder="Tanzania")
        c2.write("")
        if c2.button("Search leagues", disabled=not (key.strip() and country.strip()), key="api_search"):
            with st.spinner("Searching..."):
                code_, out = run_cli(["find", "--country", country.strip()], timeout=120, env_extra={"API_FOOTBALL_KEY": key.strip()})
            found = parse_find(out)
            ss["api_found"] = {"rows": found, "out": out, "country": country.strip(), "ok": code_ == 0}
        res = ss.get("api_found")
        if res:
            if not res["ok"] or not res["rows"]:
                st.warning("No league found." if res["ok"] else "The search failed.")
                st.code(res["out"], language=None)
            else:
                rows_ = res["rows"]
                idx = st.selectbox("League", list(range(len(rows_))), key="api_choice",
                                   format_func=lambda i: f"{rows_[i]['label']}  (id {rows_[i]['id']}, seasons {rows_[i]['seasons']})")
                chosen = rows_[idx]
                builtin = set(builtin_lists()[0]) | set(builtin_lists()[1])
                guess = re.sub(r"[^A-Z]", "", chosen["label"].split(" - ")[0].upper())[:3] or "LGE"
                guess = guess if guess not in builtin else guess + "X"
                new_code = st.text_input("Code to save it under", value=guess, key=f"api_code_{chosen['id']}", max_chars=6)
                tz = ""  # kickoff times are saved in UTC and converted to your time zone when predictions are made
                this_year = date.today().year
                years = st.multiselect("Seasons to download", list(range(this_year - 6, this_year + 1)),
                                       default=list(range(this_year - 3, this_year + 1)), key="api_years")
                st.caption(f"This uses {len(years)} request(s) of your daily limit.")
                if st.button("Download results and upcoming matches", type="primary",
                             disabled=not (new_code.strip() and years), key="api_fetch"):
                    live = st.empty()
                    args = ["fetch", "--code", new_code.strip(), "--league-id", chosen["id"], "--seasons",
                            ",".join(str(y) for y in sorted(years))]
                    if tz.strip():
                        args += ["--timezone", tz.strip()]
                    with st.spinner("Downloading..."):
                        code_, out = run_cli(args, timeout=600, live=live, env_extra={"API_FOOTBALL_KEY": key.strip()})
                    live.empty()
                    _load_teams.clear()
                    ss["api_fetch_result"] = {"ok": code_ == 0, "out": out, "code": new_code.strip().upper()}
                    ss["data_msg"] = (code_ == 0, f"{new_code.strip().upper()} is ready: pick it in every tool."
                                      if code_ == 0 else "The download did not complete. See the message below.")
                    rerun()
        fetched = ss.get("api_fetch_result")
        if fetched:
            with st.expander("Output of the last download", expanded=not fetched["ok"]):
                st.code(fetched["out"], language=None)

    with t_own:
        if not custom:
            st.info("You have not added a league yet.")
        else:
            info = []
            for code, name in custom.items():
                path = next((p for p in CUSTOM_DIR.glob("*.csv") if p.stem.upper() == code and
                             not p.stem.lower().endswith("_fixtures")), None)
                n_lines = 0
                if path is not None:
                    with open(path, "rb") as fh:
                        n_lines = max(sum(1 for _ in fh) - 1, 0)
                fx = any(p.stem.upper() == f"{code}_FIXTURES" for p in CUSTOM_DIR.glob("*_fixtures.csv"))
                info.append({"Code": code, "League": name, "Rows in the file": n_lines, "Saved upcoming matches": "yes" if fx else "no"})
            show_df(pd.DataFrame(info))
            gone = st.selectbox("Remove a league", list(custom), key="own_remove", format_func=league_label)
            sure = st.checkbox(f"Yes, delete {gone} and its saved upcoming matches", key="own_sure")
            if st.button("Remove this league", disabled=not sure, key="own_del"):
                for p in list(CUSTOM_DIR.glob("*.csv")):
                    if p.stem.upper() in (gone, f"{gone}_FIXTURES"):
                        p.unlink()
                _load_teams.clear()
                ss["data_msg"] = (True, f"{gone} was removed.")
                rerun()

    st.markdown("### Downloaded data")
    files = sorted(CACHE_DIR.glob("*.csv")) if CACHE_DIR.exists() else []
    if files:
        info = pd.DataFrame([{"File": f.name, "Size (KB)": round(f.stat().st_size / 1024),
                              "Saved": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")} for f in files])
        show_df(info)
        st.caption("The current season (and the extra leagues) are refreshed on every run; finished seasons are kept. "
                   "Clearing forces everything to download again, which is slower. Your own leagues are never deleted here.")
        sure = st.checkbox("Yes, delete all downloaded data", key="data_sure")
        if st.button("Clear downloaded data", disabled=not sure, key="data_clear"):
            shutil.rmtree(CACHE_DIR, ignore_errors=True)
            _load_teams.clear()
            st.success("Deleted. The next run downloads fresh data.")
    else:
        st.info("Nothing downloaded yet. Data is downloaded automatically the first time you run a tool.")

    st.markdown("### Check the model script")
    if SCRIPT.exists():
        st.write(f"form_predictor.py found ({SCRIPT.stat().st_size // 1024} KB, saved "
                 f"{datetime.fromtimestamp(SCRIPT.stat().st_mtime):%Y-%m-%d %H:%M}).")
        if st.button("Run a quick self-check", key="data_check"):
            code, out = run_cli(["leagues"], timeout=120)
            (st.success if code == 0 else st.error)("The script runs." if code == 0 else "The script failed.")
            st.code(out, language=None)
    else:
        st.error("form_predictor.py is missing: put it in the same folder as app.py.")


def tool_help():
    st.subheader("How to use this app")
    st.markdown("""
**Predictions** - pick a date and leagues (or paste your own list of matches) and press *Generate predictions*.
You get win/draw/loss chances, expected goals, the most likely score, expected shots, shots on target, corners and fouls,
and ranked lists: how sure the model is, over 1.5 goals, corners, shots (and fouls or shots on target if you tick them).
Each list in the model's own output also shows a **track record**: how often that level of confidence really happened before.

**Best picks** - the most likely events of the day (one per match, mixed types such as a double chance, over goals or over corners), with
the combined chance of a slip where every leg wins. It is a ranking of the model's confidence, not advice to bet: the model did not beat
bookmaker prices in testing, and every extra leg lowers the chance of winning.

**Main and extra leagues together** - in *Predictions* choose *Automatic* and pick leagues from both groups ("Main + extra leagues" selects
all 38). One run predicts them all and builds the lists and best picks across every match.

**Time zone** - dates and kickoff times are shown in East Africa Time (Tanzania) by default. Change it next to the date. The
fixtures file gives UK time and is converted for you.

**Predict one match** - choose a league and two teams from the list.

**More leagues (Africa and anywhere else)** - in *Leagues and data* you can upload a results file for any league, or download
a league with an API-Football key (free plan: about 100 requests a day). Your leagues then appear in every tool and in
*Predictions → My own leagues*. They get goal-based predictions (no shots, corners, fouls or bookmaker odds, so they cannot
be compared with bookmaker prices).

**Review** - compare the model with the real results once they are in the data, with no hindsight.

**Backtest** - replay past seasons to see how every model compares with the bookmakers.

**Reading the numbers**
- *Confidence %* is the chance the model gives its favourite. Trust the track record more than the percentage.
- *Log loss*: lower is better. The bookmaker row is the score to beat.
- Lists are forecasts. The free data has no odds for goals lines, corners or shots, so they cannot be tested against prices.

**Good to know**
- The first run for a league downloads about four seasons of data and can take a few minutes. After that it is quick.
- The automatic fixtures file covers the main leagues and usually only the next round. For the 16 extra leagues, type the matches yourself.
- In testing, the model did not beat the bookmakers' prices (see the paper betting test in a backtest or review).
""")


TOOLS = {
    "Predictions": tool_predictions,
    "Predict one match": tool_single,
    "Review results": tool_review,
    "Backtest": tool_backtest,
    "Leagues and data": tool_data,
    "Help": tool_help,
}


def main():
    st.title("⚽ Football Prediction System")
    st.caption("Powered by your form_predictor.py model")
    if not SCRIPT.exists():
        st.error(f"form_predictor.py was not found next to app.py ({ROOT}). Upload both files to the same folder.")
        st.stop()
    tool = st.sidebar.radio("Choose tool", list(TOOLS), key="tool")
    st.sidebar.caption("Tip: the first run for each league downloads data and is slower.")
    TOOLS[tool]()
    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
