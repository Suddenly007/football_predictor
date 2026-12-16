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
        fp.CACHE_DIR = CACHE_DIR  # always use the same data folder as the command-line runs
        return fp
    except Exception:
        return None


def league_lists():
    fp = get_fp()
    main, extra = dict(FALLBACK_MAIN), dict(FALLBACK_EXTRA)
    if fp is not None:
        if hasattr(fp, "MAIN_LEAGUES"):
            main = dict(fp.MAIN_LEAGUES)
            extra = dict(getattr(fp, "EXTRA_LEAGUES", extra))
        elif hasattr(fp, "LEAGUES"):
            main = dict(fp.LEAGUES)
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


def run_cli(args, timeout=1800, live=None):
    """Run form_predictor.py with the given arguments, showing its progress in `live`.
    Returns (return code, everything it printed)."""
    if not SCRIPT.exists():
        return 127, f"form_predictor.py was not found next to app.py ({SCRIPT})."
    cmd = [sys.executable, "-u", str(SCRIPT), *[str(a) for a in args]]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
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


# ====================================================================== reading the script's text output
SECTION_RE = re.compile(r"^[A-Z][A-Z0-9. ]* LIST:", re.M)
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
            if text is not None:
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
    ss["pred_source"] = "Automatic: football-data.co.uk fixtures file"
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


def run_predictions(auto: bool, leagues, day: date, all_dates: bool, text: str, default_league: str, opts: dict):
    ss.pop("pred_error", None)
    ss.pop("pred_hint", None)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "predictions.csv"
        args = ["fixtures"]
        if auto:
            args += ["--auto", "--leagues", ",".join(leagues)]
            if not all_dates:
                args += ["--date", day.isoformat()]
        else:
            fx_path = Path(tmp) / "fixtures.txt"
            fx_path.write_text(text, encoding="utf-8")
            args += [str(fx_path), "--league", default_league]
        args += ["--model", opts["model"], "--stat-model", opts["stat_model"], "--brief", "--csv", str(csv_path),
                 "--line", opts["goal_line"], "--corner-line", opts["corner_line"], "--corner-scope", opts["corner_scope"],
                 "--shots-line", opts["shots_line"], "--shots-scope", opts["shots_scope"],
                 "--min-chance", opts["min_chance"]]
        for label, line, scope in opts["extra"]:
            args += ["--also", f"{label}:{line}:{scope}"]
        live = st.empty()
        with st.spinner("Downloading match data and calculating predictions (the first run can take a few minutes)..."):
            code, out = run_cli(args, timeout=1800, live=live)
        live.empty()
        df = pd.read_csv(csv_path) if csv_path.exists() else None
    if code != 0 or df is None or df.empty:
        ss["pred_error"] = out
        m = re.search(r"No fixtures on (\d{4}-\d{2}-\d{2}) in the file \(it covers (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})\)", out)
        if m:
            ss["pred_hint"] = {"day": m.group(1), "start": m.group(2), "end": m.group(3)}
        return
    ss["pred_result"] = {"df": df, "out": out, "when": datetime.now(), "sections": split_sections(out)}


def tool_predictions():
    st.subheader("Predictions")
    main_leagues, extra_leagues = league_lists()
    all_leagues = {**main_leagues, **extra_leagues}
    st.button("⚡ Quick run: today's matches in the top 5 leagues", on_click=quick_run, key="pred_quick",
              help="Sets today's date and the 5 biggest leagues, then generates the predictions straight away.")
    ss.setdefault("pred_leagues", ["E0", "SP1"])
    ss.setdefault("pred_date", date.today())
    ss.setdefault("pred_all_dates", False)
    ss.setdefault("pred_text", "")

    source = st.radio("Where do the matches come from?",
                      ["Automatic: football-data.co.uk fixtures file", "My own list of matches"],
                      horizontal=True, key="pred_source")
    auto = source.startswith("Automatic")

    day, default_league, text = ss["pred_date"], "E0", ""
    if auto:
        c1, c2, c3, c4 = st.columns(4)
        c1.button("Today", on_click=set_pred_date, args=(0,), key="pd0")
        c2.button("Tomorrow", on_click=set_pred_date, args=(1,), key="pd1")
        c3.button("In 2 days", on_click=set_pred_date, args=(2,), key="pd2")
        c4.button("In 3 days", on_click=set_pred_date, args=(3,), key="pd3")
        st.date_input("Fixture date", key="pred_date", disabled=bool(ss["pred_all_dates"]))
        st.checkbox("Show every match in the file (ignore the date)", key="pred_all_dates")
        day = ss["pred_date"]
        b1, b2, b3, b4 = st.columns(4)
        b1.button("Top 5 leagues", on_click=set_pred_leagues, args=(TOP5,), key="pl_top5")
        b2.button("All main leagues", on_click=set_pred_leagues, args=(list(main_leagues),), key="pl_all")
        b3.button("Leagues I already loaded", on_click=set_pred_leagues,
                  args=([c for c in cached_league_codes() if c in main_leagues] or TOP5,), key="pl_cached")
        b4.button("Clear leagues", on_click=set_pred_leagues, args=([],), key="pl_none")
        st.multiselect("Leagues", options=list(main_leagues), key="pred_leagues",
                       format_func=league_label)
        st.caption("The automatic file covers the main leagues and usually only the next round of matches. "
                   "For the 16 extra leagues, or any match not in the file, use 'My own list of matches'.")
    else:
        codes = list(all_leagues)
        default_league = st.selectbox("League for lines that have no code", codes, index=codes.index("E0"),
                                      format_func=league_label, key="pred_default_league")
        st.text_area("Matches: one per line, home team first", key="pred_text", height=200,
                     placeholder="Arsenal vs Chelsea\nSP1: Barcelona vs Real Madrid\nBRA: Home Team vs Away Team")
        up = st.file_uploader("...or upload a .txt file with the matches", type=["txt", "csv"], key="pred_upload")
        text = ss["pred_text"]
        if up is not None:
            text = up.getvalue().decode("utf-8", errors="replace")
            st.caption(f"Using the uploaded file ({len(text.splitlines())} lines) instead of the text box.")
        st.caption("Write team names as the data spells them (for example 'Man United'). "
                   "A league code and colon in front of a line, like 'D1:', overrides the league above. "
                   "Anything it cannot match is listed with suggestions.")

    with st.expander("Models and list settings"):
        c1, c2 = st.columns(2)
        model = c1.selectbox("Goal model", ["rating", "decay", "form"], key="pred_model",
                             help="rating = opponent-adjusted team ratings (best in testing)")
        stat_model = c2.selectbox("Shots / corners / fouls model", ["rating", "form"], key="pred_stat_model")
        goal_line = c1.selectbox("Goals list: over", [0.5, 1.5, 2.5, 3.5, 4.5], index=1, key="pred_goal_line")
        min_chance = c2.slider("Only list matches / teams with at least this chance (corners, shots, fouls)",
                               0.30, 0.95, 0.50, 0.05, key="pred_min_chance")
        d1, d2 = st.columns(2)
        corner_line = d1.number_input("Corners: over", 0.0, 30.0, 6.0, 0.5, key="pred_corner_line")
        corner_scope = d2.radio("Corners line applies to", ["match", "team"], horizontal=True, key="pred_corner_scope")
        e1, e2 = st.columns(2)
        shots_line = e1.number_input("Shots: over", 0.0, 60.0, 20.0, 0.5, key="pred_shots_line")
        shots_scope = e2.radio("Shots line applies to", ["match", "team"], horizontal=True, key="pred_shots_scope")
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
            "min_chance": min_chance, "extra": extra}

    ready = bool(ss["pred_leagues"]) if auto else bool(text.strip())
    clicked = st.button("Generate predictions", type="primary", disabled=not ready, key="pred_go")
    if not ready:
        st.caption("Pick at least one league." if auto else "Type or upload at least one match.")
    if clicked or ss.pop("pred_autorun", False):
        run_predictions(auto, ss["pred_leagues"], day, bool(ss["pred_all_dates"]), text, default_league, opts)

    if ss.get("pred_result") or ss.get("pred_error"):
        st.button("Clear results", on_click=clear_predictions, key="pred_clear")
    if ss.get("pred_error"):
        st.error("The predictor could not produce predictions. The message from the model is below.")
        explain_failure(ss["pred_error"])
        hint = ss.get("pred_hint")
        if hint:
            st.info(f"The fixtures file only covers {hint['start']} to {hint['end']}, and has nothing on {hint['day']}.")
            st.button("Show all matches in the file instead", on_click=show_all_dates_and_run, key="pred_alldates")
        st.code(ss["pred_error"], language=None)
    if ss.get("pred_result"):
        render_predictions(ss["pred_result"])


def render_predictions(res: dict):
    df, out, sections = res["df"], res["out"], res["sections"]
    st.success(f"{len(df)} prediction(s) from {df['league'].nunique()} league(s), made {res['when']:%H:%M:%S}.")
    problems = could_not_predict(out)
    if problems:
        with st.expander(f"{len(problems)} match(es) could not be predicted"):
            for line in problems:
                st.write("- " + line)

    f1, f2, f3 = st.columns([2, 2, 1])
    leagues = f1.multiselect("Filter by league", sorted(df["league"].unique()), key="flt_leagues")
    search = f2.text_input("Search for a team", key="flt_search", placeholder="e.g. Arsenal")
    min_conf = f3.slider("Min confidence %", 30, 95, 30, 5, key="flt_conf")
    view = df
    if leagues:
        view = view[view["league"].isin(leagues)]
    if search.strip():
        needle = search.strip().lower()
        view = view[view["home"].str.lower().str.contains(needle, regex=False)
                    | view["away"].str.lower().str.contains(needle, regex=False)]
    if view.empty:
        st.warning("No matches left after filtering.")
        return

    specs = list_specs(view)
    tab_names = ["Matches", "Confidence"] + [s["title"] for s in specs] + ["Full output"]
    tabs = st.tabs(tab_names)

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

    for i, spec in enumerate(specs):
        with tabs[2 + i]:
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
                if not real.empty and not books.empty:
                    best = real.sort_values("Log loss").iloc[0]
                    gap = best["Log loss"] - books.iloc[0]["Log loss"]
                    st.write(f"Best model: **{best['Model']}**, {abs(gap):.3f} log loss "
                             f"{'behind' if gap > 0 else 'ahead of'} the bookmakers.")
            with st.expander("Full backtest output (calibration, paper betting test, stat forecasts)"):
                st.code(out, language=None)


# ====================================================================== data and help
def tool_data():
    st.subheader("Leagues and data")
    main_leagues, extra_leagues = league_lists()
    rows = [{"Code": c, "League": n, "Group": "Main (results, odds, match stats)"} for c, n in main_leagues.items()]
    rows += [{"Code": c, "League": n, "Group": "Extra (results and odds only)"} for c, n in extra_leagues.items()]
    show_df(pd.DataFrame(rows))

    st.markdown("**Downloaded data**")
    files = sorted(CACHE_DIR.glob("*.csv")) if CACHE_DIR.exists() else []
    if files:
        info = pd.DataFrame([{"File": f.name, "Size (KB)": round(f.stat().st_size / 1024),
                              "Saved": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")} for f in files])
        show_df(info)
        st.caption("The current season (and the extra leagues) are refreshed on every run; finished seasons are kept. "
                   "Clearing forces everything to download again, which is slower.")
        sure = st.checkbox("Yes, delete all downloaded data", key="data_sure")
        if st.button("Clear downloaded data", disabled=not sure, key="data_clear"):
            shutil.rmtree(CACHE_DIR, ignore_errors=True)
            _load_teams.clear()
            st.success("Deleted. The next run downloads fresh data.")
    else:
        st.info("Nothing downloaded yet. Data is downloaded automatically the first time you run a tool.")

    st.markdown("**Check the model script**")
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

**Predict one match** - choose a league and two teams from the list.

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
